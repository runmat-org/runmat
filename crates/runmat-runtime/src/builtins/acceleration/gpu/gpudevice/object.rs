//! Existing class/GC owners hold the device handle. No provider registry,
//! raw device pointer, mutable public metadata or new Value carrier is added.
use super::*;
use crate::{
    class_registry::{ClassRegistration, RuntimeClass, RuntimeMethod, RuntimeProperty},
    context::RuntimeContext,
    execution::RootedValue,
};
use runmat_accelerate_api::AccelProvider;
use runmat_builtins::{GpuDeviceProperty, GPU_DEVICE_CLASS};
use runmat_types::{MemberAccess, MemberName, MethodName};
use std::collections::HashMap;

const PROVIDER: &str = "__runmat_gpudevice_provider";
const SESSION: &str = "__runmat_gpudevice_session";
const INDEX: &str = "__runmat_gpudevice_index";
static REGISTERED: ClassRegistration = ClassRegistration::new(GPU_DEVICE_CLASS);

fn ensure_class() {
    REGISTERED.ensure(|| {
        let mut properties = HashMap::new();
        let mut methods = HashMap::new();
        for property in GpuDeviceProperty::ALL {
            let name: MemberName = property.name().into();
            properties.insert(
                name.clone(),
                RuntimeProperty {
                    display: None,
                    name: name.clone(),
                    is_static: false,
                    is_constant: false,
                    is_dependent: true,
                    get_access: MemberAccess::Public,
                    set_access: if property == GpuDeviceProperty::CachePolicy {
                        MemberAccess::Public
                    } else {
                        MemberAccess::Private
                    },
                    default_value: None,
                },
            );
            let getter = MethodName::property_getter(&name);
            methods.insert(getter.clone(), method(getter, property.binding()));
            if property == GpuDeviceProperty::CachePolicy {
                let setter = MethodName::property_setter(&name);
                methods.insert(setter.clone(), method(setter, CACHE_POLICY_SETTER));
            }
        }
        for name in [PROVIDER, SESSION, INDEX] {
            properties.insert(
                name.into(),
                RuntimeProperty {
                    display: None,
                    name: name.into(),
                    is_static: false,
                    is_constant: false,
                    is_dependent: false,
                    get_access: MemberAccess::Private,
                    set_access: MemberAccess::Private,
                    default_value: None,
                },
            );
        }
        for (name, binding) in [
            ("reset", "__runmat_gpudevice_reset"),
            ("wait", "__runmat_gpudevice_wait"),
        ] {
            let name: MethodName = name.into();
            methods.insert(name.clone(), method(name, binding));
        }
        crate::class_registry::register_builtin_class(
            GPU_DEVICE_CLASS,
            RuntimeClass {
                display: None,
                name: GPU_DEVICE_CLASS.into(),
                parent: Some(runmat_types::standard::HANDLE.into()),
                methods,
                properties,
                events: Default::default(),
            },
        );
    });
}
fn method(name: MethodName, binding: &'static str) -> RuntimeMethod {
    RuntimeMethod {
        display: None,
        name,
        is_static: false,
        is_abstract: false,
        is_sealed: true,
        access: MemberAccess::Public,
        function_name: binding.into(),
        implicit_class_argument: None,
        role: runmat_types::ClassMethodRole::Ordinary,
    }
}
pub(super) fn create(
    runtime: &RuntimeContext,
    provider: &'static dyn AccelProvider,
    index: u32,
) -> BuiltinResult<RootedValue> {
    ensure_class();
    let fields = [
        (PROVIDER, Value::Int(IntValue::U32(provider.device_id()))),
        (
            SESSION,
            Value::Int(IntValue::U64(runtime.gpu_device_session_key())),
        ),
        (INDEX, Value::Int(IntValue::U32(index))),
        (crate::HANDLE_VALID_FLAG_PROPERTY, Value::Bool(true)),
    ];
    let object = crate::execution::object::construct_object_from_borrowed_fields(
        Some(runtime),
        GPU_DEVICE_CLASS.display_name(),
        fields.iter().map(|(name, value)| (*name, value)),
    )?;
    object.with_owned(|object| {
        let target_root = runmat_gc::gc_allocate_rooted(object)
            .map_err(|cause| lifecycle(format!("GPUDevice allocation failed: {cause}")))?;
        let output = RootedValue::in_context(
            Value::HandleObject(runmat_value::HandleRef {
                class_name: GPU_DEVICE_CLASS.into(),
                target: target_root.handle(),
                valid: true,
            }),
            runtime,
        )?;
        target_root
            .unroot()
            .map_err(|cause| lifecycle(format!("GPUDevice publication failed: {cause}")))?;
        Ok(output)
    })
}

pub(super) fn identity(
    runtime: &RuntimeContext,
    value: &Value,
) -> BuiltinResult<(&'static dyn AccelProvider, u32)> {
    let Value::HandleObject(handle) = value else {
        return Err(lifecycle("Expected a GPUDevice handle"));
    };
    if !handle.class_name.is(GPU_DEVICE_CLASS)
        || !handle.valid
        || !crate::is_handle_valid(handle)
        || !crate::class_registry::is_registered_builtin_class(&GPU_DEVICE_CLASS.owned())
    {
        return Err(lifecycle(
            "GPUDevice handle is invalid or its class authority was replaced",
        ));
    }
    let (device, index) = runmat_gc::gc_with_value(&handle.target, |object| {
        let Value::Object(object) = object else { return Err(lifecycle("Invalid GPUDevice target")); };
        if !object.is_class(GPU_DEVICE_CLASS) || !matches!(object.property(SESSION), Some(Value::Int(IntValue::U64(session))) if *session == runtime.gpu_device_session_key()) {
            return Err(lifecycle("GPUDevice belongs to another session"));
        }
        match (object.property(PROVIDER), object.property(INDEX)) {
            (Some(Value::Int(IntValue::U32(device))), Some(Value::Int(IntValue::U32(index)))) => Ok((*device, *index)),
            _ => Err(lifecycle("GPUDevice has no issued provider identity")),
        }
    }).map_err(|cause| lifecycle(format!("GPUDevice target is unavailable: {cause}")))??;
    let mut after = None;
    while let Some((id, provider)) = runmat_accelerate_api::next_registered_provider(after) {
        if id == device {
            if !runmat_accelerate_api::device_control_provider_is_authorized(provider) {
                return Err(lifecycle("GPUDevice lacks the execution device lease"));
            }
            return Ok((provider, index));
        }
        after = Some(id);
    }
    Err(lifecycle("GPUDevice physical owner is unavailable"))
}

pub(super) const CACHE_POLICY_SETTER: &str = "__runmat_gpudevice_set_cache_policy";

/// `D.CachePolicy = 'minimum' | 'balanced' | 'maximum'` (MATLAB R2026a
/// GPUDevice). The device's allocator applies the policy at once; a tighter
/// policy releases cached buffers beyond its limit.
pub(super) fn set_cache_policy(
    runtime: &RuntimeContext,
    device: Value,
    value: &Value,
) -> BuiltinResult<Value> {
    let policy = String::try_from(value)
        .ok()
        .and_then(|text| runmat_accelerate_api::GpuCachePolicy::parse(&text))
        .ok_or_else(|| {
            crate::runtime_error::semantic_error(
                "RunMat:gpuDevice:InvalidCachePolicy",
                "CachePolicy must be 'minimum', 'balanced' or 'maximum'",
            )
        })?;
    let (provider, _) = identity(runtime, &device)?;
    let control = provider
        .gpu_device_control()
        .ok_or_else(|| lifecycle("GPUDevice facts are unsupported by this backend"))?;
    match control.set_cache_policy(policy) {
        Some(Ok(())) => Ok(device),
        Some(Err(message)) => Err(lifecycle(message)),
        None => Err(crate::runtime_error::semantic_error(
            "RunMat:gpuDevice:CachePolicyUnsupported",
            "this device's backend keeps no memory cache that CachePolicy can adjust",
        )),
    }
}

pub(super) fn read(
    runtime: &RuntimeContext,
    value: &Value,
    property: GpuDeviceProperty,
) -> BuiltinResult<Value> {
    let (provider, index) = identity(runtime, value)?;
    let control = provider
        .gpu_device_control()
        .ok_or_else(|| lifecycle("GPUDevice facts are unsupported by this backend"))?;
    let facts = control.gpu_device_facts();
    let selected = matches!(runtime.gpu_device_selection(), crate::context::gpu_device::GpuDeviceSelection::Selected(selected) if runmat_accelerate_api::same_provider_instance(provider, selected));
    let fact = DeviceFact::of(
        &facts,
        index,
        selected,
        last_accessed(runtime, provider),
        property,
    );
    fact_value(runtime, fact)
}

/// One GPUDevice property value before it becomes a MATLAB value, shared by
/// the object getters and gpuDeviceTable columns.
pub(super) enum DeviceFact<'a> {
    Text(std::borrow::Cow<'a, str>),
    Logical(bool),
    Number(f64),
    Row([f64; 3]),
    /// Local datenum, NaN for NaT.
    Datetime(f64),
}

impl<'a> DeviceFact<'a> {
    /// Values follow the R2026a GPUDevice reference page. Adapter-reported
    /// facts come from the graphics driver; facts no graphics adapter
    /// reports (CUDA multiprocessors, clock, toolkit) are NaN, and the
    /// documented fixed values apply to compute mode, cache policy and
    /// driver model.
    pub(super) fn of(
        facts: &'a runmat_accelerate_api::ProviderGpuDeviceFacts<'a>,
        index: u32,
        selected: bool,
        accessed: Option<f64>,
        property: GpuDeviceProperty,
    ) -> Self {
        use std::borrow::Cow;
        let adapter = facts.adapter.as_ref();
        let limit = |read: fn(&runmat_accelerate_api::ProviderGpuAdapterFacts<'_>) -> u32| {
            adapter.map_or(f64::NAN, |adapter| f64::from(read(adapter)))
        };
        match property {
            GpuDeviceProperty::Name => Self::Text(Cow::Borrowed(facts.name)),
            GpuDeviceProperty::Index => Self::Number(f64::from(index)),
            GpuDeviceProperty::Uuid => {
                Self::Text(Cow::Owned(adapter.map_or_else(String::new, |adapter| {
                    device_uuid(facts.name, adapter)
                })))
            }
            GpuDeviceProperty::DeviceSelected => Self::Logical(selected),
            GpuDeviceProperty::DeviceAvailable => Self::Logical(facts.available),
            GpuDeviceProperty::DeviceSupported => {
                Self::Logical(adapter.is_none_or(|adapter| !adapter.cpu))
            }
            GpuDeviceProperty::LastAccessed => Self::Datetime(accessed.unwrap_or(f64::NAN)),
            // A measurement only; an allocation limit is never reported as
            // memory. The page leaves AvailableMemory unpopulated (NaN) when
            // it is not measured.
            GpuDeviceProperty::TotalMemory => Self::Number(
                facts
                    .total_memory_bytes
                    .map_or(f64::NAN, |bytes| bytes as f64),
            ),
            GpuDeviceProperty::AvailableMemory => Self::Number(if selected {
                facts
                    .available_memory_bytes
                    .map_or(f64::NAN, |bytes| bytes as f64)
            } else {
                f64::NAN
            }),
            GpuDeviceProperty::CachePolicy => Self::Text(Cow::Borrowed(facts.cache_policy.name())),
            GpuDeviceProperty::GraphicsDriverVersion => {
                Self::Text(Cow::Borrowed(adapter.map_or("", |adapter| {
                    if adapter.driver_info.is_empty() {
                        adapter.driver
                    } else {
                        adapter.driver_info
                    }
                })))
            }
            GpuDeviceProperty::DriverModel => {
                Self::Text(Cow::Borrowed(if cfg!(windows) { "WDDM" } else { "N/A" }))
            }
            GpuDeviceProperty::ComputeMode => Self::Text(Cow::Borrowed("Default")),
            // Graphics-API compute shares the display watchdog.
            GpuDeviceProperty::KernelExecutionTimeout => Self::Logical(true),
            GpuDeviceProperty::ComputeCapability => Self::Text(Cow::Borrowed("")),
            GpuDeviceProperty::SupportsDouble => {
                Self::Logical(facts.supports_double.unwrap_or(false))
            }
            GpuDeviceProperty::MultiprocessorCount
            | GpuDeviceProperty::ClockRateKHz
            | GpuDeviceProperty::SingleDoubleRatio
            | GpuDeviceProperty::ToolkitVersion => Self::Number(f64::NAN),
            GpuDeviceProperty::MaxThreadsPerBlock => {
                Self::Number(limit(|adapter| adapter.max_invocations_per_workgroup))
            }
            GpuDeviceProperty::MaxShmemPerBlock => {
                Self::Number(limit(|adapter| adapter.max_workgroup_storage_bytes))
            }
            GpuDeviceProperty::MaxThreadBlockSize => {
                Self::Row(adapter.map_or([f64::NAN; 3], |adapter| {
                    adapter.max_workgroup_size.map(f64::from)
                }))
            }
            GpuDeviceProperty::MaxGridSize => {
                Self::Row([limit(|adapter| adapter.max_workgroups_per_dimension); 3])
            }
            GpuDeviceProperty::SIMDWidth => Self::Number(
                adapter
                    .filter(|adapter| adapter.max_subgroup_size > 0)
                    .map_or(f64::NAN, |adapter| f64::from(adapter.max_subgroup_size)),
            ),
        }
    }

    /// The value of a detected device that RunMat cannot run on.
    pub(super) fn unsupported(name: &'a str, index: u32, property: GpuDeviceProperty) -> Self {
        use std::borrow::Cow;
        match property {
            GpuDeviceProperty::Name => Self::Text(Cow::Borrowed(name)),
            GpuDeviceProperty::Index => Self::Number(f64::from(index)),
            GpuDeviceProperty::CachePolicy => Self::Text(Cow::Borrowed("balanced")),
            GpuDeviceProperty::DriverModel => {
                Self::Text(Cow::Borrowed(if cfg!(windows) { "WDDM" } else { "N/A" }))
            }
            GpuDeviceProperty::ComputeMode => Self::Text(Cow::Borrowed("Default")),
            GpuDeviceProperty::LastAccessed => Self::Datetime(f64::NAN),
            GpuDeviceProperty::MaxThreadBlockSize | GpuDeviceProperty::MaxGridSize => {
                Self::Row([f64::NAN; 3])
            }
            property => match property.fact().kind {
                runmat_types::ValueKindFact::Character => Self::Text(Cow::Borrowed("")),
                runmat_types::ValueKindFact::Logical => Self::Logical(false),
                _ => Self::Number(f64::NAN),
            },
        }
    }
}

/// UUID-form identity (`GPU-` and 36 hexadecimal characters with hyphens)
/// derived from the adapter's driver-reported identity, stable across
/// sessions on one machine and driver.
fn device_uuid(name: &str, adapter: &runmat_accelerate_api::ProviderGpuAdapterFacts<'_>) -> String {
    let digest = runmat_execution::Digest::sha256_parts([
        b"runmat-gpudevice-uuid-v1\0".as_slice(),
        adapter.backend.as_bytes(),
        &adapter.vendor_id.to_le_bytes(),
        &adapter.device_id.to_le_bytes(),
        name.as_bytes(),
        adapter.driver.as_bytes(),
    ]);
    let hex: String = digest.bytes()[..16]
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    format!(
        "GPU-{}-{}-{}-{}-{}",
        &hex[..8],
        &hex[8..12],
        &hex[12..16],
        &hex[16..20],
        &hex[20..32]
    )
}

pub(super) fn record_access(runtime: &RuntimeContext, provider: &dyn AccelProvider) {
    let Ok(now) = crate::builtins::datetime::current_naive_local(Some(runtime)) else {
        return;
    };
    runtime.state().gpu_device_accessed.borrow_mut().insert(
        provider.device_id(),
        crate::builtins::datetime::datenum_from_naive(now),
    );
}

pub(super) fn last_accessed(runtime: &RuntimeContext, provider: &dyn AccelProvider) -> Option<f64> {
    runtime
        .state()
        .gpu_device_accessed
        .borrow()
        .get(&provider.device_id())
        .copied()
}

pub(super) fn datetime_column(runtime: &RuntimeContext, serials: Vec<f64>) -> BuiltinResult<Value> {
    let count = serials.len();
    crate::builtins::datetime::datetime_object_from_serial_tensor(
        Some(runtime),
        runmat_value::Tensor::new(serials, vec![count, 1]).map_err(lifecycle)?,
        runmat_types::standard::DATETIME_DEFAULT_FORMAT,
    )
}

pub(super) fn fact_value(runtime: &RuntimeContext, fact: DeviceFact<'_>) -> BuiltinResult<Value> {
    Ok(match fact {
        DeviceFact::Text(text) => name_value(runtime, &text)?,
        DeviceFact::Logical(value) => Value::Bool(value),
        DeviceFact::Number(value) => Value::Num(value),
        DeviceFact::Row(values) => Value::Tensor(
            runmat_value::Tensor::new(values.to_vec(), vec![1, 3]).map_err(lifecycle)?,
        ),
        DeviceFact::Datetime(serial) => {
            crate::builtins::datetime::datetime_object_from_serial_tensor(
                Some(runtime),
                runmat_value::Tensor::new(vec![serial], vec![1, 1]).map_err(lifecycle)?,
                runmat_types::standard::DATETIME_DEFAULT_FORMAT,
            )?
        }
    })
}
fn name_value(runtime: &RuntimeContext, name: &str) -> BuiltinResult<Value> {
    use crate::context::host_allocation::{HostAllocationPolicy, HostAllocationReceipt};
    let allocation = |cause| {
        crate::context::host_allocation::host_allocation_runtime_error(
            Some(runtime),
            "gpuDevice:HostAllocation",
            "GPUDevice Name output admission failed",
            cause,
        )
    };
    if HostAllocationReceipt::policy(Some(runtime)).map_err(allocation)?
        == HostAllocationPolicy::Unbounded
    {
        return Ok(Value::CharArray(runmat_value::CharArray::new_row(name)));
    }
    let count = name.encode_utf16().count();
    let value = crate::builtins::common::character_output::build(
        runtime,
        2,
        count,
        0,
        |axis| Ok(if axis == 0 { 1 } else { count }),
        |output, _, _| {
            for (slot, unit) in output.iter_mut().zip(name.encode_utf16()) {
                *slot = runmat_value::Utf16CodeUnit::from_raw(unit);
            }
            Ok(())
        },
        crate::builtins::common::character_output::CharacterBuildErrors {
            admission: |runtime, cause| {
                crate::context::host_allocation::host_allocation_runtime_error(
                    Some(runtime),
                    "gpuDevice:HostAllocation",
                    "GPUDevice Name output admission failed",
                    cause,
                )
            },
            invalid: lifecycle,
        },
    )?;
    Ok(Value::CharArray(value))
}
