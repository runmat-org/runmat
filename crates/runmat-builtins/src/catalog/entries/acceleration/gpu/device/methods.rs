//! Canonical executable members installed by the actual GPUDevice class owner.
use super::GpuDeviceProperty;
use crate::*;
use runmat_types::*;

pub const LIFECYCLE_ERROR: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.GPU_DEVICE.LIFECYCLE", identifier: Some("RunMat:gpuDevice:Lifecycle"),
    when: "The handle/session/lease is invalid, a backend fact or control capability is unsupported, or physical reset/wait fails.",
    message: "GPUDevice lifecycle or property access failed",
};
const INPUT: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    name: "device",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "A session-owned parallel.gpu.GPUDevice handle.",
}];
const OUTPUT: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    name: "value",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Backend-reported property value, or double zero after successful wait/reset.",
}];
const DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "value = member(device)",
        inputs: INPUT,
        outputs: OUTPUT,
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::MethodOnly,
    errors: &[LIFECYCLE_ERROR],
};
const AUDIT: BuiltinIntegerAuditDescriptor = BuiltinIntegerAuditDescriptor {
    kind: BuiltinIntegerAuditKind::NotApplicable, canonical_builtin: None,
    notes: "The input is an issued GPUDevice handle, never a numeric resource identifier; properties retain their canonical logical, character or double class.",
};
fn possible_device(value: &ValueFact) -> bool {
    if value.shape.is_definitely_nonscalar()
        || matches!(
            value.residency,
            ResidencyFact::Device { .. } | ResidencyFact::Remote { .. }
        )
    {
        return false;
    }
    match &value.kind {
        ValueKindFact::Unknown => true,
        ValueKindFact::Object(object) => {
            object
                .runtime_class
                .as_ref()
                .is_none_or(|class| class.is(super::GPU_DEVICE_CLASS))
                && object.handle_semantics != Some(false)
        }
        _ => false,
    }
}

fn infer_member(
    request: &CallRequest,
    entry: &BuiltinCatalogEntry,
    output: ValueFact,
) -> CallInference {
    let mut diagnostics = Vec::new();
    if !entry
        .descriptor
        .accepts_input_count(request.arguments.len())
    {
        diagnostics.push(crate::catalog::inference::argument_error(
            "RM.GPU_DEVICE.MEMBER_ARITY",
            "wrong number of GPUDevice member arguments",
            0,
        ));
    } else if !possible_device(&request.arguments[0]) {
        diagnostics.push(crate::catalog::inference::argument_error(
            "RM.GPU_DEVICE.INVALID_OBJECT",
            "GPUDevice member requires a GPUDevice handle",
            0,
        ));
    }
    crate::catalog::inference::finish_fixed(entry, request, output, diagnostics)
}
fn status(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    infer_member(request, entry, GpuDeviceProperty::Index.fact())
}
macro_rules! member {
    ($entry:ident, $infer:ident, $property:ident) => {
        fn $infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
            infer_member(request, entry, GpuDeviceProperty::$property.fact())
        }
        pub(super) const $entry: BuiltinCatalogEntry =
            make_entry(GpuDeviceProperty::$property.binding(), $infer, false);
    };
}
member!(PROPERTY_NAME, infer_name, Name);
member!(PROPERTY_INDEX, infer_index, Index);
member!(PROPERTY_UUID, infer_uuid, Uuid);
member!(PROPERTY_SELECTED, infer_selected, DeviceSelected);
member!(PROPERTY_AVAILABLE, infer_available, DeviceAvailable);
member!(PROPERTY_SUPPORTED, infer_supported, DeviceSupported);
member!(PROPERTY_LAST_ACCESSED, infer_last_accessed, LastAccessed);
member!(PROPERTY_TOTAL_MEMORY, infer_total_memory, TotalMemory);
member!(
    PROPERTY_AVAILABLE_MEMORY,
    infer_available_memory,
    AvailableMemory
);
member!(PROPERTY_CACHE_POLICY, infer_cache_policy, CachePolicy);
member!(
    PROPERTY_GRAPHICS_DRIVER_VERSION,
    infer_graphics_driver_version,
    GraphicsDriverVersion
);
member!(PROPERTY_DRIVER_MODEL, infer_driver_model, DriverModel);
member!(PROPERTY_COMPUTE_MODE, infer_compute_mode, ComputeMode);
member!(
    PROPERTY_KERNEL_EXECUTION_TIMEOUT,
    infer_kernel_execution_timeout,
    KernelExecutionTimeout
);
member!(
    PROPERTY_COMPUTE_CAPABILITY,
    infer_compute_capability,
    ComputeCapability
);
member!(
    PROPERTY_SUPPORTS_DOUBLE,
    infer_supports_double,
    SupportsDouble
);
member!(
    PROPERTY_MULTIPROCESSOR_COUNT,
    infer_multiprocessor_count,
    MultiprocessorCount
);
member!(PROPERTY_CLOCK_RATE_KHZ, infer_clock_rate_khz, ClockRateKHz);
member!(
    PROPERTY_SINGLE_DOUBLE_RATIO,
    infer_single_double_ratio,
    SingleDoubleRatio
);
member!(
    PROPERTY_MAX_THREADS_PER_BLOCK,
    infer_max_threads_per_block,
    MaxThreadsPerBlock
);
member!(
    PROPERTY_MAX_SHMEM_PER_BLOCK,
    infer_max_shmem_per_block,
    MaxShmemPerBlock
);
member!(
    PROPERTY_MAX_THREAD_BLOCK_SIZE,
    infer_max_thread_block_size,
    MaxThreadBlockSize
);
member!(PROPERTY_MAX_GRID_SIZE, infer_max_grid_size, MaxGridSize);
member!(PROPERTY_SIMD_WIDTH, infer_simd_width, SIMDWidth);
member!(
    PROPERTY_TOOLKIT_VERSION,
    infer_toolkit_version,
    ToolkitVersion
);
pub(super) const RESET: BuiltinCatalogEntry = make_entry("__runmat_gpudevice_reset", status, true);
pub(super) const WAIT: BuiltinCatalogEntry = make_entry("__runmat_gpudevice_wait", status, true);

const SET_INPUT: &[BuiltinParamDescriptor] = &[
    BuiltinParamDescriptor {
        name: "device",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "A session-owned parallel.gpu.GPUDevice handle.",
    },
    BuiltinParamDescriptor {
        name: "policy",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "'minimum', 'balanced' or 'maximum'.",
    },
];
const SET_OUTPUT: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    name: "device",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "The same GPUDevice handle.",
}];
const SET_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "device = member(device, policy)",
        inputs: SET_INPUT,
        outputs: SET_OUTPUT,
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::MethodOnly,
    errors: &[LIFECYCLE_ERROR],
};
fn set_cache_policy(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let output = request
        .arguments
        .first()
        .cloned()
        .unwrap_or_else(|| ValueFact::unknown(DynamicReason::RuntimeValue));
    let mut result = infer_member(request, entry, output);
    if let [_, policy] = request.arguments.as_slice() {
        let possible_text = match &policy.kind {
            ValueKindFact::Unknown => true,
            ValueKindFact::String => !policy.shape.is_definitely_nonscalar(),
            ValueKindFact::Character => policy.shape.known_dims().is_none_or(|dims| {
                !matches!(dims.first(), Some(Some(rows)) if *rows != 1)
                    && !matches!(dims.get(1), Some(Some(0)))
                    && dims.iter().skip(2).all(|d| d.is_none_or(|n| n == 1))
            }),
            _ => false,
        };
        if !possible_text
            || request
                .literals
                .literal_string_at(1)
                .is_some_and(|name| GpuCachePolicy::parse(&name).is_none())
        {
            result
                .diagnostics
                .push(crate::catalog::inference::argument_error(
                    "RM.GPU_DEVICE.INVALID_CACHE_POLICY",
                    "CachePolicy must be 'minimum', 'balanced' or 'maximum'",
                    1,
                ));
        }
    }
    result
}
/// `D.CachePolicy = policy`: the setter of the one settable GPUDevice property.
pub(super) const SET_CACHE_POLICY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    descriptor: &SET_DESCRIPTOR,
    ..make_entry(
        "__runmat_gpudevice_set_cache_policy",
        set_cache_policy,
        true,
    )
};

const fn make_entry(
    name: &'static str,
    infer: fn(&CallRequest, &BuiltinCatalogEntry) -> CallInference,
    control: bool,
) -> BuiltinCatalogEntry {
    BuiltinCatalogEntry {
        audience: BuiltinCatalogAudience::Public,
        provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
        identity: BuiltinCatalogIdentity { name }, category: "acceleration/gpu",
        documentation: BuiltinDocumentation {
            authority: BuiltinDocumentationAuthority::Catalog, title: Some(name), slug: Some(name),
            summary: "Executable GPUDevice property/control member.",
            description: "MethodOnly executable target of the canonical parallel.gpu.GPUDevice class. The session-owned object identifies the actual provider; reads use provider capabilities, and unsupported measurements are errors. Reset awaits physical completion and retires only the requesting session's allocation epochs; failed disposition remains fenced. Wait preserves peer allocations.",
            keywords: &["gpuDevice", "GPUDevice", "device property", "reset", "wait"],
            related: &["gpuDevice", "gpuInfo"],
            example_exemption: Some("MethodOnly GPUDevice member; exercised through public gpuDevice property/reset/wait examples and owner isolation fixtures."),
            ..BuiltinDocumentation::EMPTY
        },
        descriptor: &DESCRIPTOR,
        contract: BuiltinContractDeclaration {
            maturity: BuiltinContractMaturity::Incomplete,
            inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
            compatibility: BuiltinCompatibility::Matlab,
            async_behavior: if control { BuiltinAsyncBehavior::MaySuspend } else { BuiltinAsyncBehavior::NeverSuspends },
            purity: if control { BuiltinPurity::Impure } else { BuiltinPurity::DeterministicReadOnly },
            semantic_kind: BuiltinSemanticKind::General, workspace_effect: None, environment_effect: None,
            effects: if control { &[EffectKind::EnvironmentRead, EffectKind::EnvironmentWrite, EffectKind::MaySuspend, EffectKind::MayThrow] }
                else { &[EffectKind::EnvironmentRead, EffectKind::MayThrow] },
            capabilities: &[CapabilityRequirement::Accelerator],
        },
        placement: super::GPU_DEVICE_CATALOG_ENTRY.placement,
        link: super::GPU_DEVICE_CATALOG_ENTRY.link,
        bindings: &REQUIRED_DEFAULT_BINDING, extensions: &[], integer_capabilities: &[],
        integer_audit: Some(&AUDIT), suppress_auto_output: true,
    }
}
