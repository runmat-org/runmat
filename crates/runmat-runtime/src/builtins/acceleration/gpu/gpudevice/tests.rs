//! Selector oracles are hardware-independent. The native fixture certifies
//! Runtime ownership/control semantics only; the ignored WGPU witness below
//! is a required separate physical-backend acceptance, never a silent fallback.
use super::*;
use crate::builtins::common::test_support;
use runmat_value::{IntegerStorage, NumericDType, NumericStorage, Tensor};
use std::rc::Rc;

fn runtime() -> RuntimeContext {
    RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
}

#[test]
fn logical_extension_gate_keeps_runtime_precedence_over_arity_and_context() {
    let _guard = test_support::accel_test_lock();
    let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
    let error = futures::executor::block_on(gpu_device_builtin(
        None,
        test_support::builtin_arguments(vec![Value::Bool(true), Value::Num(1.0)]),
    ))
    .unwrap_err();
    assert_eq!(
        error.identifier(),
        Some("RunMat:compatibility:GpuDeviceLogicalSelectorExtension")
    );
}

#[test]
fn gpu_device_without_an_authorized_provider_has_its_own_public_error() {
    use runmat_execution::identity::{AttemptId, ExecutionScopeId, PoolId, TaskId, WorkerId};
    let _guard = test_support::accel_test_lock();
    let runtime = runtime();
    let _context = runtime.enter();
    let _assignment =
        runtime.enter_execution_assignment(Some(runmat_execution::ProgramExecutionAssignment {
            scope_id: ExecutionScopeId::derive(&[b"GPUDevice-absent"]),
            pool_id: PoolId::derive(&[b"pool"]),
            task_id: TaskId::derive(&[b"task"]),
            attempt_id: AttemptId::derive(&[b"attempt"]),
            worker_id: WorkerId::derive(&[b"worker"]),
            backend: runmat_execution::PoolBackend::LocalProcesses,
            resources: Default::default(),
        }));
    let error = futures::executor::block_on(gpu_device_builtin(
        Some(runtime.clone()),
        test_support::builtin_arguments(vec![]),
    ))
    .unwrap_err();
    assert_eq!(error.identifier(), GPU_DEVICE_ERROR_NO_PROVIDER.identifier);
    assert_eq!(error.to_string(), GPU_DEVICE_ERROR_NO_PROVIDER.message);
    assert_eq!(
        availability::can_use_gpu_builtin(
            Some(runtime.clone()),
            test_support::builtin_arguments(vec![]),
        )
        .unwrap(),
        Value::Bool(false),
        "a worker without a GPU lease cannot use registered providers"
    );
    let outputs = crate::output_count::push_output_count(Some(2)).unwrap();
    let count = futures::executor::block_on(physical_inventory::count_builtin(
        Some(runtime.clone()),
        test_support::builtin_arguments(vec![Value::from("available")]),
    ))
    .unwrap();
    let slots: Vec<_> = count.value().iter().collect();
    assert_eq!(slots.len(), 2);
    assert_eq!(slots[0], &Value::Num(0.0));
    let Value::Tensor(indices) = slots[1] else {
        panic!("worker inventory returns a double index vector");
    };
    assert_eq!(indices.shape(), &[1, 0]);
    assert_eq!(indices.numeric_dtype(), NumericDType::F64);
    drop(outputs);
}

#[test]
fn gpu_device_index_parser_preserves_native_storage_and_exact_boundaries() {
    let values = [
        Value::Int(IntValue::I32(1)),
        Value::Int(IntValue::U64(1)),
        Value::Num(1.0),
        Value::Bool(true),
        Value::Tensor(Tensor::new_integer(IntegerStorage::U64(vec![1]), vec![1, 1]).unwrap()),
        Value::Tensor(
            Tensor::from_numeric_storage(NumericStorage::F32(vec![1.0]), vec![1, 1]).unwrap(),
        ),
        Value::LogicalArray(runmat_value::LogicalArray::new(vec![1], vec![1, 1]).unwrap()),
    ];
    for value in values {
        assert_eq!(parse_device_index(&value).unwrap(), Some(1));
    }
    let invalid = [
        Value::Num(0.0),
        Value::Num(-1.0),
        Value::Num(1.5),
        Value::Num(1.0 - 1e-10),
        Value::Num(1.0 + 1e-10),
        Value::Num(f64::NAN),
        Value::Num(f64::INFINITY),
        Value::Num(f64::from(u32::MAX) + 1.0),
        Value::Int(IntValue::U64(u64::MAX)),
        Value::Int(IntValue::I32(0)),
        Value::Bool(false),
        Value::Tensor(Tensor::new_integer(IntegerStorage::I16(vec![-1]), vec![1, 1]).unwrap()),
        Value::Tensor(Tensor::new(vec![1.0, 2.0], vec![2, 1]).unwrap()),
        Value::LogicalArray(runmat_value::LogicalArray::new(vec![0], vec![1, 1]).unwrap()),
    ];
    for value in invalid {
        let error = parse_device_index(&value).unwrap_err();
        assert_eq!(
            error.identifier(),
            GPU_DEVICE_ERROR_INVALID_INDEX.identifier
        );
    }
    assert_eq!(
        parse_device_index(&Value::Int(IntValue::U32(2))).unwrap(),
        Some(2)
    );
    for value in [
        Value::from("status"),
        Value::from("reset"),
        Value::CharArray(runmat_value::CharArray::new_row("reset")),
    ] {
        assert_eq!(parse_device_index(&value).unwrap(), None);
    }
    assert_eq!(
        parse_device_index(&Value::Tensor(Tensor::zeros(vec![0, 0]))).unwrap(),
        None
    );
}

#[cfg(not(target_arch = "wasm32"))]
mod native {
    use super::*;
    use crate::context::{RuntimeLocalTaskSupervisor, RuntimeServicePorts};
    use runmat_accelerate_api::{
        AccelProviderFuture, DeviceAllocationScope, ProviderDeviceControl, ProviderGpuDeviceFacts,
    };
    use std::future::Future;
    use std::sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Mutex,
    };

    struct DeviceFixture {
        id: u32,
        resets: AtomicUsize,
        waits: AtomicUsize,
        fail: AtomicBool,
        scopes: Mutex<Vec<DeviceAllocationScope>>,
        gate: Mutex<Option<futures::channel::oneshot::Receiver<()>>>,
        wait_gate: Mutex<Option<futures::channel::oneshot::Receiver<()>>>,
        policy: Mutex<runmat_accelerate_api::GpuCachePolicy>,
    }
    impl DeviceFixture {
        const fn new(id: u32) -> Self {
            Self {
                id,
                resets: AtomicUsize::new(0),
                waits: AtomicUsize::new(0),
                fail: AtomicBool::new(false),
                scopes: Mutex::new(Vec::new()),
                gate: Mutex::new(None),
                wait_gate: Mutex::new(None),
                policy: Mutex::new(runmat_accelerate_api::GpuCachePolicy::Balanced),
            }
        }
        fn clear(&self) {
            self.resets.store(0, Ordering::SeqCst);
            self.waits.store(0, Ordering::SeqCst);
            self.fail.store(false, Ordering::SeqCst);
            *self.policy.lock().unwrap() = Default::default();
            self.scopes.lock().unwrap().clear();
            self.gate.lock().unwrap().take();
            self.wait_gate.lock().unwrap().take();
        }
    }
    static DEVICE: DeviceFixture = DeviceFixture::new(0xD275);
    static OTHER: DeviceFixture = DeviceFixture::new(0xD276);
    #[test]
    fn physical_inventory_preserves_unsupported_indices_missing_capability_and_selection() {
        fixture(|runtime, _, _| {
            use runmat_accelerate_api::{GpuDeviceInventoryRow, GpuDeviceSupport};
            let _selected = runtime.enter();
            let mut rows = vec![GpuDeviceInventoryRow {
                index: 1,
                driver: "fixture".into(),
                selector: "physical-0".into(),
                name: "typed fixture".into(),
                compute_capability: None,
                support: GpuDeviceSupport::Supported(&DEVICE),
            }];
            rows.push(GpuDeviceInventoryRow {
                index: 2,
                driver: "fixture".into(),
                selector: "physical-1".into(),
                name: "detected unsupported hardware".into(),
                compute_capability: Some(runmat_accelerate_api::GpuComputeCapability {
                    major: 8,
                    minor: 9,
                }),
                support: GpuDeviceSupport::Unsupported {
                    reason: "not supported by fixture computation backend".into(),
                },
            });
            assert_eq!(
                physical_inventory::selected_indices(Some(&runtime), &rows, "all"),
                [1, 2]
            );
            assert_eq!(
                physical_inventory::selected_indices(Some(&runtime), &rows, "supported"),
                [1]
            );
            assert_eq!(
                physical_inventory::selected_indices(Some(&runtime), &rows, "available"),
                [1]
            );
            let Value::StringArray(capabilities) =
                physical_inventory::column(Some(&runtime), &rows, "ComputeCapability").unwrap()
            else {
                panic!("capability string column")
            };
            assert!(capabilities.data()[0].is_missing());
            assert_eq!(capabilities.data()[1].as_str(), Some("8.9"));
            // Unmeasured memory is NaN (the page's unpopulated value), never
            // an allocation limit.
            let Value::Tensor(memory) =
                physical_inventory::column(Some(&runtime), &rows, "AvailableMemory").unwrap()
            else {
                panic!("memory column")
            };
            assert!(memory
                .as_f64_slice()
                .unwrap()
                .iter()
                .all(|value| value.is_nan()));
            let Value::Tensor(block) =
                physical_inventory::column(Some(&runtime), &rows, "MaxThreadBlockSize").unwrap()
            else {
                panic!("block-size column")
            };
            assert_eq!(block.shape(), &[2, 3]);
            let Value::StringArray(modes) =
                physical_inventory::column(Some(&runtime), &rows, "ComputeMode").unwrap()
            else {
                panic!("compute-mode column")
            };
            assert_eq!(modes.data()[0].as_str(), Some("Default"));
            let Value::LogicalArray(supported) =
                physical_inventory::column(Some(&runtime), &rows, "DeviceSupported").unwrap()
            else {
                panic!("supported column")
            };
            assert_eq!(supported.data.as_slice(), &[1, 0]);
            assert!(physical_inventory::column(Some(&runtime), &rows, "NotAProperty").is_err());
            let Value::LogicalArray(selected) =
                physical_inventory::column(Some(&runtime), &rows, "DeviceSelected").unwrap()
            else {
                panic!("selection logical column")
            };
            // The fixture's inherited placement owner is already the active
            // device; table inspection does not create a new selection.
            assert_eq!(selected.data.as_slice(), &[1, 0]);
            assert!(runtime.select_gpu_device_without_reset(&DEVICE));
            let Value::LogicalArray(selected) =
                physical_inventory::column(Some(&runtime), &rows, "DeviceSelected").unwrap()
            else {
                panic!("selection logical column")
            };
            assert_eq!(selected.data.as_slice(), &[1, 0]);
            assert_eq!(DEVICE.resets.load(Ordering::SeqCst), 0);
            assert_eq!(DEVICE.waits.load(Ordering::SeqCst), 0);
        });
    }
    #[derive(Debug, thiserror::Error)]
    #[error("injected physical device failure")]
    struct PhysicalFailure;
    impl AccelProvider for DeviceFixture {
        fn upload(
            &self,
            _: &runmat_accelerate_api::HostTensorView,
        ) -> anyhow::Result<runmat_accelerate_api::GpuTensorHandle> {
            anyhow::bail!("fixture does not execute arrays")
        }
        fn download<'a>(
            &'a self,
            _: &'a runmat_accelerate_api::GpuTensorHandle,
        ) -> runmat_accelerate_api::AccelDownloadFuture<'a> {
            Box::pin(async { anyhow::bail!("fixture does not execute arrays") })
        }
        fn device_info(&self) -> String {
            "device-control fixture, not physical GPU evidence".into()
        }
        fn device_id(&self) -> u32 {
            self.id
        }
        fn gpu_device_control(&self) -> Option<&dyn ProviderDeviceControl> {
            Some(self)
        }
        fn gpu_compute_available(&self) -> bool {
            true
        }
    }
    impl ProviderDeviceControl for DeviceFixture {
        fn gpu_device_facts(&self) -> ProviderGpuDeviceFacts<'_> {
            ProviderGpuDeviceFacts {
                name: "typed fixture",
                available: true,
                cache_policy: *self.policy.lock().unwrap(),
                total_memory_bytes: Some(1024),
                available_memory_bytes: None,
                supports_double: Some(true),
                adapter: None,
            }
        }
        fn set_cache_policy(
            &self,
            policy: runmat_accelerate_api::GpuCachePolicy,
        ) -> Option<Result<(), String>> {
            *self.policy.lock().unwrap() = policy;
            Some(Ok(()))
        }
        fn has_device_scope(&self, scope: DeviceAllocationScope) -> Option<bool> {
            Some(
                self.scopes
                    .lock()
                    .unwrap()
                    .iter()
                    .any(|created| scope.covers(*created)),
            )
        }
        fn control_host_bytes(&self) -> Option<u64> {
            Some(0)
        }
        fn reset_host_bytes(&self, _: DeviceAllocationScope) -> Option<u64> {
            Some(0)
        }
        fn control_completion_tail_bytes(&self) -> Option<u64> {
            Some(0)
        }
        fn wait_for_device(
            &self,
            _: Option<std::sync::Arc<dyn runmat_execution::resource::RetainedHostAllocationClaim>>,
        ) -> Option<AccelProviderFuture<'_, ()>> {
            self.waits.fetch_add(1, Ordering::SeqCst);
            let gate = self.wait_gate.lock().unwrap().take();
            Some(Box::pin(async move {
                if let Some(gate) = gate {
                    gate.await?;
                }
                Ok(())
            }))
        }
        fn reset_device_scope(
            &self,
            scope: DeviceAllocationScope,
            _: Option<std::sync::Arc<dyn runmat_execution::resource::RetainedHostAllocationClaim>>,
        ) -> Option<AccelProviderFuture<'_, ()>> {
            let gate = self.gate.lock().unwrap().take();
            Some(Box::pin(async move {
                self.resets.fetch_add(1, Ordering::SeqCst);
                if let Some(gate) = gate {
                    gate.await?;
                }
                if self.fail.load(Ordering::SeqCst) {
                    return Err(PhysicalFailure.into());
                }
                self.scopes
                    .lock()
                    .unwrap()
                    .retain(|created| !scope.covers(*created));
                Ok(())
            }))
        }
    }
    fn fixture(
        test: impl FnOnce(RuntimeContext, RuntimeLocalTaskSupervisor, tokio::runtime::Runtime),
    ) {
        let _guard = test_support::accel_test_lock();
        DEVICE.clear();
        OTHER.clear();
        unsafe {
            runmat_accelerate_api::register_provider(&DEVICE);
            runmat_accelerate_api::register_device_provider(&OTHER);
        }
        let runtime = runtime();
        let supervisor = RuntimeLocalTaskSupervisor::new();
        let runtime = runtime.clone().with_service_ports(
            RuntimeServicePorts::default()
                .with_local_tasks(supervisor.submission_port(runtime.local_identity())),
        );
        let host = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        test(runtime, supervisor, host);
    }
    fn call(
        runtime: &RuntimeContext,
        supervisor: &RuntimeLocalTaskSupervisor,
        host: &tokio::runtime::Runtime,
        args: Vec<Value>,
    ) -> BuiltinResult<RootedValue> {
        host.block_on(supervisor.drive_until(runtime.scope(gpu_device_builtin(
            Some(runtime.clone()),
            test_support::builtin_arguments(args),
        ))))
        .unwrap()
    }

    #[test]
    fn gpu_device_is_a_typed_ungated_session_bound_handle_with_real_facts() {
        fixture(|runtime, supervisor, host| {
            let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
            for (args, outputs) in [(&[Value::Num(1.0)][..], 1), (&[][..], 2)] {
                let error = host
                    .block_on(crate::call_builtin_async_with_outputs_in_context(
                        &runtime,
                        "canUseGPU",
                        args,
                        outputs,
                    ))
                    .unwrap_err();
                assert_eq!(error.identifier(), Some("RunMat:canUseGPU:InvalidArgument"));
            }
            assert_eq!(
                availability::can_use_gpu_builtin(
                    Some(runtime.clone()),
                    test_support::builtin_arguments(vec![]),
                )
                .unwrap(),
                Value::Bool(true),
            );
            let disabled = runtime.clone().with_acceleration_policy(
                crate::context::RuntimeAccelerationPolicy {
                    enabled: false,
                    provider: crate::context::RuntimeProviderPreference::Auto,
                    automatic_offload: false,
                    allow_host_fallback: true,
                    calibrate: false,
                },
            );
            assert_eq!(
                availability::can_use_gpu_builtin(
                    Some(disabled),
                    test_support::builtin_arguments(vec![]),
                )
                .unwrap(),
                Value::Bool(false),
            );
            assert_eq!(DEVICE.resets.load(Ordering::SeqCst), 0);
            assert!(matches!(
                runtime.gpu_device_selection(),
                crate::context::gpu_device::GpuDeviceSelection::Inherit
            ));
            let value = call(&runtime, &supervisor, &host, vec![]).unwrap();
            let _selected = runtime.enter();
            assert!(
                matches!(value.value(), Value::HandleObject(handle) if handle.class_name.is(runmat_builtins::GPU_DEVICE_CLASS))
            );
            assert!(matches!(
                object::read(&runtime, value.value(), GpuDeviceProperty::Name).unwrap(),
                Value::CharArray(_)
            ));
            assert_eq!(
                object::read(&runtime, value.value(), GpuDeviceProperty::SupportsDouble).unwrap(),
                Value::Bool(true)
            );
            assert_eq!(
                object::read(&runtime, value.value(), GpuDeviceProperty::TotalMemory).unwrap(),
                Value::Num(1024.0)
            );
            // Total bytes are never free bytes: unmeasured AvailableMemory is
            // the page's unpopulated NaN.
            assert!(matches!(
                object::read(&runtime, value.value(), GpuDeviceProperty::AvailableMemory).unwrap(),
                Value::Num(free) if free.is_nan()
            ));
            assert!(matches!(
                object::read(&runtime, value.value(), GpuDeviceProperty::ComputeMode).unwrap(),
                Value::CharArray(_)
            ));
            assert!(matches!(
                object::read(&runtime, value.value(), GpuDeviceProperty::MaxGridSize).unwrap(),
                Value::Tensor(grid) if grid.shape() == [1, 3]
            ));
            assert!(matches!(
                object::read(&runtime, value.value(), GpuDeviceProperty::LastAccessed).unwrap(),
                Value::Object(_)
            ));
            assert_eq!(
                object::read(&runtime, value.value(), GpuDeviceProperty::DeviceSelected).unwrap(),
                Value::Bool(true)
            );
            assert!(
                object::identity(&super::runtime(), value.value()).is_err(),
                "foreign session cannot use the handle"
            );
            let class =
                crate::class_registry::get_class(&runmat_builtins::GPU_DEVICE_CLASS.owned())
                    .unwrap();
            for property in GpuDeviceProperty::ALL {
                let name: runmat_types::MemberName = property.name().into();
                // CachePolicy is the one settable GPUDevice property.
                let expected = if property == GpuDeviceProperty::CachePolicy {
                    runmat_types::MemberAccess::Public
                } else {
                    runmat_types::MemberAccess::Private
                };
                assert_eq!(class.properties[&name].set_access, expected);
            }
        });
    }

    #[test]
    fn gpu_device_public_member_getters_preserve_issued_handle_identity() {
        fixture(|runtime, supervisor, host| {
            let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
            let (selected, index) = futures::executor::block_on(current_device(&runtime)).unwrap();
            assert!(runmat_accelerate_api::same_provider_instance(
                selected, &DEVICE
            ));
            let value = call(&runtime, &supervisor, &host, vec![]).unwrap();
            let read = |context: &RuntimeContext, receiver: Value, name: &str| {
                host.block_on(supervisor.drive_until(context.scope(
                    crate::object::resolve::load_member_with_context(
                        Some(context),
                        receiver,
                        name.into(),
                        false,
                        None,
                    ),
                )))
                .unwrap()
            };
            for (name, expected) in [
                (
                    "Name",
                    Value::CharArray(runmat_value::CharArray::new_row("typed fixture")),
                ),
                ("Index", Value::Num(f64::from(index))),
                ("TotalMemory", Value::Num(1024.0)),
                ("SupportsDouble", Value::Bool(true)),
                ("DeviceAvailable", Value::Bool(true)),
                ("DeviceSelected", Value::Bool(true)),
            ] {
                let actual = read(&runtime, value.value().clone(), name)
                    .expect("normal member getter receives issued handle");
                assert_eq!(actual.value(), &expected, "property {name}");
            }
            assert!(
                matches!(read(&runtime, value.value().clone(), "AvailableMemory").unwrap().value(), Value::Num(free) if free.is_nan()),
                "missing backend measurements are NaN, never an allocation limit"
            );
            assert!(
                read(
                    &runtime,
                    value.value().clone(),
                    "__runmat_gpudevice_provider"
                )
                .is_err(),
                "backing identity stays private"
            );
            assert!(
                read(&super::runtime(), value.value().clone(), "Name").is_err(),
                "public dispatch must not bypass session identity"
            );
            let Value::HandleObject(mut invalid) = value.value().clone() else {
                panic!("handle")
            };
            invalid.valid = false;
            assert!(
                read(&runtime, Value::HandleObject(invalid), "Name").is_err(),
                "invalid handle remains rejected before getter execution"
            );
        });
    }

    #[test]
    fn registered_gpu_members_match_inferred_properties_and_reject_bad_assignments() {
        use crate::value_fact::value_fact;
        use runmat_builtins::{builtin_catalog_entry_by_name, infer_catalog_call};
        use runmat_types::{
            CallRequest, LiteralContext, LiteralValue, OutputSelection, RequestedOutputCount,
            ValueKindFact,
        };

        fixture(|runtime, supervisor, host| {
            let root = call(&runtime, &supervisor, &host, vec![]).unwrap();
            let device = root.value().clone();
            let compare = |name: &str, args: &[Value], n: usize, valid: bool| {
                let entry = builtin_catalog_entry_by_name(name).unwrap();
                let request = CallRequest {
                    arguments: args.iter().map(value_fact).collect(),
                    literals: LiteralContext::new(
                        args.iter()
                            .map(|arg| match arg {
                                Value::String(_) | Value::CharArray(_) => {
                                    LiteralValue::String(String::try_from(arg).unwrap())
                                }
                                _ => LiteralValue::Unknown,
                            })
                            .collect(),
                    ),
                    outputs: OutputSelection::new(RequestedOutputCount::Exactly(n)),
                };
                let inferred = infer_catalog_call(entry, &request);
                let actual = host
                    .block_on(supervisor.drive_until(runtime.scope(
                        crate::call_builtin_sequence_async_with_outputs_in_context(
                            &runtime, name, args, n,
                        ),
                    )))
                    .unwrap();
                assert_eq!(
                    inferred.diagnostics.is_empty(),
                    valid,
                    "{name} -> {n}: {:?}",
                    inferred.diagnostics
                );
                assert_eq!(
                    actual.is_ok(),
                    valid,
                    "{name} -> {n}: {:?}",
                    actual.as_ref().err()
                );
                if !valid {
                    return;
                }
                let result = actual.unwrap();
                assert_eq!(result.value().len(), n, "{name}");
                assert_eq!(inferred.outputs.len(), n, "{name}");
                if let Some(value) = result.value().iter().next() {
                    let got = value_fact(value);
                    let expected = &inferred.outputs[0];
                    match (&got.kind, &expected.kind) {
                        (ValueKindFact::Object(a), ValueKindFact::Object(b)) => {
                            assert_eq!(a.runtime_class, b.runtime_class, "{name}");
                            assert_eq!(a.handle_semantics, b.handle_semantics, "{name}");
                        }
                        _ => assert_eq!(got.kind, expected.kind, "{name}"),
                    }
                    if matches!(expected.kind, ValueKindFact::Character) {
                        assert!(
                            matches!(value, Value::CharArray(chars) if chars.rows == 1 || chars.data().is_empty()),
                            "{name}"
                        );
                    } else {
                        assert!(
                            got.shape.is_proven_equivalent(&expected.shape),
                            "{name}: {:?} vs {:?}",
                            got.shape,
                            expected.shape
                        );
                    }
                }
            };
            for property in GpuDeviceProperty::ALL {
                let name = property.binding();
                for n in 0..=2 {
                    compare(name, std::slice::from_ref(&device), n, n <= 1);
                }
                compare(name, &[Value::Num(1.)], 1, false);
                compare(name, &[], 1, false);
                compare(name, &[device.clone(), device.clone()], 1, false);
            }
            let set = "__runmat_gpudevice_set_cache_policy";
            for (text, n, valid) in [
                ("Minimum", 0, true),
                ("MAXIMUM", 1, true),
                ("balanced", 2, false),
                ("fast", 1, false),
            ] {
                compare(set, &[device.clone(), Value::from(text)], n, valid);
            }
            compare(set, &[device.clone(), Value::Bool(true)], 1, false);
            compare(set, &[Value::Num(1.), Value::from("balanced")], 1, false);
            assert_eq!(
                *DEVICE.policy.lock().unwrap(),
                runmat_accelerate_api::GpuCachePolicy::Maximum
            );
        });
    }

    /// MATLAB R2026a GPUDevice: `D.CachePolicy` is settable to 'minimum',
    /// 'balanced' or 'maximum'; the provider applies it and reports it back.
    #[test]
    fn cache_policy_is_set_on_the_provider_and_read_back() {
        fixture(|runtime, supervisor, host| {
            let value = call(&runtime, &supervisor, &host, vec![]).unwrap();
            let device = value.value().clone();
            let _entered = runtime.enter();
            let policy = |runtime: &RuntimeContext| {
                object::read(runtime, &device, GpuDeviceProperty::CachePolicy).unwrap()
            };
            let text = |name: &str| Value::CharArray(runmat_value::CharArray::new_row(name));
            assert_eq!(policy(&runtime), text("balanced"));
            object::set_cache_policy(&runtime, device.clone(), &Value::from("Minimum")).unwrap();
            assert_eq!(policy(&runtime), text("minimum"));
            assert_eq!(
                *DEVICE.policy.lock().unwrap(),
                runmat_accelerate_api::GpuCachePolicy::Minimum
            );
            object::set_cache_policy(&runtime, device.clone(), &Value::from("maximum")).unwrap();
            assert_eq!(policy(&runtime), text("maximum"));
            let error = object::set_cache_policy(&runtime, device.clone(), &Value::from("fast"))
                .unwrap_err();
            assert_eq!(
                error.identifier(),
                Some("RunMat:gpuDevice:InvalidCachePolicy")
            );
            assert_eq!(
                policy(&runtime),
                text("maximum"),
                "a refused value changes nothing"
            );
        });
    }

    /// `wait(d)` by name is how the VM's future-wait instruction falls back
    /// for a receiver that is not a future: the device's own method runs.
    #[test]
    fn wait_by_name_reaches_the_device_method() {
        fixture(|runtime, supervisor, host| {
            let value = call(&runtime, &supervisor, &host, vec![]).unwrap();
            let outputs = host
                .block_on(supervisor.drive_until(runtime.scope(
                    crate::call_builtin_sequence_async_with_outputs_in_context(
                        &runtime,
                        "wait",
                        &[value.value().clone()],
                        0,
                    ),
                )))
                .unwrap()
                .unwrap();
            assert!(outputs.value().is_empty());
            assert_eq!(DEVICE.waits.load(Ordering::SeqCst), 1);
        });
    }

    #[test]
    fn wait_rejects_already_stopped_before_installing_provider_work() {
        use runmat_execution::{cancellation::CancellationSource, CancellationReason};
        fixture(|runtime, supervisor, host| {
            let value = call(&runtime, &supervisor, &host, vec![]).unwrap();
            for reason in [CancellationReason::User, CancellationReason::Deadline] {
                let source = CancellationSource::new();
                source.cancel(reason);
                let stopped = runtime.clone().with_cancellation_token(source.token());
                let failure = host
                    .block_on(
                        stopped.scope(wait_device(Some(stopped.clone()), value.value().clone())),
                    )
                    .unwrap_err();
                assert!(crate::runtime_error::error_has_control_cancellation_origin(
                    &failure
                ));
                assert_eq!(stopped.cancellation().reason(), Some(reason));
                assert_eq!(DEVICE.waits.load(Ordering::SeqCst), 0);
            }
        });
    }

    #[test]
    fn pending_wait_is_cancellation_woken_without_backend_completion() {
        use runmat_execution::{cancellation::CancellationSource, CancellationReason};
        use std::{
            sync::Arc,
            task::{Context, Poll},
        };
        struct WakeCount(AtomicUsize);
        impl futures::task::ArcWake for WakeCount {
            fn wake_by_ref(this: &Arc<Self>) {
                this.0.fetch_add(1, Ordering::SeqCst);
            }
        }
        fixture(|runtime, supervisor, host| {
            let value = call(&runtime, &supervisor, &host, vec![]).unwrap();
            let source = CancellationSource::new();
            let runtime = runtime.with_cancellation_token(source.token());
            let (send, receive) = futures::channel::oneshot::channel();
            *DEVICE.wait_gate.lock().unwrap() = Some(receive);
            let wake = Arc::new(WakeCount(AtomicUsize::new(0)));
            let waker = futures::task::waker(wake.clone());
            let mut cx = Context::from_waker(&waker);
            let mut pending =
                Box::pin(runtime.scope(wait_device(Some(runtime.clone()), value.value().clone())));
            assert!(pending.as_mut().poll(&mut cx).is_pending());
            assert_eq!(DEVICE.waits.load(Ordering::SeqCst), 1);
            source.cancel(CancellationReason::Deadline);
            assert!(wake.0.load(Ordering::SeqCst) > 0);
            let Poll::Ready(Err(failure)) = pending.as_mut().poll(&mut cx) else {
                panic!("cancel must complete without backend callback")
            };
            assert!(crate::runtime_error::error_has_control_cancellation_origin(
                &failure
            ));
            assert_eq!(
                runtime.cancellation().reason(),
                Some(CancellationReason::Deadline)
            );
            assert!(
                send.send(()).is_err(),
                "logical wait receiver retired without a completion signal"
            );
        });
    }

    #[test]
    fn reset_retires_inherited_other_provider_scopes_but_preserves_peer_epochs() {
        fixture(|runtime, supervisor, host| {
            let scope = runtime.gpu_device_allocation_scope().unwrap();
            let peer = super::runtime().gpu_device_allocation_scope().unwrap();
            DEVICE.scopes.lock().unwrap().extend([scope, peer]);
            OTHER.scopes.lock().unwrap().extend([scope, peer]);
            let index = {
                let _selected = runtime.enter();
                futures::executor::block_on(current_device(&runtime))
                    .unwrap()
                    .1
            };
            let value = call(
                &runtime,
                &supervisor,
                &host,
                vec![Value::Int(IntValue::U32(index))],
            )
            .unwrap();
            assert!(matches!(value.value(), Value::HandleObject(_)));
            assert_eq!(&*DEVICE.scopes.lock().unwrap(), &[peer]);
            assert_eq!(&*OTHER.scopes.lock().unwrap(), &[peer]);
            assert_eq!(
                runtime.gpu_device_allocation_scope().unwrap(),
                scope.successor().unwrap()
            );
            call(
                &runtime,
                &supervisor,
                &host,
                vec![Value::Tensor(Tensor::zeros(vec![0, 0]))],
            )
            .unwrap();
            let _selected = runtime.enter();
            assert!(
                runmat_accelerate_api::provider().is_none(),
                "deselection cannot fall through to default/registry"
            );
            assert_eq!(
                availability::can_use_gpu_builtin(
                    Some(runtime.clone()),
                    test_support::builtin_arguments(vec![]),
                )
                .unwrap(),
                Value::Bool(false)
            );
            assert!(runmat_accelerate_api::provider_for_device(DEVICE.id).is_none());
            assert!(runmat_accelerate_api::validate_device_allocation_scope(None).is_err());
            assert_eq!(
                object::read(&runtime, value.value(), GpuDeviceProperty::DeviceSelected).unwrap(),
                Value::Bool(false)
            );
        });
    }

    #[test]
    fn dropped_awaiting_caller_does_not_abandon_reset_or_publish_old_scope() {
        use std::task::Poll;
        fixture(|runtime, supervisor, host| {
            let scope = runtime.gpu_device_allocation_scope().unwrap();
            let (send, receive) = futures::channel::oneshot::channel();
            *DEVICE.gate.lock().unwrap() = Some(receive);
            host.block_on(supervisor.drive_until(async {
                let mut caller = Box::pin(runtime.scope(runtime.reset_gpu_device(&DEVICE, false)));
                std::future::poll_fn(|cx| {
                    assert!(caller.as_mut().poll(cx).is_pending());
                    Poll::Ready(())
                })
                .await;
                let retained = runtime
                    .gpu_device_reset_lease_for_test()
                    .expect("supervisor owns reset");
                drop(caller);
                {
                    let _selected = runtime.enter();
                    assert!(runmat_accelerate_api::validate_device_allocation_scope(None).is_err());
                    assert!(
                        runmat_accelerate_api::validate_device_allocation_scope(Some(scope))
                            .is_err()
                    );
                    assert!(runmat_accelerate_api::provider().is_none());
                    assert_eq!(
                        availability::can_use_gpu_builtin(
                            Some(runtime.clone()),
                            test_support::builtin_arguments(vec![]),
                        )
                        .unwrap(),
                        Value::Bool(false),
                        "an in-flight reset fences the selected GPU"
                    );
                }
                send.send(()).unwrap();
                retained.join().await;
            }))
            .unwrap();
            let _selected = runtime.enter();
            assert!(runmat_accelerate_api::validate_device_allocation_scope(Some(scope)).is_err());
            assert!(
                runmat_accelerate_api::validate_device_allocation_scope(scope.successor()).is_ok()
            );
        });
    }

    #[test]
    fn failure_retains_typed_source_and_epoch_and_explicit_retry_keeps_authority() {
        use std::error::Error;
        fixture(|runtime, supervisor, host| {
            let scope = runtime.gpu_device_allocation_scope().unwrap();
            DEVICE.fail.store(true, Ordering::SeqCst);
            let failure = host
                .block_on(
                    supervisor.drive_until(runtime.scope(runtime.reset_gpu_device(&DEVICE, false))),
                )
                .unwrap()
                .unwrap_err();
            let mut source: &(dyn Error + 'static) = &failure;
            let mut found = false;
            loop {
                found |= source.is::<PhysicalFailure>();
                match source.source() {
                    Some(next) => source = next,
                    None => break,
                }
            }
            assert!(
                found,
                "the actual backend source survives the retained failure receipt"
            );
            let _selected = runtime.enter();
            assert!(runmat_accelerate_api::provider().is_none());
            assert!(runmat_accelerate_api::validate_device_allocation_scope(None).is_err());
            drop(_selected);
            DEVICE.fail.store(false, Ordering::SeqCst);
            host.block_on(
                supervisor.drive_until(runtime.scope(runtime.reset_gpu_device(&DEVICE, false))),
            )
            .unwrap()
            .unwrap();
            assert_eq!(runtime.gpu_device_allocation_scope(), scope.successor());
        });
    }

    #[cfg(feature = "wgpu")]
    #[test]
    #[ignore = "requires actual WGPU adapter; required native physical reset witness"]
    fn gpu_device_wgpu_reports_facts_and_retires_only_its_session() {
        use runmat_accelerate::backend::wgpu::provider as wgpu_provider;
        let _guard = test_support::accel_test_lock();
        let provider =
            wgpu_provider::register_wgpu_provider(wgpu_provider::WgpuProviderOptions::default())
                .expect("required physical WGPU adapter");
        assert!(
            provider.gpu_compute_available(),
            "this witness requires a physical GPU, not a CPU fallback"
        );
        let owner = runtime();
        let peer = runtime();
        let host = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let supervisor = RuntimeLocalTaskSupervisor::new();
        let owner = owner.clone().with_service_ports(
            RuntimeServicePorts::default()
                .with_local_tasks(supervisor.submission_port(owner.local_identity())),
        );
        let make = |runtime: &RuntimeContext| {
            let _selected = runtime.enter();
            provider
                .upload(&runmat_accelerate_api::HostTensorView {
                    data: &[1.0, 2.0],
                    shape: &[2, 1],
                })
                .unwrap()
        };
        let old = make(&owner);
        let still_live = make(&peer);
        let value = call(&owner, &supervisor, &host, vec![]).unwrap();
        let available = |runtime: &RuntimeContext| {
            availability::can_use_gpu_builtin(
                Some(runtime.clone()),
                test_support::builtin_arguments(vec![]),
            )
            .unwrap()
        };
        assert_eq!(available(&owner), Value::Bool(true));
        {
            let _selected = owner.enter();
            assert!(object::read(&owner, value.value(), GpuDeviceProperty::TotalMemory).is_err());
            assert!(
                object::read(&owner, value.value(), GpuDeviceProperty::AvailableMemory).is_err()
            );
            assert!(
                matches!(object::read(&owner, value.value(), GpuDeviceProperty::Name).unwrap(), Value::CharArray(name) if !name.data().is_empty())
            );
        }
        host.block_on(supervisor.drive_until(owner.scope(owner.reset_gpu_device(provider, false))))
            .unwrap()
            .unwrap();
        assert!(old.allocation_lease().validate_live().is_err());
        assert!(still_live.allocation_lease().validate_live().is_ok());
        assert_eq!(available(&owner), Value::Bool(true));
        assert_eq!(available(&peer), Value::Bool(true));
    }
}
