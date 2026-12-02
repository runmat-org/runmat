//! Elementwise Student-t distribution moments.
use super::*;
use crate::context::host_allocation::CapturedHostAllocation;
mod gpu;
mod host;

#[runtime_builtin(
    name = "tstat",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::stats::summary::distributions::tstat"
)]
pub(crate) async fn tstat_context(
    runtime: Option<crate::context::RuntimeContext>,
    nu: Value,
) -> BuiltinResult<Value> {
    evaluate(runtime.as_ref(), nu).await
}

fn admit_workspace(runtime: Option<&crate::context::RuntimeContext>) -> BuiltinResult<()> {
    crate::context::host_allocation::require_unbounded_workspace(
        runtime, "tstat",
        "finite host-memory execution is unsupported; moment output and provider restoration storage do not yet have a complete resource bound",
    )
}

async fn evaluate(
    runtime: Option<&crate::context::RuntimeContext>,
    nu: Value,
) -> BuiltinResult<Value> {
    let count = crate::output_count::current_output_count_in(runtime).unwrap_or(1);
    if count > 2 {
        return Err(normal_error("tstat", "tstat: expected at most two outputs"));
    }
    // Reject unsupported classes before gathering a resident payload.
    if !matches!(&nu, Value::Num(_) | Value::Tensor(_) | Value::GpuTensor(_))
        || is_typed_integer_value(&nu)
        || is_logical_value(&nu)
    {
        return Err(normal_error(
            "tstat",
            "tstat: nu must be real single or double",
        ));
    }
    let authority = runtime
        .map(|runtime| {
            CapturedHostAllocation::capture(runtime)
                .map(|authority| (runtime, authority))
                .map_err(|source| host::allocation_error(runtime, source))
        })
        .transpose()?;
    if let Some((runtime, authority)) = &authority {
        if authority.control_owner().is_some() && !matches!(&nu, Value::GpuTensor(_)) {
            return host::evaluate(runtime, authority, &nu, count.max(1)).await;
        }
    }
    // The selected GPU transaction does not yet have a complete managed
    // bound for recipe scratch, provider registration and output metadata.
    admit_workspace(runtime)?;
    let check = || {
        if let Some((runtime, authority)) = &authority {
            authority
                .check(runtime)
                .map_err(|source| host::allocation_error(runtime, source))?;
        }
        Ok::<(), RuntimeError>(())
    };
    let mut cooperation = super::super::inferential::Cooperation::new(runtime);
    cooperation.completed(0).await?;
    check()?;
    if let Value::GpuTensor(input) = &nu {
        if let Some(output) = gpu::evaluate(runtime, input, count, &check).await? {
            return Ok(output);
        }
    }
    numeric_inputs("tstat", &[&nu], NumericShapePolicy::Broadcast)?;
    let rest = crate::call::FunctionArgumentView::from_slice(&[]);
    let (mean_plan, variance_plan) = {
        let _selected = runtime.map(crate::context::RuntimeContext::enter);
        let mean = NormalOutputPlan::inspect("tstat", &nu, rest)?;
        let variance = (count == 2)
            .then(|| NormalOutputPlan::inspect("tstat", &nu, rest))
            .transpose()?;
        (mean, variance)
    };
    let nu = {
        use std::{future::Future, task::Poll};

        // Readback can suspend inside the provider. Recheck the starting host
        // allocation policy before each poll and before accepting its result.
        let mut gather = std::pin::pin!(admission::normal_value_to_tensor_in_context(
            "tstat", "nu", nu, runtime,
        ));
        std::future::poll_fn(|cx| {
            if let Err(error) = check() {
                return Poll::Ready(Err(error));
            }
            gather.as_mut().poll(cx).map(|result| check().and(result))
        })
        .await?
    };
    let shape = nu.shape().to_vec();
    let mut means = Vec::with_capacity(nu.len());
    let mut variances = Vec::with_capacity(if count == 2 { nu.len() } else { 0 });
    let quantum = runtime.map_or(1024, host::scan_quantum);
    for start in (0..nu.len()).step_by(quantum) {
        let end = start.saturating_add(quantum).min(nu.len());
        for index in start..end {
            let value = match nu
                .numeric_value_at(index)
                .expect("validated floating tensor")
            {
                NumericScalar::F64(value) => value,
                NumericScalar::F32(value) => f64::from(value),
                _ => unreachable!("admitted real floating input"),
            };
            let (mean, variance) = moments(value);
            means.push(mean);
            if count == 2 {
                variances.push(variance);
            }
        }
        cooperation.completed(end - start).await?;
        check()?;
    }
    cooperation.completed(0).await?;
    let finish = |plan: NormalOutputPlan, shape, data| {
        check()?;
        let result = {
            let _selected = runtime.map(crate::context::RuntimeContext::enter);
            plan.finish("tstat", shape, data)
        };
        check()?;
        result
    };
    if let Some(variance_plan) = variance_plan {
        let mean = finish(mean_plan, shape.clone(), means)?;
        let variance = finish(variance_plan, shape, variances)?;
        Ok(Value::output_list(vec![mean, variance]))
    } else {
        finish(mean_plan, shape, means)
    }
}

#[cfg(test)]
async fn tstat_builtin(nu: Value) -> BuiltinResult<Value> {
    evaluate(None, nu).await
}

fn moments(nu: f64) -> (f64, f64) {
    let mean = if nu > 1.0 { 0.0 } else { f64::NAN };
    // MATLAB reports undefined variance as NaN, including 1 < nu <= 2.
    // nu = Inf takes the limit of the documented formula: nu/(nu-2) =
    // 1/(1-2/nu) -> 1, the standard normal variance (Inf/Inf would be NaN).
    let variance = if nu == f64::INFINITY {
        1.0
    } else if nu > 2.0 {
        nu / (nu - 2.0)
    } else {
        f64::NAN
    };
    (mean, variance)
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures::executor::block_on;
    use runmat_value::IntValue;

    struct Finite(crate::context::host_effect::ManagedHostEffectLedger);
    impl crate::context::RuntimeParallelService for Finite {
        fn supports(&self, _: crate::context::ParallelCapability) -> bool {
            false
        }
        fn placement_resources(&self) -> crate::context::RuntimeParallelResources {
            let snapshot = self.0.snapshot();
            crate::context::RuntimeParallelResources {
                memory_available_bytes: Some(snapshot.free_bytes()),
                epoch: snapshot.epoch,
                ..Default::default()
            }
        }
        fn managed_host_effect_ledger(
            &self,
        ) -> Option<crate::context::host_effect::ManagedHostEffectLedger> {
            Some(self.0.clone())
        }
    }

    #[test]
    fn finite_host_scalar_executes_without_retained_payload_and_preserves_typed_cancellation() {
        use crate::context::{
            host_effect::ManagedHostEffectLedger, RuntimeContext, RuntimeServicePorts,
        };
        use std::rc::Rc;
        let ledger = ManagedHostEffectLedger::new(1024 * 1024);
        let runtime =
            RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
                .with_service_ports(
                    RuntimeServicePorts::default().with_parallel(Rc::new(Finite(ledger.clone()))),
                );
        let before = ledger.snapshot().free_bytes();
        assert_eq!(
            block_on(evaluate(Some(&runtime), Value::Num(3.0))).unwrap(),
            Value::Num(0.0)
        );
        assert_eq!(ledger.snapshot().free_bytes(), before);
        let cancellation = runmat_execution::cancellation::CancellationSource::new();
        let runtime =
            RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
                .with_cancellation_token(cancellation.token());
        runtime.set_error_namespace("MomentsScope");
        cancellation.cancel(runmat_execution::CancellationReason::User);
        let error = block_on(evaluate(Some(&runtime), Value::Num(3.0))).unwrap_err();
        assert_eq!(error.identifier(), Some("MomentsScope:Cancelled"));
        assert!(crate::runtime_error::error_has_control_cancellation_origin(
            &error
        ));
    }

    #[test]
    fn finite_host_outputs_retain_exact_claims_without_input_copy_or_scan_scratch() {
        use crate::context::{
            host_allocation::HostAllocationPlan, host_effect::ManagedHostEffectLedger,
            RuntimeContext, RuntimeServicePorts,
        };
        use runmat_value::OutputListStorage;
        use std::rc::Rc;
        for single in [false, true] {
            for shape in [vec![2, 1, 2], vec![0, 3]] {
                for count in [1, 2] {
                    let ledger = ManagedHostEffectLedger::new(1024 * 1024);
                    let runtime = RuntimeContext::new(Rc::new(
                        crate::execution::RuntimeExecutionService::new(),
                    ))
                    .with_service_ports(
                        RuntimeServicePorts::default()
                            .with_parallel(Rc::new(Finite(ledger.clone()))),
                    );
                    let len = shape.iter().product();
                    let input = if single {
                        Tensor::from_f32(vec![3.0; len], shape.clone()).unwrap()
                    } else {
                        Tensor::new(vec![3.0; len], shape.clone()).unwrap()
                    };
                    let dtype = input.numeric_dtype();
                    let mut quote = HostAllocationPlan::retained_tensor_bytes(dtype, &shape)
                        .unwrap()
                        * count as u64;
                    if count == 2 {
                        quote += HostAllocationPlan::retained_exact_output_bytes(
                            OutputListStorage::requested_bytes(2).unwrap() as u64,
                            1,
                        )
                        .unwrap();
                    }
                    let _count = {
                        let _selected = runtime.enter();
                        crate::output_count::push_output_count(Some(count)).unwrap()
                    };
                    let before = ledger.snapshot().free_bytes();
                    let output = block_on(evaluate(Some(&runtime), Value::Tensor(input))).unwrap();
                    let values = match &output {
                        Value::OutputList(values) => values.as_slice(),
                        value => std::slice::from_ref(value),
                    };
                    for (index, value) in values.iter().enumerate() {
                        let Value::Tensor(tensor) = value else {
                            panic!("shaped floating output")
                        };
                        assert_eq!(tensor.shape(), shape);
                        assert_eq!(tensor.numeric_dtype(), dtype);
                        assert_eq!(
                            tensor.materialize_f64(),
                            vec![if index == 0 { 0.0 } else { 3.0 }; len]
                        );
                    }
                    assert_eq!(before - ledger.snapshot().free_bytes(), quote);
                    let retained = output.clone();
                    drop(output);
                    assert_eq!(before - ledger.snapshot().free_bytes(), quote);
                    drop(retained);
                    assert_eq!(before, ledger.snapshot().free_bytes());
                }
            }
        }
    }

    #[test]
    fn finite_capacity_denial_releases_all_partial_outputs_and_gpu_route_stays_closed() {
        use crate::builtins::common::test_support;
        use crate::context::{
            host_effect::ManagedHostEffectLedger, RuntimeContext, RuntimeServicePorts,
        };
        use std::rc::Rc;
        let ledger = ManagedHostEffectLedger::new(1);
        let runtime =
            RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
                .with_service_ports(
                    RuntimeServicePorts::default().with_parallel(Rc::new(Finite(ledger.clone()))),
                );
        let input = Tensor::new(vec![3.0; 64], vec![8, 8]).unwrap();
        let before = ledger.snapshot().free_bytes();
        let error = block_on(evaluate(Some(&runtime), Value::Tensor(input))).unwrap_err();
        assert_eq!(error.gpu_gather_retry, crate::GpuGatherRetry::Never);
        assert_eq!(before, ledger.snapshot().free_bytes());
        test_support::with_test_provider(|provider| {
            let source =
                gpu_helpers::upload_tensor(provider, &Tensor::new(vec![3.0], vec![1, 1]).unwrap())
                    .unwrap();
            let error = block_on(evaluate(Some(&runtime), Value::GpuTensor(source))).unwrap_err();
            assert_eq!(
                error.identifier(),
                Some("RunMat:Placement:InsufficientResourceEvidence")
            );
            assert_eq!(error.gpu_gather_retry, crate::GpuGatherRetry::Never);
        });
    }

    #[test]
    fn managed_host_scan_preserves_turn_cancellation_and_releases_partial_results() {
        use crate::context::{
            host_effect::ManagedHostEffectLedger, RuntimeContext, RuntimeServicePorts,
        };
        use crate::execution::{
            CpuCooperationPolicy, ExecutionServiceError, RuntimeExecutionService,
        };
        use std::{num::NonZeroU64, rc::Rc};
        fn cancelled_turn(
        ) -> crate::context::RuntimeServiceFuture<Result<(), ExecutionServiceError>> {
            Box::pin(async { Err(ExecutionServiceError::Cancelled) })
        }
        let ledger = ManagedHostEffectLedger::new(1024 * 1024);
        let execution = RuntimeExecutionService::new().with_cpu_task_turn(
            CpuCooperationPolicy::WorkQuantum(NonZeroU64::new(1).unwrap()),
            cancelled_turn,
        );
        let runtime = RuntimeContext::new(Rc::new(execution)).with_service_ports(
            RuntimeServicePorts::default().with_parallel(Rc::new(Finite(ledger.clone()))),
        );
        runtime.set_error_namespace("MomentsTurnScope");
        let _count = {
            let _selected = runtime.enter();
            crate::output_count::push_output_count(Some(2)).unwrap()
        };
        let baseline = ledger.snapshot();
        let error = block_on(evaluate(
            Some(&runtime),
            Value::Tensor(Tensor::new(vec![3.0; 4], vec![2, 2]).unwrap()),
        ))
        .unwrap_err();
        assert_eq!(error.identifier(), Some("MomentsTurnScope:Cancelled"));
        assert!(crate::runtime_error::error_has_control_cancellation_origin(
            &error
        ));
        let after = ledger.snapshot();
        assert!(after.peak_reserved_bytes > baseline.peak_reserved_bytes);
        assert_eq!(after.live_reserved_bytes, baseline.live_reserved_bytes);
    }

    #[test]
    fn moment_scan_refuses_a_changed_host_policy_and_releases_partial_results() {
        use crate::context::{
            host_effect::ManagedHostEffectLedger, RuntimeContext, RuntimeParallelResources,
            RuntimeParallelService, RuntimeServicePorts,
        };
        use crate::execution::{
            CpuCooperationPolicy, ExecutionServiceError, RuntimeExecutionService,
        };
        use std::{
            cell::Cell,
            future::Future,
            num::NonZeroU64,
            rc::Rc,
            task::{Context, Poll},
        };

        struct Switchable {
            ledger: ManagedHostEffectLedger,
            finite: Cell<bool>,
        }
        impl RuntimeParallelService for Switchable {
            fn supports(&self, _: crate::context::ParallelCapability) -> bool {
                false
            }
            fn placement_resources(&self) -> RuntimeParallelResources {
                let snapshot = self.ledger.snapshot();
                RuntimeParallelResources {
                    memory_available_bytes: self.finite.get().then(|| snapshot.free_bytes()),
                    epoch: snapshot.epoch,
                    ..Default::default()
                }
            }
            fn managed_host_effect_ledger(&self) -> Option<ManagedHostEffectLedger> {
                Some(self.ledger.clone())
            }
        }
        fn later_turn() -> crate::context::RuntimeServiceFuture<Result<(), ExecutionServiceError>> {
            let mut yielded = false;
            Box::pin(std::future::poll_fn(move |cx| {
                if std::mem::replace(&mut yielded, true) {
                    Poll::Ready(Ok(()))
                } else {
                    cx.waker().wake_by_ref();
                    Poll::Pending
                }
            }))
        }

        for finite in [true, false] {
            let ledger = ManagedHostEffectLedger::new(1024 * 1024);
            let parallel = Rc::new(Switchable {
                ledger: ledger.clone(),
                finite: Cell::new(finite),
            });
            let execution = RuntimeExecutionService::new().with_cpu_task_turn(
                CpuCooperationPolicy::WorkQuantum(NonZeroU64::new(1).unwrap()),
                later_turn,
            );
            let runtime = RuntimeContext::new(Rc::new(execution))
                .with_service_ports(RuntimeServicePorts::default().with_parallel(parallel.clone()));
            let baseline = ledger.snapshot().free_bytes();
            let input = Value::Tensor(Tensor::new(vec![3.0; 4], vec![2, 2]).unwrap());
            let mut call = std::pin::pin!(evaluate(Some(&runtime), input));
            let waker = futures::task::noop_waker();
            let mut cx = Context::from_waker(&waker);
            assert!(call.as_mut().poll(&mut cx).is_pending());
            if finite {
                assert!(ledger.snapshot().free_bytes() < baseline);
            }
            parallel.finite.set(!finite);
            let Poll::Ready(Err(error)) = call.as_mut().poll(&mut cx) else {
                panic!("the original policy no longer permits publishing the moments");
            };
            assert_eq!(error.gpu_gather_retry, crate::GpuGatherRetry::Never);
            assert_eq!(ledger.snapshot().free_bytes(), baseline);
        }
    }

    #[test]
    fn moments_cover_undefined_fractional_and_normal_limit() {
        for nu in [f64::NEG_INFINITY, -1.0, 0.0, 0.5, 1.0, f64::NAN] {
            let (mean, variance) = moments(nu);
            assert!(mean.is_nan());
            assert!(variance.is_nan());
        }
        for nu in [1.5, 2.0] {
            let (mean, variance) = moments(nu);
            assert_eq!(mean, 0.0);
            assert!(variance.is_nan());
        }
        assert_eq!(moments(3.0), (0.0, 3.0));
        assert_eq!(moments(4.5), (0.0, 1.8));
        assert_eq!(moments(f64::INFINITY), (0.0, 1.0));
    }

    #[test]
    fn mean_preserves_single_shape_and_empty_arrays() {
        for shape in [vec![2, 1, 2], vec![0, 3]] {
            let len = shape.iter().product();
            let input = Tensor::from_f32(vec![3.0; len], shape.clone()).unwrap();
            let Value::Tensor(output) = block_on(tstat_builtin(Value::Tensor(input))).unwrap()
            else {
                panic!("single output must remain a single tensor")
            };
            assert_eq!(output.shape(), shape);
            assert_eq!(output.numeric_dtype(), NumericDType::F32);
            assert_eq!(output.materialize_f64(), vec![0.0; len]);
        }
    }

    #[test]
    fn rejects_nonfloating_inputs() {
        for input in [
            Value::Bool(true),
            Value::Int(IntValue::I32(3)),
            Value::from("3"),
            Value::Complex(3.0, 1.0),
        ] {
            assert!(block_on(tstat_builtin(input)).is_err());
        }
    }

    #[test]
    fn requested_outputs_include_variance_and_reject_excess() {
        {
            let _count = crate::output_count::push_output_count(Some(2)).unwrap();
            let Value::OutputList(values) = block_on(tstat_builtin(Value::Num(3.0))).unwrap()
            else {
                panic!("two outputs")
            };
            assert_eq!(values.as_slice(), &[Value::Num(0.0), Value::Num(3.0)]);
        }
        let _count = crate::output_count::push_output_count(Some(3)).unwrap();
        assert!(block_on(tstat_builtin(Value::Num(3.0))).is_err());

        let selected = crate::context::RuntimeContext::new(std::rc::Rc::new(
            crate::execution::RuntimeExecutionService::new(),
        ));
        assert_eq!(
            block_on(evaluate(Some(&selected), Value::Num(3.0))).unwrap(),
            Value::Num(0.0),
            "an unscoped selected invocation must not inherit a foreign request"
        );
    }

    #[test]
    fn resident_single_moments_return_through_the_input_owner() {
        use crate::builtins::common::test_support;
        use crate::context::{
            host_effect::ManagedHostEffectLedger, RuntimeAccelerationPolicy, RuntimeContext,
            RuntimeProviderPreference, RuntimeServicePorts,
        };
        use crate::execution::RuntimeExecutionService;
        use runmat_execution::identity::{AttemptId, ExecutionScopeId, PoolId, TaskId, WorkerId};
        use std::rc::Rc;

        test_support::with_test_provider(|provider| {
            let input = Tensor::from_f32(vec![3.0, 4.0], vec![1, 2]).unwrap();
            let source = gpu_helpers::upload_tensor(provider, &input).unwrap();
            let runtime = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
            let _count = {
                let _selected = runtime.enter();
                crate::output_count::push_output_count(Some(2)).unwrap()
            };
            let foreign = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()))
                .with_service_ports(
                    RuntimeServicePorts::default()
                        .with_parallel(Rc::new(Finite(ManagedHostEffectLedger::new(1)))),
                );
            let result = {
                let _foreign = foreign.enter();
                let _no_device = foreign.enter_execution_assignment(Some(
                    runmat_execution::ProgramExecutionAssignment {
                        scope_id: ExecutionScopeId::derive(&[b"tstat-foreign"]),
                        pool_id: PoolId::derive(&[b"tstat-foreign"]),
                        task_id: TaskId::derive(&[b"tstat-foreign"]),
                        attempt_id: AttemptId::derive(&[b"tstat-foreign"]),
                        worker_id: WorkerId::derive(&[b"tstat-foreign"]),
                        backend: runmat_execution::PoolBackend::LocalProcesses,
                        resources: Default::default(),
                    },
                ));
                block_on(evaluate(Some(&runtime), Value::GpuTensor(source.clone())))
            };
            let Value::OutputList(values) = result.unwrap() else {
                panic!("two outputs from the selected runtime")
            };
            for value in values.as_slice() {
                let Value::GpuTensor(handle) = value else {
                    panic!("resident output")
                };
                assert_eq!(handle.device_id(), source.device_id());
                assert_eq!(
                    runmat_accelerate_api::handle_precision(handle),
                    Some(ProviderPrecision::F32)
                );
                assert!(
                    gpu_helpers::exact_provider_for_handle(handle).is_some_and(|owner| {
                        runmat_accelerate_api::same_provider_instance(owner, provider)
                    })
                );
            }
            assert_eq!(
                test_support::gather(values.as_slice()[0].clone())
                    .unwrap()
                    .materialize_f64(),
                vec![0.0, 0.0]
            );
            assert_eq!(
                test_support::gather(values.as_slice()[1].clone())
                    .unwrap()
                    .materialize_f64(),
                vec![3.0, 2.0]
            );

            // Readback is allowed through the input's exact owner even when
            // the selected Runtime is not allowed to allocate a GPU result.
            let readback_only = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()))
                .with_acceleration_policy(RuntimeAccelerationPolicy {
                    enabled: false,
                    provider: RuntimeProviderPreference::Auto,
                    automatic_offload: false,
                    allow_host_fallback: false,
                    calibrate: false,
                });
            let _foreign = runtime.enter();
            let error = block_on(evaluate(Some(&readback_only), Value::GpuTensor(source)))
                .expect_err("an ambient runtime cannot authorize selected GPU restoration");
            assert!(error.to_string().contains("no acceleration provider owns"));
            assert_eq!(error.gpu_gather_retry, crate::GpuGatherRetry::Never);
        });
    }

    #[test]
    fn resident_readback_does_not_resume_after_host_policy_changes() {
        use crate::context::{
            host_effect::ManagedHostEffectLedger, ParallelCapability, RuntimeContext,
            RuntimeParallelResources, RuntimeParallelService, RuntimeServicePorts,
        };
        use crate::execution::RuntimeExecutionService;
        use runmat_accelerate_api::{
            test_support::TestAllocationOwner, AccelDownloadFuture, AccelNumericDownloadFuture,
            AccelProvider, GpuTensorStorage, HostNumericDataOwned, HostNumericTensorOwned,
            HostTensorView, NumericElementType, ProviderExecutedRealElementwise,
            ProviderExecutionFuture, ProviderExecutionResult, ProviderRealElementwiseOperation,
            ProviderRealElementwiseOutputRoute, ProviderRealElementwisePhysicalProposal,
            ProviderRealElementwiseRecipe, ProviderRealElementwiseRequest, ThreadProviderGuard,
        };
        use std::{
            cell::Cell,
            future::Future,
            rc::Rc,
            sync::atomic::{AtomicBool, AtomicUsize, Ordering},
            task::{Context, Poll},
        };

        struct SwitchableParallel {
            finite: Cell<bool>,
            ledger: ManagedHostEffectLedger,
        }
        impl RuntimeParallelService for SwitchableParallel {
            fn supports(&self, _: ParallelCapability) -> bool {
                false
            }

            fn placement_resources(&self) -> RuntimeParallelResources {
                let snapshot = self.ledger.snapshot();
                RuntimeParallelResources {
                    memory_available_bytes: self.finite.get().then_some(snapshot.free_bytes()),
                    epoch: snapshot.epoch,
                    ..Default::default()
                }
            }

            fn managed_host_effect_ledger(&self) -> Option<ManagedHostEffectLedger> {
                Some(self.ledger.clone())
            }
        }

        struct DelayedProvider {
            owner: TestAllocationOwner,
            polls: AtomicUsize,
            resident: bool,
            finite_device: AtomicBool,
        }
        impl AccelProvider for DelayedProvider {
            fn device_id(&self) -> u32 {
                self.owner.device_id()
            }

            fn device_info(&self) -> String {
                "tstat pending readback fixture".into()
            }

            fn placement_resources(&self) -> runmat_execution::ProviderResourceSnapshot {
                runmat_execution::ProviderResourceSnapshot {
                    device_id: self.device_id(),
                    capacity_bytes: self.finite_device.load(Ordering::SeqCst).then_some(64),
                    ..Default::default()
                }
            }

            fn upload(&self, _: &HostTensorView<'_>) -> anyhow::Result<GpuTensorHandle> {
                anyhow::bail!("unexpected restore upload")
            }

            fn download<'a>(&'a self, _: &'a GpuTensorHandle) -> AccelDownloadFuture<'a> {
                Box::pin(async { anyhow::bail!("expected numeric readback") })
            }

            fn download_numeric<'a>(
                &'a self,
                _: &'a GpuTensorHandle,
            ) -> AccelNumericDownloadFuture<'a> {
                assert!(!self.resident, "a selected native recipe must not download");
                Box::pin(std::future::poll_fn(|_| {
                    if self.polls.fetch_add(1, Ordering::SeqCst) == 0 {
                        return Poll::Pending;
                    }
                    Poll::Ready(Ok(HostNumericTensorOwned {
                        data: HostNumericDataOwned::F64(vec![3.0]),
                        shape: vec![1, 1],
                        storage: GpuTensorStorage::Real,
                    }))
                }))
            }

            fn propose_real_elementwise(
                &self,
                request: &ProviderRealElementwiseRequest,
            ) -> ProviderExecutionResult<Option<ProviderRealElementwisePhysicalProposal>>
            {
                assert!(
                    !self.finite_device.load(Ordering::SeqCst),
                    "no recipe planning before quota admission"
                );
                if !self.resident {
                    return Ok(None);
                }
                assert_eq!(
                    request.operation,
                    ProviderRealElementwiseOperation::StudentTMean
                );
                Ok(Some(ProviderRealElementwisePhysicalProposal {
                    output_route: ProviderRealElementwiseOutputRoute::FreshAllocation,
                    output_buffer_bytes: request.source.checked_byte_len().unwrap(),
                    workgroup_size: 64,
                    chunk_capacity: 64,
                    uniform_allocations: 1,
                    uniform_buffer_bytes: 16,
                    dispatches: 1,
                    queue_submissions: 2,
                    pipeline_key: Some(8),
                }))
            }

            fn execute_real_elementwise_recipe<'a>(
                &'a self,
                _: &'a GpuTensorHandle,
                _: &'a ProviderRealElementwiseRecipe,
                _: Option<&'a dyn runmat_execution::resource::ProviderHostMetadataAdmission>,
            ) -> ProviderExecutionFuture<'a, ProviderExecutedRealElementwise> {
                assert!(self.resident);
                Box::pin(std::future::poll_fn(|_| {
                    assert_eq!(self.polls.fetch_add(1, Ordering::SeqCst), 0);
                    Poll::Pending
                }))
            }
        }

        for native in [false, true] {
            let provider = Box::leak(Box::new(DelayedProvider {
                owner: TestAllocationOwner::new(),
                polls: AtomicUsize::new(0),
                resident: native,
                finite_device: AtomicBool::new(native),
            }));
            let _provider = ThreadProviderGuard::set(Some(provider));
            let resident = provider
                .owner
                .allocate_zeroed(vec![1, 1], NumericElementType::F64, GpuTensorStorage::Real)
                .unwrap();
            if native {
                let runtime = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
                let error = block_on(evaluate(
                    Some(&runtime),
                    Value::GpuTensor(resident.handle.clone()),
                ))
                .expect_err("a real recipe is not a finite device quota reservation");
                assert_eq!(
                    error.identifier(),
                    Some("RunMat:Placement:InsufficientResourceEvidence")
                );
                assert_eq!(provider.polls.load(Ordering::SeqCst), 0);
                provider.finite_device.store(false, Ordering::SeqCst);
            } else {
                let runtime = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()))
                    .with_acceleration_policy(crate::context::RuntimeAccelerationPolicy {
                        enabled: true,
                        provider: crate::context::RuntimeProviderPreference::Auto,
                        automatic_offload: false,
                        allow_host_fallback: false,
                        calibrate: false,
                    });
                let error = block_on(evaluate(
                    Some(&runtime),
                    Value::GpuTensor(resident.handle.clone()),
                ))
                .expect_err("a provider decline does not grant host fallback");
                assert_eq!(
                    error.identifier(),
                    Some("RunMat:Acceleration:FallbackDisabled")
                );
                assert_eq!(provider.polls.load(Ordering::SeqCst), 0);
            }
            let parallel = Rc::new(SwitchableParallel {
                finite: Cell::new(false),
                ledger: ManagedHostEffectLedger::new(1 << 20),
            });
            let runtime = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()))
                .with_service_ports(RuntimeServicePorts::default().with_parallel(parallel.clone()));
            let mut call = Box::pin(evaluate(
                Some(&runtime),
                Value::GpuTensor(resident.handle.clone()),
            ));
            let waker = futures::task::noop_waker();
            let mut cx = Context::from_waker(&waker);
            assert!(call.as_mut().poll(&mut cx).is_pending());
            assert_eq!(provider.polls.load(Ordering::SeqCst), 1);

            parallel.finite.set(true);
            let Poll::Ready(Err(error)) = call.as_mut().poll(&mut cx) else {
                panic!("the stale selected operation must stop before polling the provider again");
            };
            assert_eq!(
                error.identifier(),
                Some("RunMat:parallel:InfrastructureFailure")
            );
            assert_eq!(error.gpu_gather_retry, crate::GpuGatherRetry::Never);
            assert_eq!(provider.polls.load(Ordering::SeqCst), 1);
            assert_eq!(parallel.ledger.snapshot().live_claimed_bytes, 0);
            drop(call);
            assert_eq!(resident.probe.retirements(), 0);
        }
    }
}
