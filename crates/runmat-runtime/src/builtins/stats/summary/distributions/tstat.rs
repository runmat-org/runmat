//! Elementwise Student-t distribution moments.
use super::*;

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
    let count = crate::output_count::current_output_count().unwrap_or(1);
    if count > 2 {
        return Err(normal_error("tstat", "tstat: expected at most two outputs"));
    }
    // Refuse managed execution before shape clones, output planning or transfer.
    // This is not a capacity grant; repeat the policy check after suspension.
    admit_workspace(runtime)?;
    let mut cooperation = super::super::inferential::Cooperation::new(runtime);
    cooperation.completed(0).await?;
    admit_workspace(runtime)?;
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
    numeric_inputs("tstat", &[&nu], NumericShapePolicy::Broadcast)?;
    let mean_plan = NormalOutputPlan::inspect(
        "tstat",
        &nu,
        crate::call::FunctionArgumentView::from_slice(&[]),
    )?;
    let variance_plan = NormalOutputPlan::inspect(
        "tstat",
        &nu,
        crate::call::FunctionArgumentView::from_slice(&[]),
    )?;
    let nu = normal_value_to_tensor("tstat", "nu", nu).await?;
    admit_workspace(runtime)?;
    let shape = nu.shape.clone();
    let mut means = Vec::with_capacity(nu.len());
    let mut variances = Vec::with_capacity(if count == 2 { nu.len() } else { 0 });
    for start in (0..nu.len()).step_by(1024) {
        let end = (start + 1024).min(nu.len());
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
        admit_workspace(runtime)?;
    }
    cooperation.completed(0).await?;
    admit_workspace(runtime)?;
    let mean = mean_plan.finish("tstat", shape.clone(), means)?;
    if count == 2 {
        let variance = variance_plan.finish("tstat", shape, variances)?;
        Ok(Value::output_list(vec![mean, variance]))
    } else {
        Ok(mean)
    }
}

#[cfg(test)]
async fn tstat_builtin(nu: Value) -> BuiltinResult<Value> {
    evaluate(None, nu).await
}

fn moments(nu: f64) -> (f64, f64) {
    let mean = if nu > 1.0 { 0.0 } else { f64::NAN };
    // MATLAB reports undefined variance as NaN, including 1 < nu <= 2.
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
    fn finite_invocations_refuse_before_workspace_and_preserve_typed_cancellation() {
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
        let error = block_on(evaluate(Some(&runtime), Value::Num(3.0))).unwrap_err();
        assert_eq!(
            error.identifier(),
            Some("RunMat:Placement:InsufficientResourceEvidence")
        );
        assert_eq!(error.gpu_gather_retry, crate::GpuGatherRetry::Never);
        assert_eq!(ledger.snapshot().peak_reserved_bytes, 0);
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
            assert_eq!(output.shape, shape);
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
    }

    #[test]
    fn resident_single_moments_return_through_the_input_owner() {
        use crate::builtins::common::test_support;
        test_support::with_test_provider(|provider| {
            let input = Tensor::from_f32(vec![3.0, 4.0], vec![1, 2]).unwrap();
            let source = gpu_helpers::upload_tensor(provider, &input).unwrap();
            let _count = crate::output_count::push_output_count(Some(2)).unwrap();
            let Value::OutputList(values) =
                block_on(tstat_builtin(Value::GpuTensor(source.clone()))).unwrap()
            else {
                panic!("two outputs")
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
        });
    }
}
