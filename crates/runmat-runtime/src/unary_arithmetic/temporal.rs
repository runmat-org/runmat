//! Unary temporal operations preserve the existing object generation metadata.
use super::*;
use crate::context::host_allocation::{host_allocation_runtime_error, HostAllocationError};
use crate::context::RuntimeContext;
use runmat_types::standard;

pub(crate) async fn evaluate(
    runtime: Option<&RuntimeContext>,
    operation: UnaryArithmeticOperation,
    value: Value,
    calendar: bool,
) -> BuiltinResult<RootedValue> {
    let name = match (calendar, operation) {
        (false, UnaryArithmeticOperation::Plus) => "duration.uplus",
        (false, UnaryArithmeticOperation::Minus) => "duration.uminus",
        (true, UnaryArithmeticOperation::Plus) => "calendarDuration.uplus",
        (true, UnaryArithmeticOperation::Minus) => "calendarDuration.uminus",
    };
    let invalid = |message: &str| {
        crate::build_runtime_error(format!("{name}: {message}"))
            .with_builtin(name)
            .with_identifier("RunMat:UnaryTemporal:InvalidInput")
            .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
            .build()
    };
    if crate::output_count::current_output_count().is_some_and(|count| count > 1) {
        return Err(invalid("expected at most one output"));
    }
    let fields = if calendar {
        &[
            runmat_builtins::CALENDAR_MONTHS_PROPERTY,
            runmat_builtins::CALENDAR_DAYS_PROPERTY,
        ][..]
    } else {
        &[runmat_builtins::DURATION_DAYS_PROPERTY][..]
    };
    let Value::Object(object) = &value else {
        return Err(invalid("expected a temporal value object"));
    };
    let class = if calendar {
        standard::CALENDAR_DURATION
    } else {
        standard::DURATION
    };
    if !object.is_class(class) {
        return Err(invalid("incorrect temporal receiver class"));
    }
    let mut previous_shape: Option<&[usize]> = None;
    for field in fields {
        let shape = match object.property(field) {
            Some(Value::Num(_)) => &[1, 1][..],
            Some(Value::Tensor(tensor)) if tensor.integer_storage().is_none() => tensor.shape(),
            _ => {
                return Err(invalid(
                    "temporal components must use real floating host storage",
                ))
            }
        };
        if previous_shape.is_some_and(|previous| previous != shape) {
            return Err(invalid(
                "calendar duration components must have matching sizes",
            ));
        }
        previous_shape = Some(shape);
    }
    let source = RootedValue::in_optional_context(value, runtime)?;
    if matches!(operation, UnaryArithmeticOperation::Plus) {
        return Ok(source);
    }
    let Value::Object(object) = source.value() else {
        unreachable!("validated object")
    };
    let first = super::multiply_by_scalar(
        runtime,
        object
            .property(fields[0])
            .expect("validated first component")
            .clone(),
        -1.0,
    )
    .await?;
    let second = if calendar {
        Some(
            super::multiply_by_scalar(
                runtime,
                object
                    .property(fields[1])
                    .expect("validated second component")
                    .clone(),
                -1.0,
            )
            .await?,
        )
    } else {
        None
    };
    let mut destination = object.clone();
    let allocation = |message: &'static str, cause: HostAllocationError| {
        let mut error = host_allocation_runtime_error(
            runtime,
            "RunMat:UnaryTemporal:AllocationFailed",
            message,
            cause,
        );
        error.gpu_gather_retry = crate::GpuGatherRetry::Never;
        error
    };
    let second_value = second
        .as_ref()
        .map(RootedValue::value)
        .unwrap_or(first.value());
    let updates = [
        (fields[0], first.value()),
        (fields.get(1).copied().unwrap_or(fields[0]), second_value),
    ];
    crate::execution::object::replacement::replace_properties(
        runtime,
        &mut destination,
        updates[..fields.len()].iter().copied(),
        allocation,
        |message| invalid(&message),
    )?;
    RootedValue::in_optional_context(Value::Object(destination), runtime)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::{
        host_effect::ManagedHostEffectLedger, ParallelCapability, RuntimeParallelResources,
        RuntimeParallelService, RuntimeServicePorts,
    };
    use futures::executor::block_on;
    use runmat_value::Tensor;
    use std::rc::Rc;

    struct Finite(ManagedHostEffectLedger);
    impl RuntimeParallelService for Finite {
        fn supports(&self, _: ParallelCapability) -> bool {
            false
        }
        fn placement_resources(&self) -> RuntimeParallelResources {
            let snapshot = self.0.snapshot();
            RuntimeParallelResources {
                memory_available_bytes: Some(snapshot.free_bytes()),
                epoch: snapshot.epoch,
                ..Default::default()
            }
        }
        fn managed_host_effect_ledger(&self) -> Option<ManagedHostEffectLedger> {
            Some(self.0.clone())
        }
    }

    #[test]
    fn finite_temporal_negation_retains_owned_results_and_source_metadata() {
        for calendar in [false, true] {
            let days = Tensor::new(vec![1.0, -2.0], vec![2, 1]).unwrap();
            let input = if calendar {
                crate::builtins::datetime::calendar_duration_object_from_tensors(
                    None,
                    Tensor::new(vec![3.0, -4.0], vec![2, 1]).unwrap(),
                    days,
                )
                .unwrap()
            } else {
                crate::builtins::duration::duration_object_from_days_tensor(None, days, "hh:mm")
                    .unwrap()
            };
            let original = input.clone();
            let ledger = ManagedHostEffectLedger::new(1024 * 1024);
            let runtime =
                RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
                    .with_service_ports(
                        RuntimeServicePorts::default()
                            .with_parallel(Rc::new(Finite(ledger.clone()))),
                    );
            let before = ledger.snapshot().free_bytes();
            let Value::Object(source_object) = &original else {
                panic!("source temporal object")
            };
            let quote = source_object.unclaimed_metadata_quote().unwrap();
            let source_metadata =
                crate::context::host_allocation::HostAllocationPlan::retained_exact_output_bytes(
                    u64::try_from(quote.requested_bytes).unwrap(),
                    quote.retained_claims,
                )
                .unwrap();
            assert!(source_metadata > 0);
            let result = block_on(evaluate(
                Some(&runtime),
                UnaryArithmeticOperation::Minus,
                input,
                calendar,
            ))
            .unwrap();
            let Value::Object(object) = result.value() else {
                panic!("temporal object")
            };
            let field = if calendar {
                runmat_builtins::CALENDAR_DAYS_PROPERTY
            } else {
                runmat_builtins::DURATION_DAYS_PROPERTY
            };
            let Value::Tensor(days) = object.property(field).unwrap() else {
                panic!("day tensor")
            };
            assert_eq!(days.shape(), vec![2, 1]);
            assert_eq!(days.materialize_f64(), vec![-1.0, 2.0]);
            if !calendar {
                assert_eq!(object.property("Format"), Some(&Value::from("hh:mm")));
            }
            assert!(ledger.snapshot().free_bytes() < before - source_metadata);
            drop(result);
            // The source alias retains its admitted immutable class/key
            // backing until the original object itself is dropped.
            assert_eq!(ledger.snapshot().free_bytes(), before - source_metadata);
            let Value::Object(source) = original else {
                panic!("source")
            };
            let Value::Tensor(days) = source.property(field).unwrap() else {
                panic!("source days")
            };
            assert_eq!(days.materialize_f64(), vec![1.0, -2.0]);
            drop(source);
            assert_eq!(ledger.snapshot().free_bytes(), before);
        }
    }

    #[test]
    fn malformed_temporal_values_do_not_receive_identity_success() {
        let missing = Value::Object(runmat_value::ObjectInstance::new("duration"));
        assert!(block_on(evaluate(
            None,
            UnaryArithmeticOperation::Plus,
            missing,
            false
        ))
        .is_err());
        assert!(block_on(evaluate(
            None,
            UnaryArithmeticOperation::Minus,
            Value::Num(1.0),
            true
        ))
        .is_err());
    }
}
