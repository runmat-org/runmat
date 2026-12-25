use super::*;
use crate::context::{
    host_effect::ManagedHostEffectLedger, ParallelCapability, RuntimeParallelResources,
    RuntimeParallelService, RuntimeServicePorts,
};
use futures::executor::block_on;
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
        let days = Tensor::from_f32(vec![1.0, -2.0], vec![2]).unwrap();
        let input = if calendar {
            crate::builtins::datetime::calendar_duration_object_from_tensors(
                None,
                Tensor::new(vec![3.0, -4.0], vec![2]).unwrap(),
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
                    RuntimeServicePorts::default().with_parallel(Rc::new(Finite(ledger.clone()))),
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
        let result = block_on(crate::call_builtin_async_in_context(
            &runtime,
            "uminus",
            &[input],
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
        assert_eq!(days.shape(), &[2]);
        assert_eq!(days.as_f32_slice(), Some(&[-1.0_f32, 2.0][..]));
        assert_eq!(days.materialize_f64(), vec![-1.0, 2.0]);
        if calendar {
            let Some(Value::Tensor(months)) =
                object.property(runmat_builtins::CALENDAR_MONTHS_PROPERTY)
            else {
                panic!("calendar month tensor")
            };
            assert_eq!(months.shape(), &[2]);
            assert_eq!(months.as_f64_slice(), Some(&[-3.0, 4.0][..]));
        }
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

    let datetime = block_on(crate::call_builtin_async(
        "datetime",
        &[Value::Num(2024.0), Value::Num(6.0), Value::Num(12.0)],
    ))
    .unwrap();
    for (name, operation, identifier) in [
        (
            "uplus",
            UnaryArithmeticOperation::Plus,
            "RunMat:uplus:UnsupportedInput",
        ),
        (
            "uminus",
            UnaryArithmeticOperation::Minus,
            "RunMat:uminus:UnsupportedInput",
        ),
    ] {
        let input = datetime.value();
        let operator = block_on(super::super::evaluate(operation, input.clone())).unwrap_err();
        assert_eq!(operator.identifier(), Some(identifier));
        let callable =
            block_on(crate::call_builtin_async(name, std::slice::from_ref(input))).unwrap_err();
        assert_eq!(callable.identifier(), Some(identifier));
    }
}
