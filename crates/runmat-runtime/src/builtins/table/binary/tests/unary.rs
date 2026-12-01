use super::*;

#[test]
fn unary_tabular_operations_preserve_all_metadata_and_variable_order() {
    use crate::unary_arithmetic::{evaluate, UnaryArithmeticOperation};
    use futures::executor::block_on;
    let mut named = table(&["B", "A"], &[&[1.0, -2.0], &[3.0, -4.0]]);
    set_row_names(&mut named, &["first", "second"]);
    let timed = timetable(&[1.0, -2.0], vec![(1_u64 << 53) + 1, u64::MAX]);
    for input in [named, timed] {
        let Value::Object(source) = &input else {
            panic!("source table")
        };
        for (operation, sign) in [
            (UnaryArithmeticOperation::Plus, 1.0),
            (UnaryArithmeticOperation::Minus, -1.0),
        ] {
            let output = block_on(evaluate(operation, input.clone())).unwrap();
            let Value::Object(object) = output.value() else {
                panic!("tabular output")
            };
            assert_eq!(object.class_name(), source.class_name());
            for (name, value) in source.properties().iter() {
                if name != super::super::super::TABLE_VARIABLES_PROPERTY {
                    assert_eq!(object.property(name), Some(value));
                }
            }
            let source_columns = super::super::super::table_variables(source).unwrap();
            let columns = super::super::super::table_variables(object).unwrap();
            for (name, column) in source_columns.fields.iter() {
                let Value::Tensor(before) = column else {
                    panic!("numeric input")
                };
                let Value::Tensor(after) = &columns.fields[name] else {
                    panic!("numeric output")
                };
                assert_eq!(after.shape(), before.shape());
                assert_eq!(
                    after.materialize_f64(),
                    before
                        .materialize_f64()
                        .iter()
                        .map(|value| sign * value)
                        .collect::<Vec<_>>()
                );
            }
        }
    }
}

#[test]
fn unary_tabular_rejects_unsupported_variables_without_changing_source() {
    use futures::executor::block_on;
    let input = super::super::super::table_from_columns(
        vec!["Text".into()],
        vec![Value::StringArray(
            StringArray::new(vec!["one".into(), "two".into()], vec![2, 1]).unwrap(),
        )],
    )
    .unwrap();
    let original = input.clone();
    for operation in [
        crate::unary_arithmetic::UnaryArithmeticOperation::Plus,
        crate::unary_arithmetic::UnaryArithmeticOperation::Minus,
    ] {
        assert!(block_on(crate::unary_arithmetic::evaluate(operation, input.clone())).is_err());
        assert_eq!(input, original);
    }
}

#[test]
fn unary_tabular_finite_execution_retains_exact_replacement_and_releases_it() {
    use crate::context::{
        host_effect::ManagedHostEffectLedger, ParallelCapability, RuntimeContext,
        RuntimeParallelResources, RuntimeParallelService, RuntimeServicePorts,
    };
    use crate::unary_arithmetic::{evaluate_in_context, UnaryArithmeticOperation};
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
    let ledger = ManagedHostEffectLedger::new(1024 * 1024);
    let runtime = RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
        .with_service_ports(
            RuntimeServicePorts::default().with_parallel(Rc::new(Finite(ledger.clone()))),
        );
    let input = table(&["A", "B"], &[&[1.0, -2.0], &[3.0, -4.0]]);
    let source = input.clone();
    let before = ledger.snapshot().free_bytes();
    let Value::Object(source_object) = &source else {
        panic!("source table")
    };
    let quote = source_object.unclaimed_metadata_quote().unwrap();
    let source_metadata =
        crate::context::host_allocation::HostAllocationPlan::retained_exact_output_bytes(
            u64::try_from(quote.requested_bytes).unwrap(),
            quote.retained_claims,
        )
        .unwrap();
    assert!(source_metadata > 0);
    let result = block_on(evaluate_in_context(
        Some(&runtime),
        UnaryArithmeticOperation::Minus,
        input,
    ))
    .unwrap();
    let Value::Object(object) = result.value() else {
        panic!("table result")
    };
    let columns = super::super::super::table_variables(object).unwrap();
    let Value::Tensor(a) = &columns.fields["A"] else {
        panic!("A")
    };
    assert_eq!(a.materialize_f64(), vec![-1.0, 2.0]);
    drop(columns);
    assert!(ledger.snapshot().free_bytes() < before - source_metadata);
    drop(result);
    // The retained source still owns class/property-name backing promoted by
    // the replacement; only the new numerical/record output has retired.
    assert_eq!(ledger.snapshot().free_bytes(), before - source_metadata);
    let Value::Object(object) = source else {
        panic!("source")
    };
    let columns = super::super::super::table_variables(&object).unwrap();
    let Value::Tensor(a) = &columns.fields["A"] else {
        panic!("source A")
    };
    assert_eq!(a.materialize_f64(), vec![1.0, -2.0]);
    drop(columns);
    drop(object);
    assert_eq!(ledger.snapshot().free_bytes(), before);
}
