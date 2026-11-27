use runmat_value::{IntegerStorage, StringArray, Tensor, Value};

use crate::builtins::common::binary::BinaryInputPlan;

mod ownership;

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
                if name != super::super::TABLE_VARIABLES_PROPERTY {
                    assert_eq!(object.property(name), Some(value));
                }
            }
            let source_columns = super::super::table_variables(source).unwrap();
            let columns = super::super::table_variables(object).unwrap();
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
    let input = super::super::table_from_columns(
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
    let columns = super::super::table_variables(object).unwrap();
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
    let columns = super::super::table_variables(&object).unwrap();
    let Value::Tensor(a) = &columns.fields["A"] else {
        panic!("source A")
    };
    assert_eq!(a.materialize_f64(), vec![1.0, -2.0]);
    drop(columns);
    drop(object);
    assert_eq!(ledger.snapshot().free_bytes(), before);
}

fn table(names: &[&str], columns: &[&[f64]]) -> Value {
    super::super::table_from_columns(
        names.iter().map(|name| (*name).to_string()).collect(),
        columns
            .iter()
            .map(|values| {
                Value::Tensor(Tensor::new(values.to_vec(), vec![values.len(), 1]).unwrap())
            })
            .collect(),
    )
    .unwrap()
}

fn set_row_names(value: &mut Value, names: &[&str]) {
    let Value::Object(object) = value else {
        panic!("expected table")
    };
    let mut properties = super::super::table_public_properties(object).unwrap();
    crate::builtins::common::test_support::replace_struct_field_unbounded(
        &mut properties,
        super::super::ROW_NAMES,
        Value::StringArray(
            StringArray::new(
                names.iter().map(|name| (*name).to_string()).collect(),
                vec![names.len(), 1],
            )
            .unwrap(),
        ),
    );
    super::super::sync_table_properties(None, object, properties).unwrap();
}

fn timetable(values: &[f64], row_times: Vec<u64>) -> Value {
    let mut value = table(&["A"], &[values]);
    let Value::Object(object) = &mut value else {
        panic!("expected table")
    };
    *object = crate::builtins::common::test_support::reclassify_object_unbounded(
        object,
        super::super::TIMETABLE_CLASS.display_name(),
    );
    let times = Value::Tensor(
        Tensor::new_integer(IntegerStorage::U64(row_times), vec![values.len(), 1]).unwrap(),
    );
    super::super::set_timetable_row_times(None, object, Some(times), None).unwrap();
    value
}

#[test]
fn aligns_variable_and_named_row_order_to_the_left_operand() {
    let mut left = table(&["A", "B"], &[&[1.0, 2.0], &[3.0, 4.0]]);
    let mut right = table(&["B", "A"], &[&[40.0, 30.0], &[20.0, 10.0]]);
    set_row_names(&mut left, &["first", "second"]);
    set_row_names(&mut right, &["second", "first"]);

    let BinaryInputPlan::Structured(plan) = super::plan_binary(left, right).unwrap() else {
        panic!("expected tabular plan")
    };
    assert_eq!(plan.variables[0].0, "A");
    assert_eq!(plan.variables[1].0, "B");
    let Value::Tensor(right_a) = &plan.right_values.values()[0] else {
        panic!("expected numeric A")
    };
    let Value::Tensor(right_b) = &plan.right_values.values()[1] else {
        panic!("expected numeric B")
    };
    assert_eq!(right_a.materialize_f64(), vec![10.0, 20.0]);
    assert_eq!(right_b.materialize_f64(), vec![30.0, 40.0]);
}

#[test]
fn rejects_mismatched_variable_and_row_identities() {
    let error = match super::plan_binary(table(&["A"], &[&[1.0]]), table(&["B"], &[&[1.0]])) {
        Err(error) => error,
        Ok(_) => panic!("mismatched variables must reject"),
    };
    assert!(error.contains("same variable names"));

    let mut left = table(&["A"], &[&[1.0, 2.0]]);
    let mut right = table(&["A"], &[&[3.0, 4.0]]);
    set_row_names(&mut left, &["first", "second"]);
    set_row_names(&mut right, &["first", "other"]);
    let error = match super::plan_binary(left, right) {
        Err(error) => error,
        Ok(_) => panic!("mismatched rows must reject"),
    };
    assert!(error.contains("same row names"));
}

#[test]
fn aligns_timetable_rows_without_rounding_wide_integer_times() {
    let first = (1_u64 << 53) + 1;
    let second = u64::MAX;
    let left = timetable(&[1.0, 2.0], vec![first, second]);
    let right = timetable(&[20.0, 10.0], vec![second, first]);

    let BinaryInputPlan::Structured(plan) = super::plan_binary(left, right).unwrap() else {
        panic!("expected timetable plan")
    };
    let Value::Tensor(right_a) = &plan.right_values.values()[0] else {
        panic!("expected numeric A")
    };
    assert_eq!(right_a.materialize_f64(), vec![10.0, 20.0]);
}
