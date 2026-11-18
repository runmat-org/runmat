use super::*;
use futures::executor::block_on;
use runmat_value::{IntValue, IntegerStorage, NumericDType, StringArray, StructValue};

fn array(data: &[f64], shape: &[usize]) -> Value {
    Value::Tensor(Tensor::new(data.to_vec(), shape.to_vec()).unwrap())
}
fn input() -> Value {
    array(&[1.0, 3.0, f64::NAN, 2.0, 4.0, 6.0], &[3, 2])
}
fn run(args: Vec<Value>) -> BuiltinResult<RootedValue> {
    block_on(evaluate(
        None,
        crate::builtins::common::test_support::builtin_arguments(args),
    ))
}
fn structure(value: &RootedValue) -> &StructValue {
    let Value::Struct(value) = value.value() else {
        panic!("scalar summary structure")
    };
    value
}
fn numbers(value: &Value) -> Vec<f64> {
    match value {
        Value::Num(value) => vec![*value],
        Value::Int(value) => vec![value.to_f64()],
        Value::Tensor(value) => value.materialize_f64(),
        other => panic!("numeric summary field: {other:?}"),
    }
}
fn list(values: &[&str]) -> Value {
    Value::StringArray(
        StringArray::new(
            values.iter().map(|value| (*value).into()).collect(),
            vec![1, values.len()],
        )
        .unwrap(),
    )
}

#[test]
fn defaults_compose_missing_aware_column_reductions_and_type_metadata() {
    crate::console::reset_thread_buffer();
    let result = run(vec![input()]).unwrap();
    let result = structure(&result);
    assert_eq!(
        result.field_names().collect::<Vec<_>>(),
        [
            "Size",
            "Type",
            "NumMissing",
            "Min",
            "Median",
            "Max",
            "Mean",
            "Std"
        ]
    );
    for (name, expected) in [
        ("Size", vec![3.0, 2.0]),
        ("NumMissing", vec![1.0, 0.0]),
        ("Min", vec![1.0, 2.0]),
        ("Median", vec![2.0, 4.0]),
        ("Max", vec![3.0, 6.0]),
        ("Mean", vec![2.0, 4.0]),
    ] {
        assert_eq!(numbers(&result.fields[name]), expected, "{name}");
    }
    assert_eq!(
        result.fields["Type"],
        Value::CharArray(CharArray::new_row("double"))
    );
    let std = numbers(&result.fields["Std"]);
    assert!((std[0] - 2f64.sqrt()).abs() < 1e-12);
    assert_eq!(std[1], 2.0);
    assert_eq!(crate::console::take_thread_buffer().into_iter().count(), 0);
    let missing = run(vec![array(&[f64::NAN; 3], &[3, 1])]).unwrap();
    assert_eq!(numbers(&structure(&missing).fields["NumMissing"]), [3.0]);
    for name in ["Min", "Median", "Max", "Mean", "Std"] {
        assert!(
            numbers(&structure(&missing).fields[name])[0].is_nan(),
            "{name}"
        );
    }
    let empty = run(vec![
        array(&[], &[0, 3]),
        Value::from("Statistics"),
        Value::from("none"),
    ])
    .unwrap();
    assert_eq!(numbers(&structure(&empty).fields["Size"]), [0.0, 3.0]);
}

#[test]
fn explicit_statistics_preserve_order_and_owning_scalar_vector_and_all_axes() {
    let result = run(vec![
        input(),
        Value::from("Statistics"),
        list(&["default", "var", "sum", "mean"]),
    ])
    .unwrap();
    assert_eq!(
        structure(&result).field_names().collect::<Vec<_>>(),
        [
            "Size",
            "Type",
            "NumMissing",
            "Min",
            "Median",
            "Max",
            "Mean",
            "Std",
            "Var",
            "Sum"
        ]
    );
    assert_eq!(numbers(&structure(&result).fields["Var"]), [2.0, 4.0]);
    assert_eq!(numbers(&structure(&result).fields["Sum"]), [4.0, 12.0]);
    let rows = run(vec![
        input(),
        Value::Num(2.0),
        Value::from("Statistics"),
        list(&["mean", "nummissing"]),
    ])
    .unwrap();
    assert_eq!(numbers(&structure(&rows).fields["Mean"]), [1.5, 3.5, 6.0]);
    assert_eq!(
        numbers(&structure(&rows).fields["NumMissing"]),
        [0.0, 0.0, 1.0]
    );
    let all = run(vec![
        input(),
        Value::from("all"),
        Value::from("Statistics"),
        Value::from("sum"),
    ])
    .unwrap();
    assert_eq!(numbers(&structure(&all).fields["Sum"]), [16.0]);
    let vector = run(vec![
        array(&[1., 2., 3., 4., 5., 6., 7., 8.], &[2, 2, 2]),
        array(&[1., 2., 3.], &[1, 3]),
        Value::from("Statistics"),
        Value::from("mean"),
    ])
    .unwrap();
    assert_eq!(numbers(&structure(&vector).fields["Mean"]), [4.5]);
    let metadata = run(vec![
        input(),
        Value::from("Statistics"),
        Value::from("none"),
    ])
    .unwrap();
    assert_eq!(
        structure(&metadata).field_names().collect::<Vec<_>>(),
        ["Size", "Type"]
    );
}

#[test]
fn optional_quantile_range_and_mode_use_their_existing_reducers() {
    let result = run(vec![
        array(&[1., 2., 2., 4., f64::NAN], &[5, 1]),
        Value::from("Statistics"),
        list(&["q1", "q3", "range", "mode"]),
    ])
    .unwrap();
    let fields = structure(&result);
    assert_eq!(numbers(&fields.fields["Q1"]), [1.5]);
    assert_eq!(numbers(&fields.fields["Q3"]), [3.0]);
    assert_eq!(numbers(&fields.fields["Range"]), [3.0]);
    assert_eq!(numbers(&fields.fields["Mode"]), [2.0]);
}

#[test]
fn integer_defaults_preserve_exact_extrema_without_importing_r2026b_std() {
    let input = Value::Tensor(
        Tensor::new_integer(
            IntegerStorage::U64(vec![9_007_199_254_740_993, 9_007_199_254_740_995]),
            vec![2, 1],
        )
        .unwrap(),
    );
    let result = run(vec![input]).unwrap();
    let fields = structure(&result);
    assert!(!fields.fields.contains_key("Std"));
    assert_eq!(
        fields.fields["Type"],
        Value::CharArray(CharArray::new_row("uint64"))
    );
    assert!(
        matches!(
            fields.fields["Min"],
            Value::Int(IntValue::U64(9_007_199_254_740_993))
        ) || matches!(&fields.fields["Min"], Value::Tensor(tensor) if tensor.numeric_value_at(0).unwrap().into_int_value() == Some(IntValue::U64(9_007_199_254_740_993)))
    );
    let single = Value::Tensor(Tensor::from_f32(vec![1., 3.], vec![2, 1]).unwrap());
    let result = run(vec![single]).unwrap();
    for name in ["Min", "Median", "Max", "Mean", "Std"] {
        let Value::Tensor(value) = &structure(&result).fields[name] else {
            panic!("single field {name} must retain native single storage")
        };
        assert_eq!(value.numeric_dtype(), NumericDType::F32);
    }
}

#[test]
fn no_output_records_summary_through_the_console_and_returns_no_values() {
    crate::console::reset_thread_buffer();
    let _outputs = crate::output_count::push_output_count(Some(0)).unwrap();
    let result = run(vec![input()]).unwrap();
    assert!(matches!(result.value(), Value::OutputList(values) if values.is_empty()));
    let text = crate::console::take_thread_buffer()
        .into_iter()
        .map(|entry| entry.text.to_string())
        .collect::<String>();
    assert!(text.contains("3x2 double"));
    for field in ["NumMissing", "Min", "Median", "Max", "Mean", "Std"] {
        assert!(text.contains(field));
    }
}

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
fn invalid_forms_and_unbounded_workspace_frontier_fail_without_partial_results() {
    for args in [
        vec![],
        vec![input(), Value::Num(0.)],
        vec![input(), array(&[1., 1.], &[1, 2])],
        vec![input(), Value::from("Statistics"), Value::from("nonsense")],
    ] {
        assert_eq!(
            run(args).unwrap_err().identifier(),
            Some("RunMat:summary:InvalidArgument")
        );
    }
    for args in [
        vec![Value::Bool(true)],
        vec![input(), Value::from("Statistics"), Value::from("allstats")],
        vec![
            input(),
            Value::from("Statistics"),
            Value::FunctionHandle("sum".into()),
        ],
    ] {
        assert_eq!(
            run(args).unwrap_err().identifier(),
            Some("RunMat:summary:UnsupportedForm")
        );
    }
    {
        let _outputs = crate::output_count::push_output_count(Some(2)).unwrap();
        assert_eq!(
            run(vec![input()]).unwrap_err().identifier(),
            Some("RunMat:summary:InvalidArgument")
        );
    }
    let ledger = crate::context::host_effect::ManagedHostEffectLedger::new(1024 * 1024);
    let runtime = RuntimeContext::new(std::rc::Rc::new(
        crate::execution::RuntimeExecutionService::new(),
    ))
    .with_service_ports(
        crate::context::RuntimeServicePorts::default()
            .with_parallel(std::rc::Rc::new(Finite(ledger.clone()))),
    );
    let args = crate::builtins::common::test_support::builtin_arguments(vec![input()]);
    assert!(block_on(evaluate(Some(&runtime), args)).is_err());
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
}
