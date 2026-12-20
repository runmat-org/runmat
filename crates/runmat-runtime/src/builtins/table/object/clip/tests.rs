use super::super::selectors::vartype_matches;
use super::*;
use futures::executor::block_on;
use runmat_value::IntValue;

async fn clip_tabular(
    runtime: Option<&RuntimeContext>,
    x: &Value,
    lower: &Value,
    upper: &Value,
    options: &[Value],
) -> BuiltinResult<RootedValue> {
    super::clip_tabular(
        runtime,
        x,
        lower,
        upper,
        crate::call::FunctionArgumentView::from_slice(options),
    )
    .await
}

fn column(values: &[f64]) -> Value {
    Value::Tensor(Tensor::new(values.to_vec(), vec![values.len(), 1]).unwrap())
}
fn table(names: &[&str], values: Vec<Value>) -> Value {
    table_from_columns(names.iter().map(|name| name.to_string()).collect(), values).unwrap()
}
fn numeric_variable(output: &Value, name: &str) -> Vec<f64> {
    let Value::Object(object) = output else {
        panic!("table")
    };
    let vars = table_variables_ref(object).unwrap().unwrap();
    let Value::Tensor(data) = vars.fields.get(name).unwrap() else {
        panic!("column")
    };
    data.materialize_f64()
}

#[test]
fn clipping_mixed_table_bound_subset_preserves_unselected_data_and_metadata() {
    let date = |data: &[f64]| {
        crate::builtins::datetime::datetime_object_from_serial_tensor(
            None,
            Tensor::new(data.to_vec(), vec![data.len(), 1]).unwrap(),
            "yyyy-MM-dd",
        )
        .unwrap()
    };
    let x = table(
        &["Number", "Date", "Untouched"],
        vec![
            column(&[-1.0, 3.0, 9.0]),
            date(&[1.0, 3.0, 9.0]),
            column(&[11.0, 12.0, 13.0]),
        ],
    );
    // Bound variable order need not match input order.
    let lo = table(&["Date", "Number"], vec![date(&[2.0]), Value::Num(0.0)]);
    let hi = table(&["Number", "Date"], vec![Value::Num(5.0), date(&[6.0])]);
    let output = block_on(clip_tabular(None, &x, &lo, &hi, &[])).unwrap();
    assert_eq!(numeric_variable(output.value(), "Number"), [0.0, 3.0, 5.0]);
    assert_eq!(
        numeric_variable(output.value(), "Untouched"),
        [11.0, 12.0, 13.0]
    );
    let Value::Object(source) = &x else {
        unreachable!()
    };
    let Value::Object(result) = output.value() else {
        unreachable!()
    };
    assert_eq!(result.property("Properties"), source.property("Properties"));
    let vars = table_variables_ref(result).unwrap().unwrap();
    let Value::Object(date) = vars.fields.get("Date").unwrap() else {
        panic!("datetime")
    };
    let Value::Tensor(serial) = date
        .property(runmat_builtins::DATETIME_SERIAL_PROPERTY)
        .unwrap()
    else {
        panic!("serial")
    };
    assert_eq!(serial.materialize_f64(), [2.0, 3.0, 6.0]);
}

#[test]
fn clipping_append_retains_timetable_row_times_and_resolves_name_collisions() {
    let times = crate::builtins::duration::duration_object_from_days_tensor(
        None,
        Tensor::new(vec![0.0, 1.0], vec![2, 1]).unwrap(),
        "hh:mm:ss",
    )
    .unwrap();
    let input = block_on(crate::builtins::table::builtins::timetable_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            times.clone(),
            column(&[-1.0, 9.0]),
            column(&[10.0, 20.0]),
            Value::from("VariableNames"),
            Value::StringArray(
                StringArray::new(vec!["Count".into(), "Count_clipped".into()], vec![1, 2]).unwrap(),
            ),
        ]),
    ))
    .unwrap();
    let options = [
        Value::from("DataVariables"),
        Value::from("Count"),
        Value::from("ReplaceValues"),
        Value::Bool(false),
    ];
    let output = block_on(clip_tabular(
        None,
        &input,
        &Value::Num(0.0),
        &Value::Num(5.0),
        &options,
    ))
    .unwrap();
    let Value::Object(object) = output.value() else {
        panic!("timetable")
    };
    assert!(object.is_class(TIMETABLE_CLASS));
    assert_eq!(
        table_variable_names_from_object(object).unwrap(),
        ["Count", "Count_clipped", "Count_clipped_2"]
    );
    assert_eq!(numeric_variable(output.value(), "Count"), [-1.0, 9.0]);
    assert_eq!(
        numeric_variable(output.value(), "Count_clipped_2"),
        [0.0, 5.0]
    );
    assert_eq!(timetable_row_times(object).unwrap(), Some(times));
}

#[test]
fn data_variable_selectors_cover_patterns_predicates_types_and_short_logicals() {
    let x = table(
        &["Number", "Count", "Label"],
        vec![
            column(&[1.0]),
            Value::Int(IntValue::U64(u64::MAX)),
            Value::from("untouched"),
        ],
    );
    let Value::Object(object) = &x else {
        unreachable!()
    };
    let names = table_variable_names_from_object(object).unwrap();
    let pattern =
        crate::builtins::strings::core::compat::pattern_object_in_context(None, "N.*").unwrap();
    assert_eq!(
        block_on(parse_data_variable_selector(None, &pattern, object, &names)).unwrap(),
        ["Number"]
    );
    let literal = block_on(crate::builtins::strings::core::pattern::pattern_builtin(
        None,
        Value::from("N.*"),
    ))
    .unwrap();
    assert!(
        block_on(parse_data_variable_selector(None, &literal, object, &names))
            .unwrap()
            .is_empty()
    );
    let short = Value::LogicalArray(LogicalArray::new(vec![0, 1], vec![1, 2]).unwrap());
    assert_eq!(
        block_on(parse_data_variable_selector(None, &short, object, &names)).unwrap(),
        ["Count"]
    );
    let selected = block_on(parse_data_variable_selector(
        None,
        &Value::function_handle("isnumeric".into()),
        object,
        &names,
    ))
    .unwrap();
    assert_eq!(selected, ["Number", "Count"]);
    assert!(vartype_matches(
        &Value::Int(IntValue::U64(u64::MAX)),
        "numeric"
    ));
    assert!(vartype_matches(
        &Value::Int(IntValue::U64(u64::MAX)),
        "uint64"
    ));
    assert!(!vartype_matches(
        &Value::Int(IntValue::U64(u64::MAX)),
        "float"
    ));
    assert!(block_on(parse_data_variable_selector(
        None,
        &Value::function_handle("numel".into()),
        object,
        &names
    ))
    .is_err());
    // Integer columns retain native payloads through the selected operation.
    let options = [Value::from("DataVariables"), short];
    let output = block_on(clip_tabular(
        None,
        &x,
        &Value::Int(IntValue::U64(2)),
        &Value::Int(IntValue::U64(u64::MAX - 1)),
        &options,
    ))
    .unwrap();
    let Value::Object(object) = output.value() else {
        unreachable!()
    };
    let vars = table_variables_ref(object).unwrap().unwrap();
    assert_eq!(
        vars.fields.get("Count"),
        Some(&Value::Int(IntValue::U64(u64::MAX - 1)))
    );
    assert_eq!(vars.fields.get("Label"), Some(&Value::from("untouched")));
}

#[test]
fn clipping_does_not_publish_after_replacing_an_unbounded_invocation() {
    use crate::context::RuntimeServiceFuture;
    use crate::execution::{CpuCooperationPolicy, ExecutionServiceError, RuntimeExecutionService};
    use runmat_execution::cancellation::CancellationSource;
    use std::{
        future::Future,
        num::NonZeroU64,
        rc::Rc,
        task::{Context, Poll},
    };

    fn later_turn() -> RuntimeServiceFuture<Result<(), ExecutionServiceError>> {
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

    let input = table(
        &["A", "B"],
        vec![column(&[-1.0, 9.0]), column(&[-2.0, 8.0])],
    );
    let bound = table(&["A", "B"], vec![Value::Num(0.0), Value::Num(0.0)]);
    let upper = Value::Num(5.0);
    let pattern =
        crate::builtins::strings::core::compat::pattern_object_in_context(None, "[AB]").unwrap();
    let options = [
        Value::from("DataVariables"),
        pattern,
        Value::from("ReplaceValues"),
        Value::Bool(false),
    ];
    // Suspend in bound validation on the default path and in regex
    // selection on the explicit-options path. Neither policy is changed.
    for (lower, options) in [(&bound, &[][..]), (&Value::Num(0.0), &options[..])] {
        let original = CancellationSource::new();
        let execution = RuntimeExecutionService::new().with_cpu_task_turn(
            CpuCooperationPolicy::WorkQuantum(NonZeroU64::new(1).unwrap()),
            later_turn,
        );
        let runtime = RuntimeContext::with_cancellation(Rc::new(execution), original.token());
        let mut call = std::pin::pin!(clip_tabular(Some(&runtime), &input, lower, &upper, options));
        let waker = futures::task::noop_waker();
        let mut cx = Context::from_waker(&waker);
        assert!(call.as_mut().poll(&mut cx).is_pending());
        let replacement = CancellationSource::new();
        runtime.replace_cancellation_token(replacement.token());
        let Poll::Ready(Err(error)) = call.as_mut().poll(&mut cx) else {
            panic!("the original call cannot continue under a replacement invocation");
        };
        assert!(!original.token().is_cancelled());
        assert_eq!(
            error.identifier(),
            Some("RunMat:parallel:InfrastructureFailure")
        );
        assert_eq!(error.gpu_gather_retry, crate::GpuGatherRetry::Never);
    }
}

#[test]
fn clipping_rejects_nonbaseline_table_bound_shapes_and_invalid_options() {
    let input = table(&["A"], vec![column(&[1.0, 3.0])]);
    let bound = table(&["A"], vec![column(&[0.0, 1.0])]);
    assert!(block_on(clip_tabular(None, &input, &bound, &Value::Num(5.0), &[])).is_err());
    assert!(block_on(clip_tabular(
        None,
        &input,
        &Value::Num(0.0),
        &Value::Num(5.0),
        &[Value::from("ReplaceValues"), Value::Num(2.0)]
    ))
    .is_err());
}
