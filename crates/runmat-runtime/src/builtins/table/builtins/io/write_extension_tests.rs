use super::*;

#[test]
fn writetable_gates_integer_logical_option_before_file_access() {
    let strict = crate::compatibility::push_runmat_extensions_enabled(false);
    let error = futures::executor::block_on(writetable_builtin(
        None,
        Value::Num(1.0),
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::from("definitely/missing/out.csv"),
            Value::from("WriteVariableNames"),
            Value::Int(runmat_value::IntValue::U8(1)),
        ]),
    ))
    .expect_err("strict mode rejects typed integer logical aliases");
    assert_eq!(
        error.identifier(),
        WRITETABLE_INTEGER_LOGICAL_EXTENSION.error_identifier
    );
    drop(strict);
}

#[test]
fn table_writers_gate_bytes_outputs_before_file_access() {
    let strict = crate::compatibility::push_runmat_extensions_enabled(false);
    let outputs = crate::output_count::push_output_count(Some(1)).expect("output-count scope");
    let table_error = futures::executor::block_on(writetable_builtin(
        None,
        Value::Num(1.0),
        crate::builtins::common::test_support::builtin_arguments(vec![Value::from(
            "definitely/missing/table.csv",
        )]),
    ))
    .expect_err("strict mode rejects writetable bytes output");
    assert_eq!(
        table_error.identifier(),
        WRITETABLE_BYTES_OUTPUT_EXTENSION.error_identifier
    );
    let timetable_error = futures::executor::block_on(writetimetable_builtin(
        None,
        Value::Num(1.0),
        crate::builtins::common::test_support::builtin_arguments(vec![Value::from(
            "definitely/missing/timetable.csv",
        )]),
    ))
    .expect_err("strict mode rejects writetimetable bytes output");
    assert_eq!(
        timetable_error.identifier(),
        WRITETIMETABLE_BYTES_OUTPUT_EXTENSION.error_identifier
    );
    drop(outputs);
    drop(strict);
}
