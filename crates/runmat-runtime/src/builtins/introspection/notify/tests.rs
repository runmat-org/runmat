use super::*;
use futures::executor::block_on;

async fn notify_builtin(
    target: Value,
    event_name: runmat_value::Utf8Text,
    arguments: Vec<Value>,
) -> crate::BuiltinResult<Value> {
    super::notify_builtin(
        None,
        target,
        event_name,
        crate::execution::RootedValues::new(arguments)
            .map_err(|error| error.into_runtime_error())?
            .into(),
    )
    .await
}

#[test]
fn notify_is_integer_inapplicable() {
    assert_eq!(
        runmat_builtins::NOTIFY_INTEGER_AUDIT.kind,
        runmat_builtins::BuiltinIntegerAuditKind::NotApplicable
    );
}

#[test]
fn strict_profile_rejects_status_and_multiple_callback_arguments_before_dispatch() {
    let _strict = crate::compatibility::push_runmat_extensions_enabled(false);
    {
        let _outputs = crate::output_count::push_output_count(Some(1)).expect("output-count scope");
        let error = block_on(notify_builtin(
            Value::Num(1.0),
            "Changed".into(),
            Vec::new(),
        ))
        .unwrap_err();
        assert_eq!(
            error.identifier(),
            runmat_builtins::NOTIFY_STATUS_EXTENSION.error_identifier
        );
    }
    let error = block_on(notify_builtin(
        Value::Num(1.0),
        "Changed".into(),
        vec![Value::Num(1.0), Value::Num(2.0)],
    ))
    .unwrap_err();
    assert_eq!(
        error.identifier(),
        runmat_builtins::NOTIFY_EXTRA_ARGS_EXTENSION.error_identifier
    );
}
