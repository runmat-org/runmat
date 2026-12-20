use super::*;

#[test]
fn retained_ingress_preserves_exact_integer_text() {
    let values = [
        Value::Int(runmat_value::IntValue::U64(u64::MAX)),
        Value::Bool(true),
    ];
    let args = crate::call::BuiltinArguments::from_borrowed(&values, None).unwrap();
    let output = futures::executor::block_on(make_anon_builtin_registered(None, args)).unwrap();
    let Value::String(runmat_value::StringElement::Text(text)) = output else {
        panic!("textual representation")
    };
    assert_eq!(text.as_str(), "@anon(18446744073709551615) true");
}

#[test]
fn selected_cancellation_precedes_text_projection() {
    let cancellation = runmat_execution::cancellation::CancellationSource::new();
    let runtime = crate::context::RuntimeContext::with_cancellation(
        std::rc::Rc::new(crate::execution::RuntimeExecutionService::new()),
        cancellation.token(),
    );
    let values = [Value::Num(1.0), Value::Num(2.0)];
    let args = crate::call::BuiltinArguments::from_borrowed(&values, Some(&runtime)).unwrap();
    cancellation.cancel(runmat_execution::CancellationReason::User);
    let error =
        futures::executor::block_on(make_anon_builtin_registered(Some(runtime), args)).unwrap_err();
    assert_eq!(error.identifier(), Some("RunMat:Cancelled"));
}
