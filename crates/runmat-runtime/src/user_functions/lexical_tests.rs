use super::*;
use crate::call::lexical::{LexicalCall, LexicalCallResult, LexicalCapture};

#[test]
fn lexical_invoker_preserves_binding_identity_and_restores_scope() {
    assert!(current_lexical_function_invoker().is_none());
    let guard = install_lexical_function_invoker(Some(Arc::new(|mut call| {
        Box::pin(async move {
            assert_eq!(call.function, 7);
            assert_eq!(call.arguments, vec![Value::Num(2.0)]);
            call.captures[0].value = Value::Num(5.0);
            crate::call::lexical::RootedLexicalCallResult::new(LexicalCallResult {
                outputs: runmat_value::ValueSequence::single(Value::Num(7.0)).unwrap(),
                captures: call.captures,
            })
            .map_err(|error| error.into_runtime_error())
        })
    })));
    let result = futures::executor::block_on(try_call_lexical_function(LexicalCall {
        function: 7,
        captures: vec![LexicalCapture {
            binding: runmat_types::BindingId(3),
            value: Value::Num(1.0),
        }],
        environment: None,
        arguments: vec![Value::Num(2.0)],
        requested_outputs: 1,
    }))
    .expect("lexical invoker is installed")
    .expect("lexical call succeeds");
    assert_eq!(result.captures[0].value, Value::Num(5.0));
    result.with_owned(|result| {
        assert_eq!(result.outputs.as_slice(), &[Value::Num(7.0)]);
    });
    drop(guard);
    assert!(current_lexical_function_invoker().is_none());
}

#[test]
fn external_invoker_preserves_identity_kind_and_restores_scope() {
    assert!(current_external_function_invoker().is_none());
    let guard = install_external_function_invoker(Some(Arc::new(|call| {
        Box::pin(async move {
            assert_eq!(call.function, 0);
            assert_eq!(call.display_name, "published");
            assert!(call.arguments.iter().eq([Value::Num(2.0)].iter()));
            assert_eq!(call.requested_outputs, 1);
            crate::user_functions::test_support::rooted_single_value_sequence(Value::Num(12.0))
        })
    })));
    let result = futures::executor::block_on(try_call_external_function(ExternalFunctionCall {
        function: 0,
        display_name: "published".into(),
        arguments: crate::call::RootedFunctionArguments::ordinary(
            crate::execution::RootedValues::new(vec![Value::Num(2.0)])
                .expect("root external invocation fixture"),
        ),
        requested_outputs: 1,
    }))
    .expect("external invoker is installed")
    .expect("external call succeeds");
    assert_eq!(result.as_slice(), &[Value::Num(12.0)]);
    drop(guard);
    assert!(current_external_function_invoker().is_none());
}
