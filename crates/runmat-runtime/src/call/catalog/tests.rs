use super::*;
use runmat_types::{NumericClass, NumericDomain, NumericFact, ValueKindFact};
use std::sync::Arc;

fn single() -> ValueFact {
    ValueFact::scalar(ValueKindFact::Numeric(NumericFact {
        class: NumericClass::Single,
        domain: NumericDomain::Real,
    }))
}

#[test]
fn builtin_handle_delegates_to_catalog_inference() {
    let inferred = infer_builtin_callback(
        &Value::FunctionHandle("plus".into()),
        vec![single(), single()],
        1,
    )
    .expect("builtin callback");
    assert_eq!(
        inferred.outputs[0].numeric().map(|numeric| numeric.class),
        Some(NumericClass::Single)
    );
}

#[test]
fn source_function_shadowing_prevents_builtin_classification() {
    let _resolver =
        crate::user_functions::install_semantic_function_resolver(Some(Arc::new(|name| {
            (name == "plus").then_some(7)
        })))
        .expect("call-port scope");
    assert!(infer_builtin_callback(
        &Value::FunctionHandle("plus".into()),
        vec![single(), single()],
        1,
    )
    .is_none());
}
