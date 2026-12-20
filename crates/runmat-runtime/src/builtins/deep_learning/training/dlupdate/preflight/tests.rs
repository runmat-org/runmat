use super::*;
use futures::executor::block_on;
use std::error::Error;

fn missing_callback() -> Value {
    Value::FunctionHandle("__missing_dlupdate_callback".into())
}

#[test]
fn network_leaf_mismatch_is_symmetric_and_never_calls_the_callback() {
    let network = Value::Object(ObjectInstance::new(model::DLNETWORK_CLASS.to_string()));
    for trees in [
        [network.clone(), Value::Num(1.0)],
        [Value::Num(1.0), network.clone()],
    ] {
        let error = block_on(dlupdate_builtin(
            crate::builtins::common::test_support::builtin_arguments(vec![
                missing_callback(),
                trees[0].clone(),
                trees[1].clone(),
            ]),
        ))
        .expect_err("network/leaf mismatch must precede callback invocation");
        assert_eq!(error.identifier(), Some("RunMat:deepLearning:InvalidInput"));
        assert!(error.to_string().contains("matching container structure"));
        assert!(error.source().is_none());
    }
}

#[test]
fn later_nested_shape_mismatch_precedes_an_earlier_leaf_callback() {
    let mut left = runmat_value::UnboundedStructValueBuilder::new();
    left.insert("First", Value::Num(1.0));
    left.insert(
        "Later",
        Value::Cell(CellArray::new(vec![Value::Num(2.0)], 1, 1).unwrap()),
    );
    let mut right = runmat_value::UnboundedStructValueBuilder::new();
    right.insert("First", Value::Num(3.0));
    right.insert(
        "Later",
        Value::Cell(CellArray::new(vec![Value::Num(4.0), Value::Num(5.0)], 1, 2).unwrap()),
    );
    let error = block_on(dlupdate_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![
            missing_callback(),
            Value::Struct(left.finish()),
            Value::Struct(right.finish()),
        ]),
    ))
    .expect_err("later mismatch must be admitted before first callback");
    assert_eq!(error.identifier(), Some("RunMat:deepLearning:InvalidInput"));
    assert!(error.to_string().contains("same shape"));
    assert!(error.source().is_none());
}
