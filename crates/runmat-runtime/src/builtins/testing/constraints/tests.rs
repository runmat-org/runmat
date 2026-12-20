use super::*;

fn is_equal_to(
    runtime: Option<crate::context::RuntimeContext>,
    args: Vec<Value>,
) -> BuiltinResult<crate::execution::RootedValue> {
    super::is_equal_to(
        runtime,
        crate::execution::RootedValues::new(args)
            .map_err(|error| error.into_runtime_error())?
            .into(),
    )
}

fn is_true(
    runtime: Option<crate::context::RuntimeContext>,
    args: Vec<Value>,
) -> BuiltinResult<crate::execution::RootedValue> {
    super::is_true(
        runtime,
        crate::execution::RootedValues::new(args)
            .map_err(|error| error.into_runtime_error())?
            .into(),
    )
}

fn is_false(
    runtime: Option<crate::context::RuntimeContext>,
    args: Vec<Value>,
) -> BuiltinResult<crate::execution::RootedValue> {
    super::is_false(
        runtime,
        crate::execution::RootedValues::new(args)
            .map_err(|error| error.into_runtime_error())?
            .into(),
    )
}

#[test]
fn expected_value_is_retained_as_the_public_property() {
    let expected = Value::Int(runmat_value::IntValue::U64(u64::MAX));
    let result = is_equal_to(None, vec![expected.clone()]).unwrap();
    let Value::Object(object) = result.value() else {
        panic!("IsEqualTo must construct an object");
    };
    assert!(object
        .class_name()
        .is(runmat_types::standard::UNIT_TEST_IS_EQUAL_TO));
    assert_eq!(object.property("Expected"), Some(&expected));
    assert_eq!(object.property_count(), 1);
}

#[test]
fn boolean_constraints_reject_inputs_before_constructing_an_object() {
    for constructor in [is_true, is_false] {
        assert!(constructor(None, vec![]).is_ok());
        let error = constructor(None, vec![Value::Bool(true)]).unwrap_err();
        assert_eq!(error.identifier(), Some("RunMat:Testing:InvalidConstraint"));
    }
}

#[test]
fn equality_constraint_rejects_missing_and_extra_inputs() {
    for args in [
        vec![],
        vec![Value::Bool(true), Value::Bool(false)],
        vec![
            Value::String("A".into()),
            Value::String("IgnoringCase".into()),
            Value::Bool(true),
        ],
    ] {
        let error = is_equal_to(None, args).unwrap_err();
        assert_eq!(error.identifier(), Some("RunMat:Testing:InvalidConstraint"));
    }
}
