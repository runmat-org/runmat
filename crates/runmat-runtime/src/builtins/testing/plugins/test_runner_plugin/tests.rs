use super::*;

#[test]
fn base_plugin_has_concrete_class_and_rejects_inputs() {
    let plugin = test_runner_plugin(
        None,
        crate::execution::RootedValues::new(vec![]).unwrap().into(),
    )
    .unwrap();
    assert!(
        matches!(plugin.value(), Value::Object(object) if object.class_name().is(runmat_types::standard::UNIT_TEST_RUNNER_PLUGIN))
    );
    let error = test_runner_plugin(
        None,
        crate::execution::RootedValues::new(vec![Value::Bool(true)])
            .unwrap()
            .into(),
    )
    .unwrap_err();
    assert_eq!(
        error.identifier.as_deref(),
        Some("RunMat:Testing:InvalidPlugin")
    );
}
