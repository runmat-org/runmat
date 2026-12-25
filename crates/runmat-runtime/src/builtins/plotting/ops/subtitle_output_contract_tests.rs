#[test]
fn missing_required_input_uses_identity_diagnostic() {
    let error = super::subtitle_builtin(crate::builtins::common::test_support::builtin_arguments(
        vec![],
    ))
    .expect_err("missing annotation input");
    assert_eq!(error.identifier(), Some("RunMat:subtitle:InvalidArgument"));
}
#[test]
fn excessive_outputs_reject_before_argument_or_graphics_effects() {
    let _outputs = crate::output_count::push_output_count(Some(2)).expect("output-count scope");
    let error = super::subtitle_builtin(crate::builtins::common::test_support::builtin_arguments(
        vec![],
    ))
    .expect_err("excess outputs");
    assert_eq!(error.identifier(), Some("RunMat:subtitle:TooManyOutputs"));
}
