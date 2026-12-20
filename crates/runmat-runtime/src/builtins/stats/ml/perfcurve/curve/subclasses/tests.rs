use super::*;

#[test]
fn suby_dimensions_must_fit_before_allocation() {
    let err = suby_buffer(usize::MAX, 2).unwrap_err();
    assert_eq!(err.identifier.as_deref(), ERROR_INVALID_ARGUMENT.identifier);
    assert!(err.message.contains("SubY dimensions overflow"));
}
