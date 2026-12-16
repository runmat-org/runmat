use super::*;

#[test]
fn pure_error_keeps_calling_builtin_and_downcastable_source() {
    let error: crate::RuntimeError =
        ImfilterKernelError::new("filter2", "filter2: invalid kernel").into();
    assert_eq!(error.context.builtin.as_deref(), Some("filter2"));
    assert_eq!(error.message(), "filter2: invalid kernel");
    assert!(error
        .source
        .as_ref()
        .is_some_and(|source| source.downcast_ref::<ImfilterKernelError>().is_some()));
}
