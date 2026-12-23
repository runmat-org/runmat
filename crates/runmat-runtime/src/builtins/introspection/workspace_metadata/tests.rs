use super::*;

#[test]
fn metadata_bytes_remain_exact_until_the_public_double_field() {
    assert_eq!(bytes_as_presentation_double(8), 8.0);
    #[cfg(target_pointer_width = "64")]
    {
        let wide = usize::try_from(9_007_199_254_740_993_u64).expect("64-bit usize");
        assert_eq!(wide, 9_007_199_254_740_993_usize);
        assert_eq!(bytes_as_presentation_double(wide), 9_007_199_254_740_992.0);
    }
}

#[test]
fn invalid_gc_target_retains_whos_owner_and_original_cause() {
    let error = whos_gc_error(
        "handle object target",
        runmat_gc::GcError::InvalidPointer("stale target".into()),
    );
    assert_eq!(error.context.builtin.as_deref(), Some("whos"));
    assert!(error.message().contains("invalid handle object target"));
    assert!(error.source.is_some());
}
