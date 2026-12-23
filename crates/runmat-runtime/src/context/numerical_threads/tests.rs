use super::*;

#[test]
fn stale_automatic_readback_refuses_reset_without_mutation() {
    let Some(actual) = automatic_maximum() else {
        let mut unsupported = SessionThreadPolicy::default();
        unsupported.initialize();
        assert!(unsupported.current().is_none());
        assert!(unsupported
            .select(NumericalThreadLimit::new(1), None)
            .is_none());
        assert!(unsupported.requested.is_none());
        return;
    };
    // One more than the backend's count: on macOS a captured count of one stays current
    // while Accelerate is available, so one is not a stale value there.
    let different = NumericalThreadLimit::new(actual.maximum() + 1);
    let mut policy = SessionThreadPolicy {
        initialized: true,
        automatic: different,
        requested: None,
    };
    assert!(policy.current().is_none());
    assert!(policy.select(NumericalThreadLimit::new(1), None).is_none());
    assert!(policy.requested.is_none());
    policy.requested = NumericalThreadLimit::new(3);
    assert_eq!(policy.current().unwrap().maximum(), 3);
    assert!(policy.select(None, None).is_none());
    assert_eq!(policy.requested.unwrap().maximum(), 3);
}

#[cfg(all(
    feature = "blas-lapack",
    not(target_arch = "wasm32"),
    target_os = "macos"
))]
#[test]
fn accelerate_multi_threaded_model_reports_every_logical_core() {
    if !crate::lapack::accelerate_threading::observed_multi_threaded() {
        return;
    }
    let cores = std::thread::available_parallelism().unwrap().get() as u32;
    assert_eq!(automatic_maximum().unwrap().maximum(), cores);
    let mut policy = SessionThreadPolicy::default();
    policy.initialize();
    assert_eq!(policy.current_for_host(None).unwrap().maximum(), cores);
    // A selected count applies and `automatic` restores the core count.
    let one = NumericalThreadLimit::new(1);
    assert_eq!(policy.select(one, None).unwrap().maximum(), cores);
    assert_eq!(policy.current_for_host(None), one);
    assert_eq!(policy.select(None, None), one);
    assert_eq!(policy.current_for_host(None).unwrap().maximum(), cores);
}
