use super::*;
use std::error::Error;

#[test]
fn option_capacity_failure_keeps_original_operational_cause() {
    let mut headers = Vec::<u8>::new();
    let error = reserve_admission(
        &mut headers,
        usize::MAX,
        "tsne: option headers exceed available memory",
    )
    .expect_err("capacity overflow must reject before allocation");
    assert_eq!(error.identifier(), Some("RunMat:tsne:Internal"));
    assert_eq!(error.gpu_gather_retry, crate::GpuGatherRetry::Never);
    assert!(error
        .source()
        .expect("original reservation failure")
        .is::<std::collections::TryReserveError>());
}
