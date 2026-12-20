use super::*;
use std::error::Error;

#[test]
fn output_capacity_failure_preserves_operational_cause_without_retry() {
    let mut cooperation = super::super::cooperation::KmeansCooperation::new(None);
    let error = futures::executor::block_on(filled_f64(usize::MAX, 0.0, &mut cooperation))
        .expect_err("capacity overflow must fail without attempting an allocation");
    assert_eq!(error.identifier(), Some("RunMat:kmeans:Internal"));
    assert_eq!(error.gpu_gather_retry, crate::GpuGatherRetry::Never);
    assert!(error
        .source()
        .expect("original reservation failure")
        .is::<std::collections::TryReserveError>());
}
