use super::*;
use runmat_accelerate_api::{
    test_support::TestAllocationOwner, GpuTensorStorage, NumericElementType,
};

#[test]
fn rejected_alias_consumes_only_the_result_reference_and_preserves_error_contract() {
    let owner = TestAllocationOwner::new();
    let allocation = owner
        .allocate_zeroed(vec![2, 1], NumericElementType::F64, GpuTensorStorage::Real)
        .unwrap();
    let error = crate::build_runtime_error("bad result")
        .with_identifier("RunMat:test")
        .with_builtin("test")
        .build();
    let error = reject_gpu_output(allocation.handle.clone(), error);
    assert_eq!(error.message(), "bad result");
    assert_eq!(error.identifier(), Some("RunMat:test"));
    assert_eq!(error.gpu_gather_retry, crate::GpuGatherRetry::Never);
    assert_eq!(error.context.builtin.as_deref(), Some("test"));
    assert_eq!(allocation.probe.retirements(), 0);
    let _error = reject_gpu_output(allocation.handle, error);
    assert_eq!(allocation.probe.retirements(), 1);
}

#[test]
fn rejected_multi_output_retires_each_owned_result_without_reclassifying_error() {
    let owner = TestAllocationOwner::new();
    let first = owner
        .allocate_zeroed(vec![1, 1], NumericElementType::F64, GpuTensorStorage::Real)
        .unwrap();
    let second = owner
        .allocate_zeroed(vec![1, 1], NumericElementType::F64, GpuTensorStorage::Real)
        .unwrap();
    let error = crate::build_runtime_error("invalid paired result")
        .with_identifier("RunMat:test")
        .build();
    let error = reject_gpu_outputs([first.handle, second.handle], error);
    assert_eq!(error.identifier(), Some("RunMat:test"));
    assert_eq!(first.probe.retirements(), 1);
    assert_eq!(second.probe.retirements(), 1);
}
