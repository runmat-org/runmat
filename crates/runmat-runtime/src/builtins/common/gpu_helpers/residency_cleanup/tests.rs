use super::*;
use runmat_accelerate_api::{
    test_support::TestAllocationOwner, GpuTensorStorage, NumericElementType,
};

#[test]
fn failed_barrier_visits_all_inputs_without_retiring_storage() {
    let owner = TestAllocationOwner::new();
    let allocations: Vec<_> = (0..3)
        .map(|_| {
            owner
                .allocate_zeroed(vec![1, 1], NumericElementType::F64, GpuTensorStorage::Real)
                .unwrap()
        })
        .collect();
    let handles: Vec<_> = allocations
        .iter()
        .map(|value| value.handle.clone())
        .collect();
    let mut visits = 0;
    let error = clear_with(&handles, "fixture", |_| {
        visits += 1;
        Err(ResidencyCleanupError::Unavailable)
    })
    .unwrap_err();
    assert_eq!(visits, 3);
    assert!(error.source.is_some());
    assert_eq!(error.gpu_gather_retry, crate::GpuGatherRetry::Never);
    for allocation in &allocations {
        allocation
            .handle
            .allocation_lease()
            .validate_live()
            .unwrap();
        assert_eq!(allocation.probe.retirements(), 0);
    }
}
