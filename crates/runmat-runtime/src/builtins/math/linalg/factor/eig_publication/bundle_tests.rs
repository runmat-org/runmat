use super::*;
use runmat_accelerate_api::{
    test_support::TestAllocationOwner, GpuTensorStorage, NumericElementType,
};
#[test]
fn partial_bundle_retires_only_its_owned_factors() {
    let owner = TestAllocationOwner::new();
    let source = owner
        .allocate_zeroed(vec![2, 2], NumericElementType::F64, GpuTensorStorage::Real)
        .unwrap();
    let first = owner
        .allocate_zeroed(
            vec![2, 1],
            NumericElementType::F64,
            GpuTensorStorage::ComplexInterleaved,
        )
        .unwrap();
    let second = owner
        .allocate_zeroed(
            vec![2, 2],
            NumericElementType::F64,
            GpuTensorStorage::ComplexInterleaved,
        )
        .unwrap();
    let mut outputs = PublishedFactors::new();
    outputs.insert(FactorRole::Eigenvalues, first.handle);
    outputs.insert(FactorRole::Diagonal, second.handle);
    assert_eq!(outputs.handles().count(), 2);
    outputs.retire().unwrap();
    assert_eq!(first.probe.retirements(), 1);
    assert_eq!(second.probe.retirements(), 1);
    assert_eq!(source.probe.retirements(), 0);
    drop(source.handle);
    assert_eq!(source.probe.retirements(), 1);
}
