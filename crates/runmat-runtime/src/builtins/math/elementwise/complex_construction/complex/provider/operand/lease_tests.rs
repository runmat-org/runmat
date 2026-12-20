use super::*;
use runmat_accelerate_api::{
    test_support::TestAllocationOwner, GpuTensorStorage, NumericElementType,
};

#[test]
fn operand_drop_preserves_borrowed_alias_and_retires_last_upload_owner() {
    let owner = TestAllocationOwner::new();
    let allocation = owner
        .allocate_zeroed(vec![2, 1], NumericElementType::F64, GpuTensorStorage::Real)
        .unwrap();
    let borrowed = RealGpuOperand {
        handle: allocation.handle.clone(),
    };
    drop(borrowed);
    assert_eq!(allocation.probe.retirements(), 0);
    allocation
        .handle
        .allocation_lease()
        .validate_live()
        .unwrap();
    let owned = RealGpuOperand {
        handle: allocation.handle,
    };
    drop(owned);
    assert_eq!(allocation.probe.retirements(), 1);
}
