use super::*;

#[test]
fn rejected_view_does_not_retire_independently_retained_input() {
    use runmat_accelerate_api::{test_support::TestAllocationOwner, NumericElementType};
    let owner = TestAllocationOwner::new();
    let allocation = owner
        .allocate_zeroed(vec![2, 1], NumericElementType::F64, GpuTensorStorage::Real)
        .unwrap();
    let rejected = allocation
        .handle
        .with_view(allocation.handle.view().clone().with_shape(vec![1, 2]))
        .unwrap();
    let error = reject_output(
        rejected,
        crate::build_runtime_error("invalid output").build(),
    );
    drop(error);
    assert_eq!(allocation.probe.retirements(), 0);
    allocation
        .handle
        .allocation_lease()
        .validate_live()
        .unwrap();
    drop(allocation.handle);
    assert_eq!(allocation.probe.retirements(), 1);
}

#[test]
fn resident_input_reason_is_stable() {
    assert_eq!(
        InvalidResidentInput::Integer.detail(),
        "integer-class gpuArray inputs are not supported"
    );
    assert_eq!(
        InvalidResidentInput::Logical.detail(),
        "logical gpuArray inputs are not supported"
    );
    assert_eq!(
        InvalidResidentInput::Complex.detail(),
        "complex gpuArray inputs are not supported"
    );
}
