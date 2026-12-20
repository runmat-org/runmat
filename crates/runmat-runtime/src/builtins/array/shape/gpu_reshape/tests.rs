use super::*;
use runmat_accelerate_api::{
    test_support::TestAllocationOwner, GpuTensorStorage, NumericElementType,
};

#[test]
fn contiguous_views_retain_exact_storage_and_last_alias_owns_retirement() {
    let owner = TestAllocationOwner::new();
    for (element, storage) in [
        (NumericElementType::F32, GpuTensorStorage::Real),
        (
            NumericElementType::U64,
            GpuTensorStorage::ComplexInterleaved,
        ),
    ] {
        let allocation = owner
            .allocate_zeroed(vec![1, 2, 1], element, storage)
            .unwrap();
        let source = allocation.handle;
        let output = reshape(source.clone(), &[2, 1], "squeeze").unwrap();
        assert!(source.shares_allocation_with(&output));
        assert_eq!(source.physical(), output.physical());
        assert_eq!(source.shape(), &[1, 2, 1]);
        assert_eq!(output.shape(), &[2, 1]);
        drop(source);
        assert_eq!(allocation.probe.retirements(), 0);
        drop(output);
        assert_eq!(allocation.probe.retirements(), 1);
    }
}

#[test]
fn zero_dimension_precedes_product_overflow_and_rejections_preserve_source() {
    let owner = TestAllocationOwner::new();
    let allocation = owner
        .allocate_zeroed(vec![0], NumericElementType::F64, GpuTensorStorage::Real)
        .unwrap();
    let output = reshape(allocation.handle.clone(), &[usize::MAX, 2, 0], "reshape").unwrap();
    assert_eq!(output.shape(), &[usize::MAX, 2, 0]);
    assert!(reshape(allocation.handle.clone(), &[usize::MAX, 2], "reshape").is_err());
    assert_eq!(allocation.probe.retirements(), 0);
    drop((output, allocation.handle));
    assert_eq!(allocation.probe.retirements(), 1);
}

#[test]
fn logical_producer_intent_and_explicit_provenance_survive_shape_views() {
    use runmat_accelerate_api::{GpuHandleProvenance, ProviderPrecision};
    let owner = TestAllocationOwner::new();
    let allocation = owner
        .allocate_logical_zeroed(vec![1, 2, 1], ProviderPrecision::F32)
        .unwrap();
    let source = allocation
        .handle
        .with_provenance(GpuHandleProvenance::Explicit)
        .unwrap();
    drop(allocation.handle);
    let output = reshape(source, &[2, 1], "shiftdim").unwrap();
    assert!(output.view().is_logical());
    assert!(runmat_accelerate_api::handle_is_explicit(&output));
    assert_eq!(output.physical().element_type(), NumericElementType::F32);
    drop(output);
    assert_eq!(allocation.probe.retirements(), 1);
}

#[test]
fn lazy_layout_is_not_silently_reinterpreted_without_its_owner() {
    use runmat_accelerate_api::{GpuTensorView, TransposeInfo};
    let owner = TestAllocationOwner::new();
    let allocation = owner
        .allocate_zeroed(vec![2, 3], NumericElementType::F64, GpuTensorStorage::Real)
        .unwrap();
    let source =
        allocation
            .handle
            .with_view(GpuTensorView::contiguous(vec![3, 2]).with_layout(
                GpuTensorLayout::Transpose(TransposeInfo {
                    base_rows: 2,
                    base_cols: 3,
                }),
            ))
            .unwrap();
    let facts = source.view().clone();
    assert!(reshape(source.clone(), &[6, 1], "reshape").is_err());
    assert_eq!(source.view(), &facts);
    assert_eq!(allocation.probe.retirements(), 0);
    drop((source, allocation.handle));
    assert_eq!(allocation.probe.retirements(), 1);
}
