use super::resident_output_from_sources;
use runmat_accelerate_api::{
    test_support::TestAllocationOwner, GpuHandleProvenance, GpuTensorStorage, NumericElementType,
};
use runmat_value::Value;

#[test]
fn preserves_explicit_source_intent() {
    let owner = TestAllocationOwner::new();
    let allocate = || {
        owner
            .allocate_zeroed(vec![2, 2], NumericElementType::F64, GpuTensorStorage::Real)
            .unwrap()
    };
    let automatic = allocate()
        .handle
        .with_provenance(GpuHandleProvenance::Automatic)
        .unwrap();
    let explicit = allocate()
        .handle
        .with_provenance(GpuHandleProvenance::Explicit)
        .unwrap();
    let output = allocate().handle;

    let Value::GpuTensor(output) =
        resident_output_from_sources(output, [&automatic, &explicit]).unwrap()
    else {
        panic!("resident output must remain a GPU tensor");
    };
    assert_eq!(
        runmat_accelerate_api::handle_provenance(&output),
        Some(GpuHandleProvenance::Explicit)
    );
}
