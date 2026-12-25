use super::representation_is_consistent;
use runmat_accelerate_api::{GpuTensorStorage, ProviderPrecision};

#[test]
fn floating_input_requires_a_physical_precision() {
    for precision in [ProviderPrecision::F32, ProviderPrecision::F64] {
        assert!(representation_is_consistent(
            GpuTensorStorage::Real,
            Some(precision),
            None,
            false,
        ));
    }
    assert!(!representation_is_consistent(
        GpuTensorStorage::Real,
        None,
        None,
        false,
    ));
}
