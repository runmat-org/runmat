use super::*;
use crate::context::physical_test_support::OwnedPhysicalProvider;
use runmat_accelerate_api::ThreadProviderGuard;

#[test]
fn selected_physical_extent_rejects_larger_owner_valid_view_without_retiring_inputs() {
    let provider: &'static OwnedPhysicalProvider =
        Box::leak(Box::new(OwnedPhysicalProvider::new()));
    let _owner = ThreadProviderGuard::set(Some(provider));
    let input = provider.allocate_f64(&[1, 1]);
    let exact = provider.allocate_f64(&[1, 1]);
    let (larger, larger_view) = provider.allocate_padded_f64_view(&[2, 2], &[1, 1]);
    assert_eq!(exact.handle.shape(), larger_view.shape());
    assert_eq!(
        exact.handle.physical().element_type(),
        larger_view.physical().element_type()
    );
    assert!(larger_view.physical().requested_bytes() > exact.handle.physical().requested_bytes());
    let admitted = AdmittedHostUploadOutputs {
        provider,
        outputs: vec![ProviderRepresentation {
            element_type: ProviderElementType::F64,
            storage: ProviderStorage::DenseReal,
            layout: ProviderLayout::ColumnMajorContiguous,
            shape: vec![1, 1],
            residency: ProviderResidency::Device,
        }],
        one_output_requested_bytes: Some(exact.handle.physical().requested_bytes()),
    };
    assert!(admitted.admits(&[&exact.handle]));
    assert!(!admitted.admits(&[&larger_view]));
    assert!(!admitted.admits(&[&input.handle, &exact.handle]));
    drop(larger_view);
    drop(larger);
    assert!(input.handle.allocation_lease().validate_live().is_ok());
    assert!(exact.handle.allocation_lease().validate_live().is_ok());
    assert_eq!(input.probe.retirements(), 0);
    assert_eq!(exact.probe.retirements(), 0);
}
