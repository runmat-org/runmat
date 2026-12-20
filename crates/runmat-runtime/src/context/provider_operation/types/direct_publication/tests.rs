use super::{DirectProviderOutputContract, DirectProviderPublication};
use crate::context::physical_test_support::OwnedPhysicalProvider;
use runmat_accelerate_api::{
    ProviderElementType, ProviderFeasibilityQuery, ProviderLayout, ProviderOperationFamily,
    ProviderOperationIdentity, ProviderRepresentation, ProviderResidency, ProviderStorage,
    ProviderWorkload, ThreadProviderGuard,
};

#[test]
fn direct_publication_uses_selected_physical_extent_and_exact_owner() {
    let owner: &'static OwnedPhysicalProvider = Box::leak(Box::new(OwnedPhysicalProvider::new()));
    let foreign: &'static OwnedPhysicalProvider = Box::leak(Box::new(OwnedPhysicalProvider::new()));
    let _selected_owner = ThreadProviderGuard::set(Some(owner));
    let exact = owner.allocate_f64(&[1, 1]);
    let (retained_caller, larger_view) = owner.allocate_padded_f64_view(&[2, 2], &[1, 1]);
    assert_eq!(larger_view.shape(), exact.handle.shape());
    assert_eq!(
        larger_view.physical().element_type(),
        exact.handle.physical().element_type()
    );
    let expected = exact.handle.physical().requested_bytes();
    assert!(larger_view.physical().requested_bytes() > expected);
    assert!(DirectProviderPublication::fresh(0, None)
        .expect("no-output form")
        .can_publish());
    assert!(DirectProviderPublication::fresh(1, None).is_none());
    let mut admitted = DirectProviderPublication::fresh(1, Some(expected)).expect("bound");
    assert!(!admitted.can_publish());
    assert!(admitted.validate(owner, &[&exact.handle]));
    assert!(admitted.can_publish());
    let mut oversized = DirectProviderPublication::fresh(1, Some(expected)).expect("bound");
    assert!(!oversized.validate(owner, &[&larger_view]));
    assert!(!oversized.can_publish());
    assert!(!oversized.validate(owner, &[&exact.handle]));
    let mut wrong_owner = DirectProviderPublication::fresh(1, Some(expected)).expect("bound");
    assert!(!wrong_owner.validate(foreign, &[&exact.handle]));
    assert!(!wrong_owner.can_publish());
    let error = crate::build_runtime_error("invalid provider result")
        .with_identifier("RunMat:test")
        .build();
    let _ = crate::builtins::common::gpu_helpers::reject_gpu_output(larger_view, error);
    assert!(retained_caller
        .handle
        .allocation_lease()
        .validate_live()
        .is_ok());
    assert!(exact.handle.allocation_lease().validate_live().is_ok());
    assert_eq!(retained_caller.probe.retirements(), 0);
    assert_eq!(exact.probe.retirements(), 0);
}

#[test]
fn reused_publication_requires_explicit_contract_and_exact_admitted_live_views() {
    let owner: &'static OwnedPhysicalProvider = Box::leak(Box::new(OwnedPhysicalProvider::new()));
    let foreign: &'static OwnedPhysicalProvider = Box::leak(Box::new(OwnedPhysicalProvider::new()));
    let _selected_owner = ThreadProviderGuard::set(Some(owner));
    let output = owner.allocate_f64(&[1, 1]);
    let accepted = owner.allocate_f64(&[1, 1]);
    let representation = ProviderRepresentation {
        element_type: ProviderElementType::F64,
        storage: ProviderStorage::DenseReal,
        layout: ProviderLayout::ColumnMajorContiguous,
        shape: vec![1, 1],
        residency: ProviderResidency::Device,
    };
    let query = ProviderFeasibilityQuery {
        operation: ProviderOperationIdentity::new("test.reused-publication"),
        family: ProviderOperationFamily::Library,
        inputs: vec![representation.clone(), representation.clone()],
        outputs: vec![representation.clone(), representation],
        workload: ProviderWorkload::default(),
    };
    let live_bytes = output
        .handle
        .physical()
        .requested_bytes()
        .checked_add(accepted.handle.physical().requested_bytes())
        .expect("fixture extent");
    let returned_output = output.handle.clone();
    let returned_accepted = accepted.handle.clone();

    let mut fresh = DirectProviderPublication::from_query(
        &query,
        Some(0),
        live_bytes,
        DirectProviderOutputContract::Fresh,
    )
    .expect("fresh zero-byte receipt remains distinct");
    assert!(!fresh.validate_reused(
        owner,
        &[&returned_output, &returned_accepted],
        &[&output.handle, &accepted.handle],
    ));

    let mut admitted = DirectProviderPublication::from_query(
        &query,
        Some(0),
        live_bytes,
        DirectProviderOutputContract::ReusedInputs,
    )
    .expect("explicit reuse");
    assert!(!admitted.can_publish());
    assert!(admitted.validate_reused(
        owner,
        &[&returned_output, &returned_accepted],
        &[&output.handle, &accepted.handle],
    ));
    assert!(admitted.can_publish());

    let wrong_view = owner.allocate_f64(&[1, 1]);
    let mut mismatched = DirectProviderPublication::from_query(
        &query,
        Some(0),
        live_bytes,
        DirectProviderOutputContract::ReusedInputs,
    )
    .expect("explicit reuse");
    assert!(!mismatched.validate_reused(
        owner,
        &[&wrong_view.handle, &returned_accepted],
        &[&output.handle, &accepted.handle],
    ));
    assert!(!mismatched.can_publish());

    let derived_view = output
        .handle
        .with_view(runmat_accelerate_api::GpuTensorView::contiguous(vec![1, 1]))
        .expect("distinct view record on the same allocation");
    assert_eq!(derived_view, output.handle);
    assert_ne!(derived_view.view_identity(), output.handle.view_identity());
    let mut new_metadata = DirectProviderPublication::from_query(
        &query,
        Some(0),
        live_bytes,
        DirectProviderOutputContract::ReusedInputs,
    )
    .expect("explicit reuse");
    assert!(!new_metadata.validate_reused(
        owner,
        &[&derived_view, &returned_accepted],
        &[&output.handle, &accepted.handle],
    ));
    assert!(!new_metadata.can_publish());

    let mut wrong_owner = DirectProviderPublication::from_query(
        &query,
        Some(0),
        live_bytes,
        DirectProviderOutputContract::ReusedInputs,
    )
    .expect("explicit reuse");
    assert!(!wrong_owner.validate_reused(
        foreign,
        &[&returned_output, &returned_accepted],
        &[&output.handle, &accepted.handle],
    ));
    assert!(!wrong_owner.can_publish());
}
