use super::*;
use crate::context::host_presentation::tests::Witness;
use crate::context::physical_test_support::OwnedPhysicalProvider;
use runmat_accelerate_api::ThreadProviderGuard;
use runmat_execution::{cancellation::CancellationSource, CancellationReason};
use std::rc::Rc;

#[test]
fn host_computed_route_uses_no_prototype_readback_or_gpu_draw() {
    let provider: &'static OwnedPhysicalProvider =
        Box::leak(Box::new(OwnedPhysicalProvider::new()));
    let _owner = ThreadProviderGuard::set(Some(provider));
    let allocation = provider.allocate_f64(&[2, 2]);
    let witness = Rc::new(Witness::default());
    let selected = select_host_computed_result(
        Some(&witness.context()),
        ExactHostComputedResult {
            operation: "rand",
            variant: "automatic-like-host-random",
            source: &allocation.handle,
            domain_facts: Digest::sha256(b"single-route-host-result"),
            host_result_bytes: ResourceByteBound::Known(32),
            host_compute_scratch: ResourceByteBound::Known(0),
            upload: None,
        },
    )
    .expect("host result selected without readback capability");
    let HostComputedSelection::Host(Some(receipt)) = selected else {
        panic!("host route required");
    };
    receipt.finish(true);
    assert_eq!(witness.selections(), 1);
    assert_eq!(witness.feedback().len(), 1);

    let cancellation = CancellationSource::new();
    let cancelled_runtime = witness
        .context()
        .with_cancellation_token(cancellation.token());
    let selected = select_host_computed_result(
        Some(&cancelled_runtime),
        ExactHostComputedResult {
            operation: "rand",
            variant: "automatic-like-host-random",
            source: &allocation.handle,
            domain_facts: Digest::sha256(b"cancelled-host-result"),
            host_result_bytes: ResourceByteBound::Known(32),
            host_compute_scratch: ResourceByteBound::Known(0),
            upload: None,
        },
    )
    .expect("host result selected before cancellation");
    let HostComputedSelection::Host(Some(receipt)) = selected else {
        panic!("host route required");
    };
    cancellation.cancel(CancellationReason::User);
    receipt.finish(true);
    assert_eq!(witness.feedback().len(), 1);
}
