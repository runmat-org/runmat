use super::*;
use crate::execution::CpuCooperationPolicy;
use futures::executor::block_on;
use runmat_execution::cancellation::CancellationSource;
use std::num::NonZeroU64;
use std::sync::atomic::{AtomicBool, Ordering};

struct Revocable(Arc<AtomicBool>);
impl HostEffectResourceLivenessLease for Revocable {
    fn is_current(&self) -> bool {
        self.0.load(Ordering::SeqCst)
    }
}

#[test]
fn resource_revocation_during_await_rejects_before_audio_publication() {
    let valid = Arc::new(AtomicBool::new(true));
    let mut cooperation = AudioCooperation::new(None, "audioread");
    cooperation.install_resource_liveness_lease(Arc::new(Revocable(valid.clone())));
    let error = block_on(cooperation.await_io(async {
        valid.store(false, Ordering::SeqCst);
        Ok::<_, std::io::Error>(7u8)
    }))
    .expect_err("revoked authority");
    assert_eq!(
        error.identifier(),
        Some("RunMat:Placement:StaleResourceAuthority")
    );
}

#[test]
fn provider_error_remains_available_when_lease_revokes_during_await() {
    let valid = Arc::new(AtomicBool::new(true));
    let mut cooperation = AudioCooperation::new(None, "audioinfo");
    cooperation.install_resource_liveness_lease(Arc::new(Revocable(valid.clone())));
    let error = block_on(cooperation.await_io(async {
        valid.store(false, Ordering::SeqCst);
        Err::<(), _>(std::io::Error::other("opened provider failed"))
    }))
    .expect("provider result retains its original cause")
    .expect_err("provider error");
    assert_eq!(error.to_string(), "opened provider failed");
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn service_cancelled_is_typed_even_when_invocation_token_is_not_marked() {
    let source = CancellationSource::new();
    let budget = CpuCooperationBudget::with_test_turn(
        CpuCooperationPolicy::WorkQuantum(NonZeroU64::new(1).unwrap()),
        source.token(),
        || Box::pin(async { Err(ExecutionServiceError::Cancelled) }),
    );
    let mut cooperation = AudioCooperation::with_budget(budget, "audioread");
    let error = block_on(cooperation.completed(1)).expect_err("service cancellation");
    assert_eq!(error.identifier(), Some("RunMat:Cancelled"));
    assert!(cooperation.was_cancelled());
    assert!(!source.token().is_cancelled());
}
