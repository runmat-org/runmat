use super::*;
use crate::context::host_effect::{
    HostEffectLiveAllocationKind, HostEffectStageReservation, ManagedHostEffectLedger,
    ManagedHostEffectStageReservation,
};
use std::sync::Arc;

struct TestReservation(Arc<ManagedHostEffectStageReservation>);

impl DiagnosticReservation for TestReservation {
    fn reserve_diagnostic_claim(
        &self,
        bytes: usize,
    ) -> Result<HostEffectLiveAllocationClaim, HostEffectAllocationError> {
        self.0
            .reserve_live_exact_claim(HostEffectLiveAllocationKind::Diagnostic, bytes)
    }
}

#[test]
fn fixed_errors_preserve_spelling_code_and_charge_through_last_owner() {
    let ledger = ManagedHostEffectLedger::new(4096);
    let stage = ledger.reserve_stage(4096).expect("stage");
    let reservation = TestReservation(stage.clone());
    for kind in [
        FixedReaderDiagnostic::ChangedSource,
        FixedReaderDiagnostic::InvalidUtf8,
        FixedReaderDiagnostic::MatrixOverflow,
        FixedReaderDiagnostic::LineOverflow,
        FixedReaderDiagnostic::ChunkOverflow,
    ] {
        let (descriptor, message) = kind.parts();
        let error = kind.render(Some(&reservation));
        assert_eq!(error.message(), message);
        assert_eq!(error.identifier(), descriptor.identifier);
        assert_eq!(error.context.builtin.as_deref(), Some(BUILTIN_NAME));
        assert!(error.source.is_none());
        assert!(error.retained_diagnostic_allocation.is_some());
        let payload = error.message.capacity()
            + error.identifier.as_ref().map_or(0, String::capacity)
            + error.context.builtin.as_ref().unwrap().capacity();
        assert_eq!(
            ledger.snapshot().live_claimed_bytes,
            (payload + stage.live_claim_metadata_bytes()) as u64
        );
        drop(error);
        assert_eq!(ledger.snapshot().live_claimed_bytes, 0);
    }
    drop(reservation);
    drop(stage);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
}

#[test]
fn maximum_plan_covers_every_fixed_diagnostic() {
    let maximum = maximum_fixed_diagnostic_bytes().expect("fixed lengths");
    for kind in [
        FixedReaderDiagnostic::ChangedSource,
        FixedReaderDiagnostic::InvalidUtf8,
        FixedReaderDiagnostic::MatrixOverflow,
        FixedReaderDiagnostic::LineOverflow,
        FixedReaderDiagnostic::ChunkOverflow,
    ] {
        let (descriptor, message) = kind.parts();
        assert!(
            maximum
                >= message.len() + descriptor.identifier.map_or(0, str::len) + BUILTIN_NAME.len()
        );
    }
}

#[test]
fn cancelled_utf8_source_reservation_returns_typed_allocation_failure() {
    struct Cancelled;
    impl DiagnosticReservation for Cancelled {
        fn reserve_diagnostic_claim(
            &self,
            _bytes: usize,
        ) -> Result<HostEffectLiveAllocationClaim, HostEffectAllocationError> {
            Err(HostEffectAllocationError::Cancelled)
        }
    }

    let bytes = vec![0xff];
    let utf8 = std::str::from_utf8(&bytes).unwrap_err();
    let error = FixedReaderDiagnostic::invalid_utf8_with_source(utf8, Some(&Cancelled));
    assert_eq!(error.identifier(), Some("RunMat:Cancelled"));
    assert!(error
        .source
        .as_deref()
        .is_some_and(|source| source.is::<HostEffectAllocationError>()));
    assert!(error.retained_diagnostic_allocation.is_none());
}
