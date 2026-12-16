use super::*;
use crate::context::host_effect::{
    HostEffectLiveAllocationKind, HostEffectStageReservation, ManagedHostEffectLedger,
};

#[test]
fn exact_strings_share_one_claim_through_error_drop() {
    let ledger = ManagedHostEffectLedger::new(256);
    let stage = ledger.reserve_stage(256).expect("stage");
    let claim = stage
        .reserve_live_exact_claim(HostEffectLiveAllocationKind::Diagnostic, 6)
        .expect("single diagnostic claim");
    let owner = ExactHostEffectDiagnosticStrings::render(6, 3, "hé", Some("id"), "r", claim)
        .expect("all three exact blocks");
    assert_eq!(owner.message.capacity(), 3);
    assert_eq!(owner.identifier.as_ref().unwrap().capacity(), 2);
    assert_eq!(owner.builtin.capacity(), 1);
    let error = owner.into_error();
    assert_eq!(error.message(), "hé");
    assert_eq!(error.identifier(), Some("id"));
    assert_eq!(error.context.builtin.as_deref(), Some("r"));
    let claimed = 6 + stage.live_claim_metadata_bytes();
    assert_eq!(ledger.snapshot().live_claimed_bytes, claimed as u64);
    drop(stage);
    assert_eq!(ledger.snapshot().live_claimed_bytes, claimed as u64);
    drop(error);
    assert_eq!(ledger.snapshot().live_claimed_bytes, 0);
}

#[test]
fn absent_identifier_stays_absent_without_an_allocation_or_placeholder() {
    let ledger = ManagedHostEffectLedger::new(256);
    let stage = ledger.reserve_stage(256).expect("stage");
    let claim = stage
        .reserve_live_exact_claim(HostEffectLiveAllocationKind::Diagnostic, 4)
        .expect("message and builtin claim");
    let owner = ExactHostEffectDiagnosticStrings::render(4, 3, "hé", None, "r", claim)
        .expect("optional identifier");
    assert!(owner.identifier.is_none());
    let error = owner.into_error();
    assert_eq!(error.message(), "hé");
    assert_eq!(error.identifier(), None);
    assert_eq!(error.context.builtin.as_deref(), Some("r"));
    assert_eq!(
        ledger.snapshot().live_claimed_bytes,
        (4 + stage.live_claim_metadata_bytes()) as u64
    );
    drop(stage);
    assert!(ledger.snapshot().live_reserved_bytes > 0);
    drop(error);
    assert_eq!(ledger.snapshot().live_claimed_bytes, 0);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
}

#[test]
fn allocation_or_length_failure_refunds_single_claim_without_partial_text() {
    let ledger = ManagedHostEffectLedger::new(256);
    let stage = ledger.reserve_stage(256).expect("stage");
    let claim = stage
        .reserve_live_exact_claim(HostEffectLiveAllocationKind::Diagnostic, 2)
        .expect("claim");
    assert!(matches!(
        ExactHostEffectDiagnosticStrings::render(2, 3, "abc", None, "", claim),
        Err(HostEffectAllocationError::ExceedsStageEnvelope)
    ));
    assert_eq!(ledger.snapshot().live_claimed_bytes, 0);
}

#[test]
fn formatting_mismatch_after_partial_write_refunds_without_escaping_text() {
    struct TooShort;
    impl fmt::Display for TooShort {
        fn fmt(&self, output: &mut fmt::Formatter<'_>) -> fmt::Result {
            output.write_str("a")
        }
    }

    let ledger = ManagedHostEffectLedger::new(256);
    let stage = ledger.reserve_stage(256).expect("stage");
    let claim = stage
        .reserve_live_exact_claim(HostEffectLiveAllocationKind::Diagnostic, 4)
        .expect("claim");
    assert!(matches!(
        ExactHostEffectDiagnosticStrings::render(4, 2, TooShort, Some("i"), "b", claim),
        Err(HostEffectAllocationError::InvalidInvocation)
    ));
    assert_eq!(ledger.snapshot().live_claimed_bytes, 0);
}

#[test]
fn utf8_source_layout_mismatch_refunds_before_box_or_text_escapes() {
    let ledger = ManagedHostEffectLedger::new(256);
    let stage = ledger.reserve_stage(256).expect("stage");
    let claim = stage
        .reserve_live_exact_claim(HostEffectLiveAllocationKind::Diagnostic, 4)
        .expect("claim");
    let bytes = vec![0xff];
    let source = std::str::from_utf8(&bytes).unwrap_err();
    assert!(matches!(
        ExactHostEffectDiagnosticStrings::render_with_utf8_source(
            4,
            "a",
            Some("i"),
            "b",
            source,
            claim,
        ),
        Err(HostEffectAllocationError::ExceedsStageEnvelope)
    ));
    assert_eq!(ledger.snapshot().live_claimed_bytes, 0);
}
