use super::*;
use crate::context::host_effect::{
    HostEffectLiveAllocationKind, HostEffectStageReservation, ManagedHostEffectLedger,
};

#[test]
fn exact_buffer_capacity_and_drop_follow_one_live_stage_claim() {
    let ledger = ManagedHostEffectLedger::new(8);
    let stage = ledger.reserve_stage(8).expect("eight-byte scan envelope");
    let claim = stage
        .reserve_live_exact(HostEffectLiveAllocationKind::CodecWorkspace, 8)
        .expect("exact claim");
    let mut buffer = ExactHostEffectBytes::new(8, HostEffectLiveAllocationClaim::Shared(claim))
        .expect("exact allocation");
    assert_eq!(buffer.capacity(), 8);
    assert_eq!(ledger.snapshot().live_claimed_bytes, 8);
    buffer.append(b"ab").expect("first append");
    buffer.append(b"cdefgh").expect("remaining capacity");
    assert_eq!(buffer.as_bytes(), b"abcdefgh");
    assert_eq!(
        buffer.append(b"x"),
        Err(HostEffectAllocationError::ExceedsStageEnvelope)
    );
    assert_eq!(buffer.as_bytes(), b"abcdefgh");
    buffer.truncate(3).expect("valid truncation");
    assert_eq!(buffer.as_bytes(), b"abc");
    buffer.clear();
    assert!(buffer.is_empty());
    drop(buffer);
    assert_eq!(ledger.snapshot().live_claimed_bytes, 0);
    stage
        .reserve_live_exact(HostEffectLiveAllocationKind::CodecWorkspace, 8)
        .expect("released bytes can be claimed again");
}

#[test]
fn empty_and_overflow_layouts_have_no_physical_payload() {
    #[derive(Debug)]
    struct Claim;
    impl runmat_async::ManagedDiagnosticAllocationLease for Claim {}
    impl HostEffectLiveAllocationReservation for Claim {}
    let mut empty =
        ExactHostEffectBytes::new(0, HostEffectLiveAllocationClaim::Shared(Arc::new(Claim)))
            .expect("empty owner");
    empty.append(b"").expect("empty append");
    assert_eq!(empty.as_bytes(), b"");
    assert_eq!(
        empty.append(b"x"),
        Err(HostEffectAllocationError::ExceedsStageEnvelope)
    );
    assert!(matches!(
        ExactHostEffectBytes::new(
            usize::MAX,
            HostEffectLiveAllocationClaim::Shared(Arc::new(Claim))
        ),
        Err(HostEffectAllocationError::Overflow)
    ));
}

#[test]
fn rejected_physical_allocation_releases_its_stage_claim() {
    let ledger = ManagedHostEffectLedger::new(4);
    let stage = ledger.reserve_stage(4).expect("stage");
    let claim = stage
        .reserve_live_exact(HostEffectLiveAllocationKind::CodecWorkspace, 4)
        .expect("claim");
    assert!(matches!(
        unsafe {
            ExactHostEffectBytes::new_with(4, HostEffectLiveAllocationClaim::Shared(claim), |_| {
                std::ptr::null_mut()
            })
        },
        Err(HostEffectAllocationError::AllocationFailed)
    ));
    assert_eq!(ledger.snapshot().live_claimed_bytes, 0);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 4);
}

#[test]
fn exact_utf8_transfer_retains_claim_until_after_physical_string_drop() {
    let ledger = ManagedHostEffectLedger::new(6);
    let stage = ledger.reserve_stage(6).expect("stage");
    let claim = stage
        .reserve_live_exact(HostEffectLiveAllocationKind::CodecWorkspace, 6)
        .expect("claim");
    let mut buffer = ExactHostEffectBytes::new(6, HostEffectLiveAllocationClaim::Shared(claim))
        .expect("exact bytes");
    buffer.append("héllo".as_bytes()).expect("six UTF-8 bytes");
    let (string, claim) = buffer.into_utf8_string().expect("valid UTF-8");
    assert_eq!(string, "héllo");
    assert_eq!(string.capacity(), 6);
    let error = runmat_async::runtime_error(string)
        .with_retained_diagnostic_allocation(claim.into_diagnostic_retention())
        .build();
    assert_eq!(error.message(), "héllo");
    assert_eq!(ledger.snapshot().live_claimed_bytes, 6);
    drop(stage);
    assert_eq!(ledger.snapshot().live_claimed_bytes, 6);
    drop(error);
    assert_eq!(ledger.snapshot().live_claimed_bytes, 0);
}

#[test]
fn invalid_utf8_transfer_drops_payload_and_refunds_claim() {
    let ledger = ManagedHostEffectLedger::new(1);
    let stage = ledger.reserve_stage(1).expect("stage");
    let claim = stage
        .reserve_live_exact(HostEffectLiveAllocationKind::CodecWorkspace, 1)
        .expect("claim");
    let mut buffer = ExactHostEffectBytes::new(1, HostEffectLiveAllocationClaim::Shared(claim))
        .expect("exact bytes");
    buffer.append(&[0xff]).expect("one invalid byte");
    assert!(buffer.into_utf8_string().is_err());
    assert_eq!(ledger.snapshot().live_claimed_bytes, 0);
}

#[test]
fn zero_capacity_utf8_transfer_uses_empty_string_without_allocator_pointer() {
    #[derive(Debug)]
    struct Claim;
    impl runmat_async::ManagedDiagnosticAllocationLease for Claim {}
    impl HostEffectLiveAllocationReservation for Claim {}
    let buffer =
        ExactHostEffectBytes::new(0, HostEffectLiveAllocationClaim::Shared(Arc::new(Claim)))
            .expect("zero-capacity owner");
    let (string, claim) = buffer.into_utf8_string().expect("empty UTF-8");
    assert!(string.is_empty());
    assert_eq!(string.capacity(), 0);
    drop(string);
    drop(claim);
}
