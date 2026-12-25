use super::*;
use runmat_execution::{Digest, PlacementExecutionAuthorityRevision};

fn identity() -> PlacementPermitIdentity {
    let digest = Digest::sha256(b"managed observation");
    PlacementPermitIdentity {
        signature: digest,
        program: None,
        authority: PlacementExecutionAuthorityRevision::HostService(digest),
        provider_provenance: None,
        policy: digest,
    }
}

#[test]
fn setup_charges_requested_backing_and_releases_on_last_lease() {
    let bytes = ManagedObservationPool::requested_backing_bytes(1).unwrap();
    let ledger = ManagedHostEffectLedger::new(bytes);
    let pool = ManagedObservationPool::new(&ledger, 1).expect("one physical slot");
    assert_eq!(ledger.snapshot().live_reserved_bytes, bytes);
    let lease = pool
        .acquire(identity(), identity().signature)
        .expect("first lease");
    assert!(lease.same_owner(&pool));
    drop(pool);
    assert_eq!(ledger.snapshot().live_reserved_bytes, bytes);
    let callback_held = Arc::clone(&lease);
    drop(lease);
    assert!(callback_held.is_current());
    assert_eq!(ledger.snapshot().live_reserved_bytes, bytes);
    drop(callback_held);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
}

#[test]
fn exhausted_and_foreign_slots_cannot_be_reused_until_drop() {
    let bytes = ManagedObservationPool::requested_backing_bytes(2).unwrap();
    let first = ManagedObservationPool::new(&ManagedHostEffectLedger::new(bytes), 1).unwrap();
    let other = ManagedObservationPool::new(&ManagedHostEffectLedger::new(bytes), 1).unwrap();
    let lease = first.acquire(identity(), identity().signature).unwrap();
    assert!(!lease.same_owner(&other));
    assert!(matches!(
        first.acquire(identity(), identity().signature),
        Err(HostEffectAllocationError::ExceedsCapacity)
    ));
    let callback_held = Arc::clone(&lease);
    drop(lease);
    assert!(matches!(
        first.acquire(identity(), identity().signature),
        Err(HostEffectAllocationError::ExceedsCapacity)
    ));
    drop(callback_held);
    assert!(first
        .acquire(identity(), identity().signature)
        .unwrap()
        .is_current());
}

#[test]
fn matching_invalidation_fences_late_observation_and_reuse_has_new_generation() {
    let bytes = ManagedObservationPool::requested_backing_bytes(1).unwrap();
    let pool = ManagedObservationPool::new(&ManagedHostEffectLedger::new(bytes), 1).unwrap();
    let first = pool.acquire(identity(), identity().signature).unwrap();
    let first_generation = first.generation;
    pool.invalidate(&PlacementInvalidation::All);
    assert!(!first.is_current());
    drop(first);
    let next = pool.acquire(identity(), identity().signature).unwrap();
    assert!(next.is_current());
    assert_ne!(next.generation, first_generation);
}

#[test]
fn provider_provenance_invalidates_matching_managed_lease_only() {
    let bytes = ManagedObservationPool::requested_backing_bytes(2).unwrap();
    let pool = ManagedObservationPool::new(&ManagedHostEffectLedger::new(bytes), 2).unwrap();
    let provider_a = Digest::sha256(b"provider A");
    let provider_b = Digest::sha256(b"provider B");
    let mut first_identity = identity();
    first_identity.authority =
        PlacementExecutionAuthorityRevision::RuntimeBindingSession(Digest::sha256(b"VM"));
    first_identity.provider_provenance = Some(provider_a);
    let mut second_identity = first_identity;
    second_identity.provider_provenance = Some(provider_b);
    let first = pool
        .acquire(first_identity, first_identity.signature)
        .unwrap();
    let second = pool
        .acquire(second_identity, second_identity.signature)
        .unwrap();
    pool.invalidate(&PlacementInvalidation::Provider { digest: provider_a });
    assert!(!first.is_current());
    assert!(second.is_current());
}

#[test]
fn ledger_revocation_fences_existing_and_new_slots() {
    let bytes = ManagedObservationPool::requested_backing_bytes(1).unwrap();
    let ledger = ManagedHostEffectLedger::new(bytes);
    let pool = ManagedObservationPool::new(&ledger, 1).unwrap();
    let lease = pool.acquire(identity(), identity().signature).unwrap();
    ledger.revoke();
    assert!(!lease.is_current());
    drop(lease);
    assert!(matches!(
        pool.acquire(identity(), identity().signature),
        Err(HostEffectAllocationError::Revoked)
    ));
}
