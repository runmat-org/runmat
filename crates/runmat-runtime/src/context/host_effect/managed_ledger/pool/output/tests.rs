use super::*;
use runmat_execution::cancellation::CancellationSource;

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn claimed_output_outlives_retired_stage_and_fences_slot_reuse() {
    let ledger = ManagedHostEffectLedger::new(96);
    let pool = ManagedHostEffectStagePool::new(&ledger, 1).unwrap();
    let stage = pool.acquire(8).unwrap();
    let session = Arc::new(AtomicU64::new(1));
    let cancellation = CancellationSource::new();
    let permit = stage
        .reservation()
        .reserve_preallocated_output_permit(64, cancellation.token(), session, 1)
        .unwrap()
        .unwrap();
    assert_eq!(ledger.snapshot().live_reserved_bytes, 72);
    assert!(matches!(
        permit.reserve_exact(1),
        Err(ExactHostNumericAllocationError::ExceedsPermit)
    ));
    let claim = permit.reserve_exact_claim(4).expect("owned claim");
    let charged = 4 + OwnedOutputClaim::metadata_bytes() as u64;
    assert_eq!(ledger.snapshot().live_claimed_bytes, charged);
    stage.reservation().retire_invocation();
    drop(stage);
    assert_eq!(ledger.snapshot().live_reserved_bytes, charged);
    assert!(matches!(
        pool.acquire(8),
        Err(HostEffectAllocationError::ExceedsCapacity)
    ));
    assert!(matches!(
        permit.reserve_exact_claim(1),
        Err(ExactHostNumericAllocationError::ExceedsPermit)
    ));
    drop(permit);
    assert!(matches!(
        pool.acquire(8),
        Err(HostEffectAllocationError::ExceedsCapacity)
    ));
    drop(claim);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    assert_eq!(ledger.snapshot().live_claimed_bytes, 0);
    let reused = pool.acquire(8).expect("final output owner released");
    assert_eq!(reused.generation, 2);
    drop(reused);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn cancellation_and_one_session_rebind_do_not_poison_peer_output() {
    let ledger = ManagedHostEffectLedger::new(160);
    let first_pool = ManagedHostEffectStagePool::new(&ledger, 1).unwrap();
    let second_pool = ManagedHostEffectStagePool::new(&ledger, 1).unwrap();
    let first = first_pool.acquire(8).unwrap();
    let second = second_pool.acquire(8).unwrap();
    let first_session = Arc::new(AtomicU64::new(1));
    let second_session = Arc::new(AtomicU64::new(1));
    let cancelled = CancellationSource::new();
    let first_permit = first
        .reservation()
        .reserve_preallocated_output_permit(64, cancelled.token(), first_session.clone(), 1)
        .unwrap()
        .unwrap();
    let second_permit = second
        .reservation()
        .reserve_preallocated_output_permit(
            64,
            CancellationSource::new().token(),
            second_session,
            1,
        )
        .unwrap()
        .unwrap();
    first_session.store(2, Ordering::Release);
    cancelled.cancel(runmat_execution::CancellationReason::User);
    assert!(matches!(
        first_permit.reserve_exact_claim(1),
        Err(ExactHostNumericAllocationError::ExceedsPermit)
    ));
    let peer = second_permit
        .reserve_exact_claim(1)
        .expect("peer remains current");
    drop(first);
    drop(first_permit);
    assert!(ledger.snapshot().live_reserved_bytes > 0);
    drop(second);
    drop(second_permit);
    drop(peer);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    assert_eq!(ledger.snapshot().live_claimed_bytes, 0);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn denied_claim_metadata_allocation_refunds_and_allows_reuse() {
    let ledger = ManagedHostEffectLedger::new(96);
    let pool = ManagedHostEffectStagePool::new(&ledger, 1).unwrap();
    let stage = pool.acquire(8).unwrap();
    let session = Arc::new(AtomicU64::new(1));
    stage
        .reservation()
        .reserve_preallocated_output_permit(64, CancellationSource::new().token(), session, 1)
        .unwrap()
        .unwrap();
    let output = &pool.slots[0].output;
    let before = ledger.snapshot();
    // SAFETY: null never transfers a physical allocation into the claim.
    let denied = unsafe { output.reserve_exact_claim_with(4, |_| std::ptr::null_mut()) };
    assert!(matches!(
        denied,
        Err(ExactHostNumericAllocationError::AllocationFailed)
    ));
    assert_eq!(
        ledger.snapshot().live_reserved_bytes,
        before.live_reserved_bytes
    );
    assert_eq!(ledger.snapshot().live_claimed_bytes, 0);
    let claim = output.reserve_exact_claim(4).expect("refunded headroom");
    drop(claim);
    drop(stage);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    assert_eq!(ledger.snapshot().live_claimed_bytes, 0);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn owned_claim_header_retires_before_its_funded_bytes_are_refunded() {
    let ledger = ManagedHostEffectLedger::new(96);
    let pool = ManagedHostEffectStagePool::new(&ledger, 1).unwrap();
    let stage = pool.acquire(8).unwrap();
    let session = Arc::new(AtomicU64::new(1));
    stage
        .reservation()
        .reserve_preallocated_output_permit(64, CancellationSource::new().token(), session, 1)
        .unwrap()
        .unwrap();
    let output = &pool.slots[0].output;
    let (owner, charged) = output.claim(4).expect("owned claim");
    let owner: Arc<dyn OwnedOutputClaimRefund> = owner;
    // SAFETY: the global allocator returns the exact requested block.
    let claim = unsafe { OwnedOutputClaim::try_box_with(owner, charged, |layout| alloc(layout)) }
        .expect("owned claim header");
    // SAFETY: the test Box owns one exact OwnedOutputClaim allocation;
    // the callback releases it once with its original layout.
    unsafe {
        OwnedOutputClaim::retire_owned_with(claim, |pointer, layout| {
            assert_eq!(ledger.snapshot().live_claimed_bytes, charged);
            std::alloc::dealloc(pointer.as_ptr(), layout);
        })
    };
    assert_eq!(ledger.snapshot().live_claimed_bytes, 0);
    drop(stage);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn retirement_while_claim_metadata_allocation_is_pending_refunds_once() {
    use std::sync::Barrier;

    let ledger = ManagedHostEffectLedger::new(96);
    let pool = ManagedHostEffectStagePool::new(&ledger, 1).unwrap();
    let stage = pool.acquire(8).unwrap();
    let session = Arc::new(AtomicU64::new(1));
    stage
        .reservation()
        .reserve_preallocated_output_permit(64, CancellationSource::new().token(), session, 1)
        .unwrap()
        .unwrap();
    let output = Arc::clone(&pool.slots[0].output);
    let entered = Arc::new(Barrier::new(2));
    let resume = Arc::new(Barrier::new(2));
    std::thread::scope(|scope| {
        let entered_worker = Arc::clone(&entered);
        let resume_worker = Arc::clone(&resume);
        let worker = scope.spawn(move || {
            // SAFETY: the closure returns a fresh global-allocator block
            // with the exact layout after the deterministic pause.
            let allocate = |layout| {
                entered_worker.wait();
                resume_worker.wait();
                // SAFETY: this is a fresh exact-layout global allocation.
                unsafe { alloc(layout) }
            };
            unsafe { output.reserve_exact_claim_with(4, allocate) }
        });
        entered.wait();
        assert!(ledger.snapshot().live_claimed_bytes > 0);
        stage.reservation().retire_invocation();
        drop(stage);
        resume.wait();
        assert!(matches!(
            worker.join().expect("claim worker"),
            Err(ExactHostNumericAllocationError::ExceedsPermit)
        ));
    });
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    assert_eq!(ledger.snapshot().live_claimed_bytes, 0);
    let next = pool.acquire(8).expect("retired slot and metadata refunded");
    assert_eq!(next.generation, 2);
}
