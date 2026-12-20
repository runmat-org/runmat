//! Setup-owned reusable stage reservations. The pool allocates its Arc slots
//! before any invocation; an acquired call only clones an existing Arc and
//! takes a checked generation. It does not certify a workload peak.

use super::*;
use std::sync::atomic::AtomicBool;
mod output;
use output::PooledOutputPermit;

pub struct ManagedHostEffectStagePool {
    slots: Vec<Arc<PooledStageSlot>>,
    admission: Mutex<()>,
}

pub struct ManagedHostEffectStageSlot {
    reservation: Option<Arc<dyn HostEffectStageReservation>>,
    pub generation: u64,
}

impl ManagedHostEffectStageSlot {
    pub fn reservation(&self) -> &Arc<dyn HostEffectStageReservation> {
        self.reservation.as_ref().expect("live stage acquisition")
    }

    pub fn into_reservation(mut self) -> Arc<dyn HostEffectStageReservation> {
        self.reservation.take().expect("live stage acquisition")
    }
}

impl Drop for ManagedHostEffectStageSlot {
    fn drop(&mut self) {
        if let Some(reservation) = &self.reservation {
            reservation.retire_invocation();
        }
    }
}

struct PooledStageSlot {
    reservation: ManagedHostEffectStageReservation,
    output: Arc<PooledOutputPermit>,
    mutation: Mutex<()>,
    live_reservation: AtomicBool,
    active_epoch: Arc<AtomicBool>,
    generation: AtomicU64,
    retired: AtomicBool,
}

impl ManagedHostEffectStagePool {
    pub const fn owned_output_claim_metadata_bytes() -> usize {
        super::OwnedOutputClaim::metadata_bytes()
    }

    pub fn new(
        ledger: &ManagedHostEffectLedger,
        capacity: usize,
    ) -> Result<Self, HostEffectAllocationError> {
        let mut slots = Vec::new();
        slots
            .try_reserve_exact(capacity)
            .map_err(|_| HostEffectAllocationError::AllocationFailed)?;
        for _ in 0..capacity {
            let reservation = ledger.reserve_stage(0)?;
            let active_epoch = Arc::new(AtomicBool::new(false));
            slots.push(Arc::new(PooledStageSlot {
                reservation: Arc::try_unwrap(reservation)
                    .unwrap_or_else(|_| unreachable!("new zero-byte reservation has one owner")),
                output: PooledOutputPermit::new(ledger, active_epoch.clone()),
                mutation: Mutex::new(()),
                live_reservation: AtomicBool::new(false),
                active_epoch,
                generation: AtomicU64::new(0),
                retired: AtomicBool::new(false),
            }));
        }
        Ok(Self {
            slots,
            admission: Mutex::new(()),
        })
    }

    pub fn acquire(
        &self,
        bytes: u64,
    ) -> Result<ManagedHostEffectStageSlot, HostEffectAllocationError> {
        let _admission = self.admission.lock().expect("managed stage pool lock");
        for slot in &self.slots {
            let _mutation = slot.mutation.lock().expect("managed stage slot lock");
            if slot.live_reservation.load(Ordering::Acquire)
                || slot.retired.load(Ordering::Acquire)
                || Arc::strong_count(slot) != 1
                || Arc::weak_count(slot) != 0
                || Arc::strong_count(&slot.active_epoch) != 2
                || Arc::strong_count(&slot.output) != 1
                || slot.reservation.reserved_bytes() != 0
            {
                continue;
            }
            let Some(generation) = slot.generation.load(Ordering::Acquire).checked_add(1) else {
                slot.retired.store(true, Ordering::Release);
                continue;
            };
            slot.reservation.promote_scan_envelope(bytes)?;
            slot.generation.store(generation, Ordering::Release);
            slot.live_reservation.store(true, Ordering::Release);
            slot.active_epoch.store(true, Ordering::Release);
            return Ok(ManagedHostEffectStageSlot {
                reservation: Some(Arc::clone(slot) as Arc<dyn HostEffectStageReservation>),
                generation,
            });
        }
        Err(HostEffectAllocationError::ExceedsCapacity)
    }
}

impl HostEffectStageReservation for PooledStageSlot {
    fn transfer_settled_stage_bytes(
        &self,
        bytes: u64,
        epoch: u64,
    ) -> Result<(), HostEffectAllocationError> {
        let _mutation = self.mutation.lock().expect("managed stage slot lock");
        if !self.live_reservation.load(Ordering::Acquire)
            || !self.active_epoch.load(Ordering::Acquire)
        {
            return Err(HostEffectAllocationError::InvalidInvocation);
        }
        self.output
            .transfer_settled_stage_bytes(&self.reservation, bytes, epoch)
    }

    fn managed_ledger(&self) -> Option<ManagedHostEffectLedger> {
        self.reservation.managed_ledger()
    }

    fn reserved_bytes(&self) -> u64 {
        self.reservation.reserved_bytes()
    }

    fn capacity_bytes(&self) -> u64 {
        self.reservation.capacity_bytes()
    }

    fn promote_scan_envelope(&self, bytes: u64) -> Result<(), HostEffectAllocationError> {
        let _mutation = self.mutation.lock().expect("managed stage slot lock");
        if !self.live_reservation.load(Ordering::Acquire)
            || !self.active_epoch.load(Ordering::Acquire)
        {
            return Err(HostEffectAllocationError::InvalidInvocation);
        }
        self.reservation.promote_scan_envelope(bytes)
    }

    fn reserve_live_exact(
        &self,
        kind: HostEffectLiveAllocationKind,
        bytes: usize,
    ) -> Result<Arc<dyn HostEffectLiveAllocationReservation>, HostEffectAllocationError> {
        let _mutation = self.mutation.lock().expect("managed stage slot lock");
        if !self.live_reservation.load(Ordering::Acquire)
            || !self.active_epoch.load(Ordering::Acquire)
        {
            return Err(HostEffectAllocationError::InvalidInvocation);
        }
        self.reservation.reserve_live_exact(kind, bytes)
    }

    fn reserve_live_exact_claim(
        &self,
        kind: HostEffectLiveAllocationKind,
        bytes: usize,
    ) -> Result<HostEffectLiveAllocationClaim, HostEffectAllocationError> {
        let _mutation = self.mutation.lock().expect("managed stage slot lock");
        if !self.live_reservation.load(Ordering::Acquire)
            || !self.active_epoch.load(Ordering::Acquire)
        {
            return Err(HostEffectAllocationError::InvalidInvocation);
        }
        self.reservation.reserve_live_exact_claim(kind, bytes)
    }

    fn live_claim_metadata_bytes(&self) -> usize {
        self.reservation.live_claim_metadata_bytes()
    }

    fn reserve_output_headroom(
        &self,
        _bytes: u64,
    ) -> Result<Arc<dyn HostEffectOutputHeadroom>, HostEffectAllocationError> {
        // A dynamic headroom Arc would bypass the setup-owned exact slot.
        Err(HostEffectAllocationError::Unavailable)
    }

    fn reserve_preallocated_output_permit(
        &self,
        bytes: u64,
        cancellation: runmat_execution::cancellation::CancellationToken,
        session_generation_owner: Arc<AtomicU64>,
        session_generation: u64,
    ) -> Result<Option<Arc<dyn runmat_value::ExactHostAllocationPermit>>, HostEffectAllocationError>
    {
        let _mutation = self.mutation.lock().expect("managed stage slot lock");
        if !self.live_reservation.load(Ordering::Acquire)
            || !self.active_epoch.load(Ordering::Acquire)
        {
            return Err(HostEffectAllocationError::InvalidInvocation);
        }
        self.output.prepare(
            bytes,
            cancellation,
            session_generation_owner,
            session_generation,
        )?;
        Ok(Some(self.output.clone()))
    }

    fn owned_output_claim_metadata_bytes(&self) -> usize {
        super::OwnedOutputClaim::metadata_bytes()
    }

    fn is_current(&self) -> bool {
        self.live_reservation.load(Ordering::Acquire)
            && self.active_epoch.load(Ordering::Acquire)
            && self.reservation.is_current()
    }

    fn slot_generation(&self) -> Option<u64> {
        Some(self.generation.load(Ordering::Acquire))
    }

    fn invocation_epoch(&self) -> Option<Arc<AtomicBool>> {
        Some(self.active_epoch.clone())
    }

    fn retire_invocation(&self) {
        let _mutation = self.mutation.lock().expect("managed stage slot lock");
        self.active_epoch.store(false, Ordering::Release);
        if self.live_reservation.swap(false, Ordering::AcqRel) {
            self.output.retire();
            self.reservation.retire_pooled_invocation();
        }
    }
}

#[cfg(test)]
mod tests;
