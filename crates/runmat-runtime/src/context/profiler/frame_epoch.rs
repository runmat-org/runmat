//! Retained liveness for selected language frame observations, never a collector.
use super::*;
use runmat_execution::resource::ExactShared;
use std::cell::Cell;

pub(super) struct ProfilerFrameEpoch {
    session: RuntimeContextLocalId,
    generation: Cell<u64>,
    retired: Cell<bool>,
    // Last-owner destruction frees the exact shared block before this claim
    // refunds. No state, source, clock, buffer or RuntimeContext is retained.
    _claim: Option<runmat_value::ExactHostAllocationClaim>,
}

impl ProfilerFrameEpoch {
    pub(super) fn prepare(
        runtime: &RuntimeContext,
        owner: Option<&HostControlAllocationOwner>,
    ) -> Result<Option<ExactShared<Self>>, ProfilerCollectorError> {
        if runtime.profiler_control_budget().is_none() {
            return Ok(None);
        }
        if let Some(owner) = owner {
            owner.checkpoint(runtime)?;
        }
        let claim = owner
            .map(|owner| owner.claim(ExactShared::<Self>::requested_bytes()))
            .transpose()?;
        let epoch = ExactShared::try_new(Self {
            session: runtime.local_identity(),
            generation: Cell::new(0),
            retired: Cell::new(false),
            _claim: claim,
        })
        .map_err(|_| {
            ProfilerCollectorError::Allocation(HostAllocationError::Numeric(
                runmat_value::ExactHostNumericAllocationError::AllocationFailed,
            ))
        })?;
        if let Some(owner) = owner {
            owner.checkpoint(runtime)?;
        }
        Ok(Some(epoch))
    }

    pub(super) fn issue(&self, generation: u64) {
        self.generation.set(generation);
    }

    pub(super) fn retire(&self) {
        self.retired.set(true);
    }

    pub(super) fn is_retired(&self) -> bool {
        self.retired.get()
    }

    pub(super) fn is_retired_for(
        &self,
        id: ProfilerInvocationId,
        runtime: &RuntimeContext,
    ) -> Result<bool, ProfilerCollectorError> {
        if self.session != runtime.local_identity()
            || id.session != self.session
            || id.generation != self.generation.get()
        {
            return Err(ProfilerCollectorError::TransitionConflict);
        }
        Ok(self.retired.get())
    }
}
