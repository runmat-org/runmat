//! One operation's original allocation decision, never a replacement grant.
use super::{
    HostAllocationCheckpoint, HostAllocationError, HostAllocationPlan, HostAllocationPolicy,
    HostAllocationReceipt, HostControlAllocationOwner,
};
use crate::context::{RuntimeContext, RuntimeContextLocalId};
use runmat_execution::CancellationToken;

#[derive(Clone)]
pub(crate) struct CapturedHostAllocation {
    context: RuntimeContextLocalId,
    cancellation: CancellationToken,
    checkpoint: Option<HostAllocationCheckpoint>,
}
impl CapturedHostAllocation {
    pub(crate) fn capture(runtime: &RuntimeContext) -> Result<Self, HostAllocationError> {
        let cancellation = runtime.cancellation();
        let checkpoint = HostAllocationReceipt::capture_owner(Some(runtime));
        if cancellation.is_cancelled() {
            return Err(HostAllocationError::Cancelled);
        }
        let checkpoint = checkpoint?;
        let result = Self {
            context: runtime.local_identity(),
            cancellation,
            checkpoint,
        };
        result.check(runtime)?;
        Ok(result)
    }
    pub(crate) fn check(&self, runtime: &RuntimeContext) -> Result<(), HostAllocationError> {
        self.check_token(runtime)?;
        match &self.checkpoint {
            Some(checkpoint) => {
                checkpoint.check(runtime)?;
                if HostAllocationReceipt::policy(Some(runtime))? != HostAllocationPolicy::Managed {
                    return Err(HostAllocationError::StaleAuthority);
                }
                checkpoint.check_original()?;
            }
            None => {
                if HostAllocationReceipt::policy(Some(runtime))? != HostAllocationPolicy::Unbounded
                {
                    return Err(HostAllocationError::StaleAuthority);
                }
            }
        }
        self.check_token(runtime)
    }
    fn check_token(&self, runtime: &RuntimeContext) -> Result<(), HostAllocationError> {
        if self.cancellation.is_cancelled() {
            return Err(HostAllocationError::Cancelled);
        }
        if self.context != runtime.local_identity()
            || !self.cancellation.same_generation(&runtime.cancellation())
        {
            return Err(HostAllocationError::StaleAuthority);
        }
        Ok(())
    }
    pub(crate) fn admit(
        &self,
        runtime: &RuntimeContext,
        plan: HostAllocationPlan,
    ) -> Result<Option<HostAllocationReceipt>, HostAllocationError> {
        self.check(runtime)?;
        let receipt = self
            .checkpoint
            .as_ref()
            .map(|checkpoint| HostAllocationReceipt::admit_captured(checkpoint.clone(), plan))
            .transpose()?;
        self.check(runtime)?;
        Ok(receipt)
    }
    pub(crate) fn control_owner(&self) -> Option<HostControlAllocationOwner> {
        self.checkpoint
            .as_ref()
            .map(|checkpoint| HostControlAllocationOwner::from_checkpoint(checkpoint, self.context))
    }
    /// Final publication check while a local owner is exclusively borrowed.
    /// The caller verifies the original external service immediately before
    /// locking; do not make another provider call under the lock.
    #[cfg(feature = "plot-core")]
    pub(crate) fn check_local_commit(
        &self,
        runtime: &RuntimeContext,
    ) -> Result<(), HostAllocationError> {
        self.check_token(runtime)?;
        if let Some(checkpoint) = &self.checkpoint {
            if !runtime
                .service_ports()
                .parallel()
                .is_some_and(|parallel| checkpoint.context.matches_parallel_owner(parallel))
            {
                return Err(HostAllocationError::StaleAuthority);
            }
            checkpoint.owner.check()?;
        }
        self.check_token(runtime)
    }
    pub(crate) fn cancellation_token(&self) -> CancellationToken {
        self.cancellation.clone()
    }
    pub(crate) fn is_managed(&self) -> bool {
        self.checkpoint.is_some()
    }
    pub(crate) fn trace_scratch(&self) -> Option<super::HostTraceScratchPermit> {
        self.control_owner().map(super::HostTraceScratchPermit::new)
    }
}
