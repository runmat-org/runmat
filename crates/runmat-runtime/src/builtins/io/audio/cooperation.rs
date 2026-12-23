//! Audio-owned work accounting; the runtime execution service owns yield policy.

use crate::context::host_effect::{
    stale_resource, HostEffectResourceLivenessLease, HostEffectStageReservation,
};
use crate::context::RuntimeContext;
use crate::execution::{CpuCooperationBudget, ExecutionServiceError};
use crate::{build_runtime_error, BuiltinResult, RuntimeError};
use std::future::Future;
use std::sync::Arc;

pub(super) struct AudioCooperation {
    budget: Option<CpuCooperationBudget>,
    namespace: Option<String>,
    builtin: &'static str,
    cancelled: bool,
    resource_liveness_lease: Option<Arc<dyn HostEffectResourceLivenessLease>>,
    stage_reservation: Option<Arc<dyn HostEffectStageReservation>>,
}

impl AudioCooperation {
    pub(super) fn new(runtime: Option<&RuntimeContext>, builtin: &'static str) -> Self {
        Self {
            budget: runtime.map(RuntimeContext::cpu_cooperation),
            namespace: runtime.map(RuntimeContext::error_namespace),
            builtin,
            cancelled: false,
            resource_liveness_lease: None,
            stage_reservation: None,
        }
    }

    #[cfg(test)]
    pub(super) fn with_budget(budget: CpuCooperationBudget, builtin: &'static str) -> Self {
        Self {
            budget: Some(budget),
            namespace: Some("RunMat".into()),
            builtin,
            cancelled: false,
            resource_liveness_lease: None,
            stage_reservation: None,
        }
    }

    /// True for a typed cancellation from either the invocation token or its
    /// execution service; no diagnostic-string inference is needed by feedback.
    pub(super) fn was_cancelled(&self) -> bool {
        self.cancelled
    }

    pub(super) fn install_resource_liveness_lease(
        &mut self,
        lease: Arc<dyn HostEffectResourceLivenessLease>,
    ) {
        self.resource_liveness_lease = Some(lease);
    }

    pub(super) fn install_stage_reservation(
        &mut self,
        reservation: Arc<dyn HostEffectStageReservation>,
    ) {
        self.stage_reservation = Some(reservation);
    }

    fn check_resource_liveness(&self) -> BuiltinResult<()> {
        if self
            .resource_liveness_lease
            .as_ref()
            .is_some_and(|permit| !permit.is_current())
            || self
                .stage_reservation
                .as_ref()
                .is_some_and(|permit| !permit.is_current())
        {
            Err(stale_resource())
        } else {
            Ok(())
        }
    }

    /// Suspend on provider I/O without losing the invocation's cancellation
    /// wakeup. The caller retains the original I/O error for its own descriptor.
    pub(super) async fn await_io<T, E, F>(&mut self, future: F) -> BuiltinResult<Result<T, E>>
    where
        F: Future<Output = Result<T, E>>,
    {
        self.check_resource_liveness()?;
        let Some(budget) = self.budget.as_ref() else {
            let value = future.await;
            if value.is_ok() {
                self.check_resource_liveness()?;
            }
            return Ok(value);
        };
        let outcome = budget.await_cancellable(future).await;
        let value = outcome.map_err(|error| self.runtime_error(error))?;
        if value.is_ok() {
            self.check_resource_liveness()?;
        }
        Ok(value)
    }

    pub(super) async fn completed(&mut self, units: usize) -> BuiltinResult<()> {
        self.check_resource_liveness()?;
        let Some(budget) = self.budget.as_mut() else {
            return Ok(());
        };
        let outcome = budget.checkpoint(units as u64).await;
        outcome.map_err(|error| self.runtime_error(error))?;
        self.check_resource_liveness()
    }

    fn runtime_error(&mut self, error: ExecutionServiceError) -> RuntimeError {
        match error {
            ExecutionServiceError::Cancelled => {
                self.cancelled = true;
                build_runtime_error(format!("{}: execution was cancelled", self.builtin))
                    .with_identifier(format!(
                        "{}:Cancelled",
                        self.namespace.as_deref().unwrap_or("RunMat")
                    ))
                    .with_builtin(self.builtin)
                    .build()
            }
            other => other.into_runtime_error(),
        }
    }
}

#[cfg(test)]
mod tests;
