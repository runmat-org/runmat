//! Invocation-owned cooperation for potentially large boxplot factor products.

use crate::context::RuntimeContext;
use crate::execution::{CpuCooperationBudget, ExecutionServiceError};
use crate::{BuiltinResult, RuntimeError};

use super::{internal_with_source, NAME};

pub(super) struct BoxplotCooperation {
    budget: Option<CpuCooperationBudget>,
    runtime: Option<RuntimeContext>,
}

impl BoxplotCooperation {
    pub(super) fn new(runtime: Option<&RuntimeContext>) -> Self {
        Self {
            budget: runtime.map(|runtime| {
                CpuCooperationBudget::new(runtime.execution().clone(), runtime.cancellation())
            }),
            runtime: runtime.cloned(),
        }
    }

    #[cfg(test)]
    pub(super) fn with_budget(budget: CpuCooperationBudget) -> Self {
        Self {
            budget: Some(budget),
            runtime: None,
        }
    }

    pub(super) async fn completed(&mut self, units: u64) -> BuiltinResult<()> {
        let Some(budget) = self.budget.as_mut() else {
            return Ok(());
        };
        let result = budget.checkpoint(units).await;
        result.map_err(|error| self.service_error(error))
    }

    pub(super) fn budget(&mut self) -> Option<&mut CpuCooperationBudget> {
        self.budget.as_mut()
    }

    pub(super) fn service_error(&self, error: ExecutionServiceError) -> RuntimeError {
        match error {
            ExecutionServiceError::Cancelled => {
                let mut error = ExecutionServiceError::Cancelled
                    .into_runtime_error_in_context(self.runtime.as_ref());
                error.context = error.context.with_builtin(NAME);
                error
            }
            other => internal_with_source(
                "boxplot: execution service failed during preparation",
                other.into_runtime_error(),
            ),
        }
    }
}

#[cfg(test)]
mod tests;
