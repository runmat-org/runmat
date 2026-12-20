//! mnrfit's error boundary over the shared execution-owned CPU budget.

use super::{build_runtime_error, BuiltinResult, NAME};
use crate::context::RuntimeContext;
use crate::execution::CpuCooperationBudget;
use runmat_execution::cancellation::CancellationToken;

#[derive(Clone)]
pub(super) struct FitCancellation {
    token: Option<CancellationToken>,
    namespace: Option<String>,
}

impl FitCancellation {
    pub(super) fn new(runtime: Option<&RuntimeContext>) -> Self {
        Self {
            token: runtime.map(RuntimeContext::cancellation),
            namespace: runtime.map(RuntimeContext::error_namespace),
        }
    }

    pub(super) fn check(&self) -> BuiltinResult<()> {
        if self
            .token
            .as_ref()
            .is_some_and(CancellationToken::is_cancelled)
        {
            let namespace = self.namespace.as_deref().unwrap_or("RunMat");
            return Err(build_runtime_error("mnrfit: execution was cancelled")
                .with_identifier(format!("{namespace}:Cancelled"))
                .with_builtin(NAME)
                .build());
        }
        Ok(())
    }
}

pub(super) struct FitCooperation {
    cancellation: FitCancellation,
    budget: Option<CpuCooperationBudget>,
}

impl FitCooperation {
    pub(super) fn new(runtime: Option<&RuntimeContext>) -> Self {
        let cancellation = FitCancellation::new(runtime);
        let budget = runtime.map(|runtime| {
            CpuCooperationBudget::new(
                runtime.execution().clone(),
                cancellation
                    .token
                    .as_ref()
                    .expect("runtime owns invocation token")
                    .clone(),
            )
        });
        Self {
            cancellation,
            budget,
        }
    }

    pub(super) fn cancellation(&self) -> FitCancellation {
        self.cancellation.clone()
    }

    pub(super) fn check(&self) -> BuiltinResult<()> {
        self.cancellation.check()
    }

    #[cfg(test)]
    pub(super) fn with_budget(runtime: &RuntimeContext, budget: CpuCooperationBudget) -> Self {
        Self {
            cancellation: FitCancellation::new(Some(runtime)),
            budget: Some(budget),
        }
    }

    pub(super) async fn completed(&mut self, units: u64) -> BuiltinResult<()> {
        self.check()?;
        if let Some(budget) = self.budget.as_mut() {
            let result = budget.checkpoint(units).await;
            self.check()?;
            result.map_err(crate::execution::ExecutionServiceError::into_runtime_error)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
