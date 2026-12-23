//! Import-owned work accounting; scheduling and cancellation belong to the
//! invocation execution service, never to this parser.

use super::*;
use crate::execution::{CpuCooperationBudget, ExecutionServiceError};
use std::future::Future;

pub(super) struct ImportCooperation {
    budget: Option<CpuCooperationBudget>,
    namespace: Option<String>,
}

impl ImportCooperation {
    pub(super) fn new(runtime: Option<&crate::context::RuntimeContext>) -> Self {
        Self {
            budget: runtime.map(crate::context::RuntimeContext::cpu_cooperation),
            namespace: runtime.map(crate::context::RuntimeContext::error_namespace),
        }
    }

    #[cfg(test)]
    pub(super) fn with_budget(budget: CpuCooperationBudget) -> Self {
        Self {
            budget: Some(budget),
            namespace: Some("RunMat".to_string()),
        }
    }

    pub(super) async fn await_io<T, E, F>(
        &mut self,
        future: F,
        input: &input::ImportInput,
    ) -> BuiltinResult<Result<T, E>>
    where
        F: Future<Output = Result<T, E>>,
    {
        input.check_resource()?;
        let result = match self.budget.as_ref() {
            Some(budget) => budget
                .await_cancellable(future)
                .await
                .map_err(|e| self.error(e))?,
            None => future.await,
        };
        if result.is_ok() {
            input.check_resource()?;
        }
        Ok(result)
    }

    pub(super) async fn completed(&mut self, units: usize) -> BuiltinResult<()> {
        let Some(budget) = self.budget.as_mut() else {
            return Ok(());
        };
        budget
            .checkpoint(u64::try_from(units).unwrap_or(u64::MAX))
            .await
            .map_err(|error| self.error(error))
    }

    fn error(&self, error: ExecutionServiceError) -> RuntimeError {
        match error {
            ExecutionServiceError::Cancelled => {
                build_runtime_error("importdata: execution was cancelled")
                    .with_builtin(BUILTIN_NAME)
                    .with_identifier(format!(
                        "{}:Cancelled",
                        self.namespace.as_deref().unwrap_or("RunMat")
                    ))
                    .build()
            }
            other => other.into_runtime_error(),
        }
    }
}

#[cfg(test)]
mod tests;
