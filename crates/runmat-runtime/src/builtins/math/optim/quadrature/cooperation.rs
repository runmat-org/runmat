//! One invocation-owned CPU budget across all adaptive subintervals.

use crate::builtins::common::validation::{self, IntegerBoundaryFailure, PreparedIntegerBoundary};
use crate::context::RuntimeContext;
use crate::execution::{CpuCooperationBudget, ExecutionServiceError};
use crate::{build_runtime_error, BuiltinResult, GpuGatherRetry};
use runmat_value::Value;

#[derive(Clone, Copy)]
pub(crate) enum QuadratureIdentity {
    Integral,
    Quad,
}

impl QuadratureIdentity {
    const fn name(self) -> &'static str {
        match self {
            Self::Integral => "integral",
            Self::Quad => "quad",
        }
    }
}

pub(crate) struct QuadratureCooperation {
    budget: Option<CpuCooperationBudget>,
    namespace: Option<String>,
    identity: QuadratureIdentity,
}

impl QuadratureCooperation {
    pub(crate) fn new(identity: QuadratureIdentity, runtime: Option<&RuntimeContext>) -> Self {
        Self {
            budget: runtime.map(RuntimeContext::cpu_cooperation),
            namespace: runtime.map(RuntimeContext::error_namespace),
            identity,
        }
    }

    pub(crate) async fn completed(&mut self, units: u64) -> BuiltinResult<()> {
        let Some(budget) = self.budget.as_mut() else {
            return Ok(());
        };
        let result = budget.checkpoint(units).await;
        result.map_err(|source| self.execution_failure(source))
    }

    fn execution_failure(&self, source: ExecutionServiceError) -> crate::RuntimeError {
        match source {
            source @ ExecutionServiceError::Cancelled => {
                let namespace = self.namespace.as_deref().unwrap_or("RunMat");
                build_runtime_error(format!("{}: execution was cancelled", self.identity.name()))
                    .with_identifier(format!("{namespace}:Cancelled"))
                    .with_builtin(self.identity.name())
                    .with_source(source)
                    .with_gpu_gather_retry(GpuGatherRetry::Never)
                    .build()
            }
            other => {
                let typed_source = other.clone();
                let mut failure = other.into_runtime_error();
                failure.context = failure.context.with_builtin(self.identity.name());
                failure.gpu_gather_retry = GpuGatherRetry::Never;
                if failure.source.is_none() {
                    failure.source = Some(Box::new(typed_source));
                }
                failure
            }
        }
    }

    pub(crate) async fn prepare_integer_boundary<'a>(
        &mut self,
        value: &'a Value,
    ) -> BuiltinResult<PreparedIntegerBoundary<'a>> {
        let result =
            validation::prepare_direct_integer_f64_boundary(value, self.budget.as_mut()).await;
        result.map_err(|error| match error {
            IntegerBoundaryFailure::Execution(source) => self.execution_failure(source),
            IntegerBoundaryFailure::Operational(source) => {
                let mut failure = *source;
                failure.context.builtin = Some(self.identity.name().to_string());
                failure.gpu_gather_retry = GpuGatherRetry::Never;
                failure
            }
            other => other.into_runtime_error(),
        })
    }

    #[cfg(test)]
    pub(crate) fn with_budget(identity: QuadratureIdentity, budget: CpuCooperationBudget) -> Self {
        Self {
            budget: Some(budget),
            namespace: Some("RunMat".into()),
            identity,
        }
    }
}

#[cfg(test)]
mod tests;
