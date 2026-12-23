//! Signal-domain error context for invocation-owned CPU cooperation.

use crate::builtins::common::validation::{self, IntegerBoundaryFailure, PreparedIntegerBoundary};
use crate::context::RuntimeContext;
use crate::execution::{CpuCooperationBudget, ExecutionServiceError};
use crate::{build_runtime_error, GpuGatherRetry, RuntimeError};
use runmat_builtins::{BuiltinErrorDescriptor, BuiltinExtensionDescriptor};
use runmat_value::Value;

/// Maximum uninterrupted scalar work between checks. The execution service,
/// not this bound, determines when a task turn is yielded.
pub(crate) const SIGNAL_WORK_CHUNK: u64 = 4096;

pub(crate) struct SignalCooperation {
    budget: Option<CpuCooperationBudget>,
    namespace: Option<String>,
    builtin: &'static str,
    integer_error_descriptor: Option<&'static BuiltinErrorDescriptor>,
}

impl SignalCooperation {
    pub(crate) fn new(runtime: Option<&RuntimeContext>, builtin: &'static str) -> Self {
        Self {
            budget: runtime.map(RuntimeContext::cpu_cooperation),
            namespace: runtime.map(RuntimeContext::error_namespace),
            builtin,
            integer_error_descriptor: None,
        }
    }

    pub(crate) fn with_integer_error_descriptor(
        mut self,
        descriptor: &'static BuiltinErrorDescriptor,
    ) -> Self {
        self.integer_error_descriptor = Some(descriptor);
        self
    }

    #[cfg(test)]
    pub(crate) fn with_budget(budget: CpuCooperationBudget, builtin: &'static str) -> Self {
        Self {
            budget: Some(budget),
            namespace: Some("RunMat".into()),
            builtin,
            integer_error_descriptor: None,
        }
    }

    pub(crate) async fn completed(&mut self, units: u64) -> Result<(), RuntimeError> {
        let Some(budget) = self.budget.as_mut() else {
            return Ok(());
        };
        budget
            .checkpoint(units)
            .await
            .map_err(|source| self.service_error(source))
    }

    /// Shared direct integer preparation uses the very same invocation budget
    /// as the numerical mapper. Callers own compatibility and complex-arithmetic
    /// admission before materialization; this boundary does not gather twice.
    pub(crate) async fn prepare_integer_boundary<'a>(
        &mut self,
        value: &'a Value,
        extension: &'static BuiltinExtensionDescriptor,
        role: &str,
    ) -> Result<PreparedIntegerBoundary<'a>, RuntimeError> {
        let prepared = self.prepare_integer_receipt(value, extension).await?;
        if !prepared.is_exact() {
            return Err(build_runtime_error(format!(
                "{}: integer {role} values must be exactly representable as double",
                self.builtin
            ))
            .with_builtin(self.builtin)
            .with_gpu_gather_retry(GpuGatherRetry::Never)
            .build());
        }
        Ok(prepared)
    }

    /// Integer-specialized numerical operations can consume the authenticated
    /// native payload without first requiring a binary64 conversion. In
    /// particular, sinc maps every nonzero integer exactly to zero.
    pub(crate) async fn prepare_integer_receipt<'a>(
        &mut self,
        value: &'a Value,
        extension: &'static BuiltinExtensionDescriptor,
    ) -> Result<PreparedIntegerBoundary<'a>, RuntimeError> {
        if validation::value_has_native_integer_class(value) {
            crate::compatibility::ensure_builtin_extension_enabled(extension, self.builtin)?;
        }
        let prepared = validation::prepare_direct_integer_f64_boundary(value, self.budget.as_mut())
            .await
            .map_err(|error| match error {
                IntegerBoundaryFailure::Execution(source) => self.service_error(source),
                IntegerBoundaryFailure::Operational(source) => {
                    self.boundary_operational_error(*source)
                }
                other => other.into_runtime_error(),
            })?;
        Ok(prepared)
    }

    fn service_error(&self, source: ExecutionServiceError) -> RuntimeError {
        let mut error = if source == ExecutionServiceError::Cancelled {
            build_runtime_error(format!("{}: execution was cancelled", self.builtin))
                .with_builtin(self.builtin)
                .with_identifier(format!(
                    "{}:Cancelled",
                    self.namespace.as_deref().unwrap_or("RunMat")
                ))
                .with_failure_origin(
                    crate::runtime_error::RuntimeFailureOrigin::ExecutionControlCancellation,
                )
                .build()
        } else {
            let mut error = source.clone().into_runtime_error();
            error.context.builtin = Some(self.builtin.to_string());
            error
        };
        error.source = Some(Box::new(source));
        error.gpu_gather_retry = GpuGatherRetry::Never;
        error
    }

    fn boundary_operational_error(&self, mut source: RuntimeError) -> RuntimeError {
        let Some(descriptor) = self.integer_error_descriptor else {
            source.context.builtin = Some(self.builtin.to_string());
            return source;
        };
        let span = source.span;
        let mut builder =
            build_runtime_error(format!("{}: {}", descriptor.message, source.message()))
                .with_builtin(self.builtin)
                .with_source(source)
                .with_gpu_gather_retry(GpuGatherRetry::Never);
        if let Some(identifier) = descriptor.identifier {
            builder = builder.with_identifier(identifier);
        }
        let mut owner = builder.build();
        owner.span = span;
        owner
    }
}

#[cfg(test)]
mod tests;
