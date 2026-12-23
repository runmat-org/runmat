//! Explicit rejection consumes one actual owning reference, never a borrow.
use runmat_accelerate_api::{allocation::GpuHandleReleaseError, GpuTensorHandle};
use runmat_async::runtime_error::RuntimeErrorSource;
use std::{error::Error, fmt};

use crate::RuntimeError;

/// Preserve the original semantic error and any owner-retaining cleanup failure.
/// Shared input aliases keep their own references; no provider selection or
/// protected-handle registry participates in retirement.
pub(crate) fn reject_gpu_output(output: GpuTensorHandle, mut error: RuntimeError) -> RuntimeError {
    // Invalid output is an attempted provider result, never capability absence.
    error.gpu_gather_retry = crate::GpuGatherRetry::Never;
    if let Err(cleanup) = output.release() {
        error
            .message
            .push_str(&format!("; provider result retirement failed: {cleanup}"));
        error.source = Some(Box::new(RejectedOutputCleanup {
            prior: error.source.take(),
            cleanup,
        }));
    }
    error
}

/// Retire every owned result of a failed multi-output provider call while
/// preserving the first semantic failure and chaining any physical cleanup
/// failures. Each element is one owned reference; shared input aliases are
/// never acquired or retired through this helper.
pub(crate) fn reject_gpu_outputs(
    outputs: impl IntoIterator<Item = GpuTensorHandle>,
    error: RuntimeError,
) -> RuntimeError {
    outputs
        .into_iter()
        .fold(error, |error, output| reject_gpu_output(output, error))
}

#[derive(Debug)]
struct RejectedOutputCleanup {
    prior: Option<Box<RuntimeErrorSource>>,
    cleanup: GpuHandleReleaseError,
}

impl fmt::Display for RejectedOutputCleanup {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.cleanup, formatter)
    }
}
impl Error for RejectedOutputCleanup {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self.prior.as_ref() {
            Some(prior) => Some(prior.as_ref()),
            None => Some(&self.cleanup),
        }
    }
}

#[cfg(test)]
mod tests;
