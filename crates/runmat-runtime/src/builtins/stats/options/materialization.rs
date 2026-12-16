//! Preserve operational causes at the statistics-options host materialization boundary.

use super::*;
use runmat_async::GpuGatherRetry;

pub(super) fn statset_materialization_error(source: RuntimeError) -> RuntimeError {
    let error = statset_error(&STATSET_ERROR_INVALID_ARGUMENT, source.message());
    retain_cause(error, source)
}

pub(super) fn statget_materialization_error(source: RuntimeError) -> RuntimeError {
    let error = statget_error(&STATGET_ERROR_INVALID_ARGUMENT, source.message());
    retain_cause(error, source)
}

fn retain_cause(mut error: RuntimeError, source: RuntimeError) -> RuntimeError {
    error.source = Some(Box::new(source));
    error.gpu_gather_retry = GpuGatherRetry::Never;
    error
}

#[cfg(test)]
mod tests;
