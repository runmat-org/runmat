//! Invocation cancellation for externally pending work owned by a call.

use futures::future::{select, Either};
use runmat_execution::cancellation::CancellationToken;
use std::future::Future;

use super::super::ExecutionServiceError;

pub(crate) async fn run<F: Future>(
    cancellation: &CancellationToken,
    future: F,
) -> Result<F::Output, ExecutionServiceError> {
    if cancellation.is_cancelled() {
        return Err(ExecutionServiceError::Cancelled);
    }
    let work = std::pin::pin!(future);
    // Poll the listener first on every wake. A provider may wake its own
    // pending open; if cancellation arrives before that wake is serviced,
    // polling the open first could perform the effect before we notice it.
    let result = match select(cancellation.cancelled(), work).await {
        Either::Left((_reason, _work)) => return Err(ExecutionServiceError::Cancelled),
        Either::Right((result, _listener)) => result,
    };
    if cancellation.is_cancelled() {
        return Err(ExecutionServiceError::Cancelled);
    }
    Ok(result)
}

#[cfg(test)]
#[path = "cancellable_await_tests.rs"]
mod tests;
