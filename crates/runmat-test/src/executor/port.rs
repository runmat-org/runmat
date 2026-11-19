use std::future::Future;
use std::pin::Pin;

use super::{ExecutionFailure, ExecutionRequest, ExecutionResponse};

pub type ExecutionFuture<'a> =
    Pin<Box<dyn Future<Output = Result<ExecutionResponse, ExecutionFailure>> + 'a>>;

pub trait TestExecutor {
    fn execute<'a>(&'a mut self, request: &'a ExecutionRequest) -> ExecutionFuture<'a>;

    /// Associate a locally retained failure with its exact emitted event.
    /// Discard the original when the publication policy modified the report
    /// or redaction is enabled, even if the message itself was unchanged.
    fn observe_fault_event(&mut self, _sequence: u64, _allow_original: bool) {}
}
