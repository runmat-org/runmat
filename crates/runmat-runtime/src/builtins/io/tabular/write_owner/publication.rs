//! One publication attempt retains its exact poll and commit disposition.

#[cfg(test)]
use super::StagedWriteError;
#[cfg(test)]
use crate::context::RuntimeContext;
use crate::execution::staged_file;
#[cfg(test)]
use runmat_filesystem::FsStagedOutput;

pub(in crate::builtins::io::tabular) use staged_file::error_disposition;
pub(in crate::builtins::io::tabular) use staged_file::interruption_error;

#[cfg(test)]
pub(super) async fn publish(
    runtime: Option<&RuntimeContext>,
    builtin: &'static str,
    stage: Box<dyn FsStagedOutput>,
) -> Result<(), StagedWriteError> {
    staged_file::publish(runtime, builtin, stage).await
}

#[cfg(test)]
#[path = "publication_tests.rs"]
mod tests;
