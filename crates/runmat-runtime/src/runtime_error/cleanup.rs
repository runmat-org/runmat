//! Preserve both execution and cleanup failures at an owning call boundary.
use super::{GpuGatherRetry, RuntimeError};
use runmat_async::runtime_error::RuntimeErrorSource;
use std::{error::Error, fmt};

pub fn complete_with_cleanup<T>(
    result: Result<T, RuntimeError>,
    cleanup: Result<(), RuntimeError>,
) -> Result<T, RuntimeError> {
    match (result, cleanup) {
        (result, Ok(())) => result,
        (Ok(_), Err(cleanup)) => Err(cleanup),
        (Err(mut primary), Err(cleanup)) => {
            primary.source = Some(Box::new(CombinedFailure {
                primary_source: primary.source.take(),
                cleanup,
            }));
            primary.gpu_gather_retry = GpuGatherRetry::Never;
            Err(primary)
        }
    }
}

#[derive(Debug)]
struct CombinedFailure {
    primary_source: Option<Box<RuntimeErrorSource>>,
    cleanup: RuntimeError,
}
impl fmt::Display for CombinedFailure {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "cleanup also failed: {}", self.cleanup)
    }
}
impl Error for CombinedFailure {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        self.primary_source
            .as_ref()
            .map(|error| error.as_ref() as _)
            .or(Some(&self.cleanup))
    }
}

#[cfg(test)]
mod tests;
