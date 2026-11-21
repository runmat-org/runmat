//! Install the shared native association for the interactive CLI.

use runmat_execution::CancellationToken;
use runmat_process_host::{shell_dispatch, LaunchOutcome};
use runmat_runtime::{
    context::{
        ExternalWebLaunch, ExternalWebTarget, RuntimeExternalWebService, RuntimeServiceFuture,
    },
    execution::ExecutionServiceError,
    RuntimeError,
};

pub(super) use shell_dispatch::has_visible_window_station;

pub(super) struct Launcher;

impl RuntimeExternalWebService for Launcher {
    fn launch_external_web(
        &self,
        target: ExternalWebTarget,
        cancellation: CancellationToken,
    ) -> RuntimeServiceFuture<Result<ExternalWebLaunch, RuntimeError>> {
        Box::pin(async move {
            let outcome = shell_dispatch::open(target.url(), || {
                if cancellation.is_cancelled() {
                    Err(ExecutionServiceError::Cancelled.into_runtime_error())
                } else {
                    Ok(())
                }
            })?;
            Ok(match outcome {
                LaunchOutcome::Submitted => ExternalWebLaunch::Opened,
                LaunchOutcome::NoHandler => ExternalWebLaunch::NoBrowser,
                LaunchOutcome::Rejected => ExternalWebLaunch::LaunchFailed,
            })
        })
    }
}
