//! Select the shared Linux desktop portal for the interactive CLI.

use runmat_execution::CancellationToken;
use runmat_process_host::{
    desktop_portal::{LocalPortal, PortalError},
    LaunchOutcome,
};
use runmat_runtime::{
    context::{
        ExternalWebFile, ExternalWebLaunch, ExternalWebTarget, RuntimeExternalWebService,
        RuntimeServiceFuture,
    },
    execution::ExecutionServiceError,
    RuntimeError,
};
use std::{env, path::Path, rc::Rc};

pub(super) struct Launcher(LocalPortal);

impl Launcher {
    pub(super) fn for_local_desktop() -> Option<Self> {
        let runtime = env::var_os("XDG_RUNTIME_DIR")?;
        let advertised_bus = env::var_os("DBUS_SESSION_BUS_ADDRESS");
        let portal = LocalPortal::for_session(Path::new(&runtime), advertised_bus.as_deref())?;
        let wayland = env::var_os("WAYLAND_DISPLAY");
        let x11 = env::var("DISPLAY").ok();
        portal
            .has_local_display(wayland.as_deref(), x11.as_deref())
            .then_some(Self(portal))
    }
}

impl RuntimeExternalWebService for Launcher {
    fn launch_external_web(
        &self,
        target: ExternalWebTarget,
        cancellation: CancellationToken,
    ) -> RuntimeServiceFuture<Result<ExternalWebLaunch, RuntimeError>> {
        let portal = self.0.clone();
        Box::pin(async move {
            project(
                portal
                    .open(target.url(), || check_cancellation(&cancellation))
                    .await,
            )
        })
    }

    fn supports_external_web_file(&self) -> bool {
        true
    }

    fn launch_external_web_file(
        &self,
        file: Rc<ExternalWebFile>,
        cancellation: CancellationToken,
    ) -> RuntimeServiceFuture<Result<ExternalWebLaunch, RuntimeError>> {
        let portal = self.0.clone();
        Box::pin(async move {
            check_cancellation(&cancellation)?;
            project(
                portal
                    .open_file(file.linux_portal_input()?, || {
                        check_cancellation(&cancellation)?;
                        file.check_current()
                    })
                    .await,
            )
        })
    }
}

#[expect(
    clippy::result_large_err,
    reason = "Returns the canonical owned RuntimeError contract; its storage policy belongs to runmat-runtime"
)]
fn project(
    result: Result<LaunchOutcome, PortalError<RuntimeError>>,
) -> Result<ExternalWebLaunch, RuntimeError> {
    match result {
        Ok(LaunchOutcome::Submitted) => Ok(ExternalWebLaunch::Opened),
        Ok(LaunchOutcome::NoHandler) => Ok(ExternalWebLaunch::NoBrowser),
        Ok(LaunchOutcome::Rejected) => Ok(ExternalWebLaunch::LaunchFailed),
        Err(PortalError::Unavailable) => Err(runmat_runtime::build_runtime_error(
            "The local desktop does not provide the required XDG OpenURI portal capability",
        )
        .with_identifier("RunMat:host:ExternalWebUnavailable")
        .with_gpu_gather_retry(runmat_runtime::GpuGatherRetry::Never)
        .build()),
        Err(PortalError::Authorization(error)) => Err(error),
    }
}

#[expect(
    clippy::result_large_err,
    reason = "Returns the canonical owned RuntimeError contract; its storage policy belongs to runmat-runtime"
)]
fn check_cancellation(cancellation: &CancellationToken) -> Result<(), RuntimeError> {
    if cancellation.is_cancelled() {
        Err(ExecutionServiceError::Cancelled.into_runtime_error())
    } else {
        Ok(())
    }
}
