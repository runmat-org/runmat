//! Select the shared Linux desktop portal for the interactive CLI.

use runmat_execution::CancellationToken;
use runmat_process_host::{
    desktop_portal::{LocalPortal, PortalError},
    local_document::LocalDocumentOrigin,
    LaunchOutcome,
};
use runmat_runtime::{
    context::{
        ExternalWebFile, ExternalWebLaunch, ExternalWebTarget, RuntimeContext,
        RuntimeExternalWebService, RuntimeServiceFuture, SelectedWebDocumentLease,
    },
    execution::ExecutionServiceError,
    RuntimeError,
};
use std::{cell::RefCell, env, path::Path, rc::Rc, sync::Arc};

const MAX_LOCAL_DOCUMENTS: usize = 4;

pub(super) struct Launcher {
    portal: LocalPortal,
    documents: Rc<RefCell<DocumentOrigins>>,
}

#[derive(Default)]
struct DocumentOrigins {
    live: Vec<LocalDocumentOrigin>,
    pending: usize,
}

struct DocumentReservation(Rc<RefCell<DocumentOrigins>>);

impl DocumentReservation {
    #[allow(clippy::result_large_err)]
    fn new(origins: Rc<RefCell<DocumentOrigins>>) -> Result<Self, RuntimeError> {
        let mut state = origins.borrow_mut();
        state.live.retain(LocalDocumentOrigin::is_running);
        if state.live.len() + state.pending >= MAX_LOCAL_DOCUMENTS {
            return Err(local_document_error(
                "the selected session has no free HTML presentation slot",
            ));
        }
        state.pending += 1;
        drop(state);
        Ok(Self(origins))
    }

    fn retain(&self, origin: LocalDocumentOrigin) {
        self.0.borrow_mut().live.push(origin);
    }
}

impl Drop for DocumentReservation {
    fn drop(&mut self) {
        self.0.borrow_mut().pending -= 1;
    }
}

impl Launcher {
    pub(super) fn for_local_desktop() -> Option<Self> {
        let runtime = env::var_os("XDG_RUNTIME_DIR")?;
        let advertised_bus = env::var_os("DBUS_SESSION_BUS_ADDRESS");
        let portal = LocalPortal::for_session(Path::new(&runtime), advertised_bus.as_deref())?;
        let wayland = env::var_os("WAYLAND_DISPLAY");
        let x11 = env::var("DISPLAY").ok();
        portal
            .has_local_display(wayland.as_deref(), x11.as_deref())
            .then(|| Self {
                portal,
                documents: Rc::new(RefCell::new(DocumentOrigins::default())),
            })
    }
}

impl RuntimeExternalWebService for Launcher {
    fn launch_external_web(
        &self,
        target: ExternalWebTarget,
        cancellation: CancellationToken,
    ) -> RuntimeServiceFuture<Result<ExternalWebLaunch, RuntimeError>> {
        let portal = self.portal.clone();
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
        let portal = self.portal.clone();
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

    fn supports_admitted_local_web_document(&self) -> bool {
        true
    }

    fn launch_admitted_local_web_document(
        &self,
        runtime: &RuntimeContext,
        document: Arc<SelectedWebDocumentLease>,
    ) -> RuntimeServiceFuture<Result<ExternalWebLaunch, RuntimeError>> {
        let portal = self.portal.clone();
        let origins = self.documents.clone();
        let runtime = runtime.clone();
        Box::pin(async move {
            let snapshot = document.snapshot_for_local_origin(&runtime).map_err(|_| {
                local_document_error("the selected passive HTML snapshot is unavailable")
            })?;
            let reservation = DocumentReservation::new(origins)?;
            let owner = document.clone();
            let origin = LocalDocumentOrigin::bind(
                snapshot,
                document.query(),
                document.fragment(),
                move || owner.check_current().is_ok(),
            )
            .await
            .map_err(|_| local_document_error("could not prepare the isolated HTML origin"))?;
            let check = || {
                document
                    .check_original_invocation(&runtime)
                    .map_err(|_| local_document_error("the original HTML presentation has retired"))
            };
            let status = project(portal.open(origin.address(), &check).await)?;
            if status == ExternalWebLaunch::Opened {
                // Only the exact selected launcher owns this browser lease.
                // Dropping failure/cancellation work never retains its port.
                check()?;
                reservation.retain(origin);
            }
            Ok(status)
        })
    }
}

// RuntimeError is the shared error type of this command path.
#[allow(clippy::result_large_err)]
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

// RuntimeError is the shared error type of this command path.
#[allow(clippy::result_large_err)]
fn check_cancellation(cancellation: &CancellationToken) -> Result<(), RuntimeError> {
    if cancellation.is_cancelled() {
        Err(ExecutionServiceError::Cancelled.into_runtime_error())
    } else {
        Ok(())
    }
}

fn local_document_error(message: &'static str) -> RuntimeError {
    runmat_runtime::build_runtime_error(message)
        .with_identifier("RunMat:web:ExternalFileUnavailable")
        .with_gpu_gather_retry(runmat_runtime::GpuGatherRetry::Never)
        .build()
}
