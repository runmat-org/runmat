//! External URL launches belong to the selected application host.
use super::RuntimeContext;
use crate::RuntimeError;
use runmat_execution::CancellationToken;
use url::Url;

pub(crate) const MAX_VIEWER_DOCUMENT_BYTES: usize = 16 * 1024 * 1024;

mod demo;
mod navigation;
mod document;
#[cfg(target_os = "linux")]
mod document_lease;
mod invocation;
#[cfg(all(target_os = "linux", feature = "linux-passive-web"))]
mod passive_document;
mod viewer;
pub use document::SelectedWebDocument;
#[cfg(target_os = "linux")]
pub use document_lease::{SelectedWebDocumentLease, WebDocumentResourcePath};
#[cfg(not(target_arch = "wasm32"))]
pub use invocation::ExternalWebFile;
pub use navigation::{WebFileLocation, WebNavigation, WebViewerOptions};
pub(crate) use viewer::SelectedWebViewer;
pub(super) use viewer::{viewer_unavailable, WebViewerReceivers};
pub use viewer::{
    GeneratedWebViewerReport, PreparedWebViewerPresentation, RuntimePreparedWebViewer,
    RuntimeWebViewerService, RuntimeWebViewerTab, WebViewerCommitOutcome, WebViewerContent,
    WebViewerRequest, WebViewerTab,
};

pub(crate) fn invalid_viewer_close_handle() -> RuntimeError {
    crate::build_runtime_error("close: invalid HTML Viewer handle")
        .with_builtin("close")
        .with_identifier("RunMat:close:InvalidHandle")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}

/// An external address. Local paths and inline HTML use the viewer's
/// filesystem and presentation authority instead of this transport.
#[derive(Clone, Eq, PartialEq)]
pub struct ExternalWebTarget(Url);

impl serde::Serialize for ExternalWebTarget {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.as_str())
    }
}

impl ExternalWebTarget {
    pub fn parse(address: &str) -> Result<Self, RuntimeError> {
        let invalid = || {
            crate::build_runtime_error("web: expected a valid HTTP, HTTPS, or mailto URL")
                .with_builtin("web")
                .with_identifier("RunMat:web:InvalidExternalAddress")
                .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
                .build()
        };
        if address.trim() != address || address.chars().any(char::is_control) {
            return Err(invalid());
        }
        let url = Url::parse(address).map_err(|_| invalid())?;
        match url.scheme() {
            "http" | "https" if url.has_host() => Ok(Self(url)),
            "mailto" if url.cannot_be_a_base() => Ok(Self(url)),
            _ => Err(invalid()),
        }
    }

    /// Supply this canonical URL as an argument to the platform opener.
    pub fn as_str(&self) -> &str {
        self.0.as_str()
    }

    /// Borrow the same validated URL for a native handoff.
    pub fn url(&self) -> &Url {
        &self.0
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExternalWebLaunch {
    Opened,
    NoBrowser,
    LaunchFailed,
}

impl ExternalWebLaunch {
    pub fn status_code(self) -> u8 {
        match self {
            Self::Opened => 0,
            Self::NoBrowser => 1,
            Self::LaunchFailed => 2,
        }
    }
}

/// An explicitly selected application launcher for external URLs and,
/// when supported, local HTML documents authorized by the selected filesystem.
/// Installing this port does not replace console, interaction or file services.
pub trait RuntimeExternalWebService {
    fn launch_external_web(
        &self,
        target: ExternalWebTarget,
        cancellation: CancellationToken,
    ) -> super::RuntimeServiceFuture<Result<ExternalWebLaunch, RuntimeError>>;

    #[cfg(not(target_arch = "wasm32"))]
    fn supports_external_web_file(&self) -> bool {
        false
    }

    /// Submit one previously authorized file to the system web browser.
    /// Before the OS handoff, recheck the original token and file grant.
    #[cfg(not(target_arch = "wasm32"))]
    fn launch_external_web_file(
        &self,
        _file: std::rc::Rc<ExternalWebFile>,
        _cancellation: CancellationToken,
    ) -> super::RuntimeServiceFuture<Result<ExternalWebLaunch, RuntimeError>> {
        Box::pin(async { Err(unavailable()) })
    }

    /// Whether this launcher serves admitted passive HTML documents from an
    /// isolated local origin, so relative resources load as they do on disk.
    #[cfg(target_os = "linux")]
    fn supports_admitted_local_web_document(&self) -> bool {
        false
    }

    /// Present a prepared passive document using this exact selected native
    /// host. Asset admission happens before calling this port.
    #[cfg(target_os = "linux")]
    fn launch_admitted_local_web_document(
        &self,
        _runtime: &RuntimeContext,
        _document: std::sync::Arc<SelectedWebDocumentLease>,
    ) -> super::RuntimeServiceFuture<Result<ExternalWebLaunch, RuntimeError>> {
        Box::pin(async { Err(unavailable()) })
    }
}

impl RuntimeContext {
    #[cfg(target_os = "linux")]
    pub async fn launch_admitted_local_web_document(
        &self,
        document: std::sync::Arc<SelectedWebDocumentLease>,
    ) -> Result<ExternalWebLaunch, RuntimeError> {
        let launcher = self
            .service_ports()
            .external_web()
            .filter(|_| self.execution_assignment().is_none())
            .ok_or_else(unavailable)?;
        let admission = invocation::ExternalWebAdmission::capture(self, "web")?;
        self.cpu_cooperation()
            .await_cancellable(admission.acknowledge(self, async {
                launcher
                    .launch_admitted_local_web_document(self, document)
                    .await
            }))
            .await
            .map_err(|error| error.into_runtime_error_in_context(Some(self)))?
    }

    pub async fn launch_external_web(
        &self,
        target: ExternalWebTarget,
    ) -> Result<ExternalWebLaunch, RuntimeError> {
        super::outside_effects::admit_web_page(self)?;
        // A session launcher cannot become worker authority through an
        // invocation clone. A worker's separately installed host still applies.
        if let Some(launcher) = self
            .service_ports()
            .external_web()
            .filter(|_| self.execution_assignment().is_none())
        {
            let budget = self.cpu_cooperation();
            let cancellation = budget.cancellation_token();
            return budget
                .await_cancellable(async {
                    launcher.launch_external_web(target, cancellation).await
                })
                .await
                .map_err(|error| error.into_runtime_error_in_context(Some(self)))?;
        }
        let host = self.service_ports().host().ok_or_else(unavailable)?;
        self.cpu_cooperation()
            .await_cancellable(async { host.launch_external_web(target).await })
            .await
            .map_err(|error| error.into_runtime_error_in_context(Some(self)))?
    }
}

pub(super) fn unavailable() -> RuntimeError {
    crate::build_runtime_error("The active host does not provide external browser launches")
        .with_identifier("RunMat:host:ExternalWebUnavailable")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}

#[cfg(test)]
mod tests;
