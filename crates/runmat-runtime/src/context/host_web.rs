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
mod tests {
    use super::*;
    use crate::context::{
        HostInteraction, RuntimeHostService, RuntimeServiceFuture, RuntimeServicePorts,
    };
    use futures::executor::block_on;
    use std::{cell::Cell, rc::Rc};

    #[test]
    fn external_web_target_excludes_local_and_unsupported_schemes() {
        for (input, expected) in [
            ("HTTPS://example.test/a%20b", "https://example.test/a%20b"),
            ("mailto:local@example.test", "mailto:local@example.test"),
        ] {
            let target = ExternalWebTarget::parse(input).unwrap();
            assert_eq!(target.as_str(), expected);
            assert_eq!(serde_json::to_value(target).unwrap(), expected);
        }
        for input in [
            "notes.html",
            "file:///workspace/notes.html",
            "text://<h1>Hi</h1>",
            "unknown:external",
            " https://example.test/",
            "ht\ntps://example.test/",
        ] {
            let Err(error) = ExternalWebTarget::parse(input) else {
                panic!("expected external address rejection: {input}");
            };
            assert_eq!(
                error.identifier(),
                Some("RunMat:web:InvalidExternalAddress")
            );
        }
    }

    struct Host {
        calls: Cell<usize>,
        response: ExternalWebLaunch,
    }

    impl RuntimeHostService for Host {
        fn console(&self, _: crate::console::ConsoleStream, _: crate::console::ConsoleText) {}
        fn warning(&self, _: crate::warning_store::RuntimeWarning) {}
        fn interact(
            &self,
            _: HostInteraction,
        ) -> RuntimeServiceFuture<Result<crate::interaction::InteractionResponse, RuntimeError>>
        {
            panic!("launch must not use console interaction")
        }
        fn launch_external_web(
            &self,
            target: ExternalWebTarget,
        ) -> RuntimeServiceFuture<Result<ExternalWebLaunch, RuntimeError>> {
            assert_eq!(target.as_str(), "https://example.test/");
            self.calls.set(self.calls.get() + 1);
            let response = self.response;
            Box::pin(async move { Ok(response) })
        }
    }

    struct LocalLauncher(Cell<usize>, CancellationToken);

    impl RuntimeExternalWebService for LocalLauncher {
        fn launch_external_web(
            &self,
            target: ExternalWebTarget,
            cancellation: CancellationToken,
        ) -> RuntimeServiceFuture<Result<ExternalWebLaunch, RuntimeError>> {
            assert_eq!(target.as_str(), "https://example.test/");
            assert!(cancellation.same_generation(&self.1));
            self.0.set(self.0.get() + 1);
            Box::pin(async { Ok(ExternalWebLaunch::NoBrowser) })
        }
    }

    #[test]
    fn external_web_port_applies_only_to_its_local_session() {
        use runmat_execution::identity::{AttemptId, ExecutionScopeId, PoolId, TaskId, WorkerId};

        let target = || ExternalWebTarget::parse("https://example.test").unwrap();
        let host = Rc::new(Host {
            calls: Cell::new(0),
            response: ExternalWebLaunch::Opened,
        });
        let original = runmat_execution::cancellation::CancellationSource::new();
        let launcher = Rc::new(LocalLauncher(Cell::new(0), original.token()));
        let ports = RuntimeServicePorts::default().with_external_web(launcher.clone());
        let context = RuntimeContext::with_cancellation(
            Rc::new(crate::execution::RuntimeExecutionService::new()),
            original.token(),
        )
        .with_service_ports(ports.clone().with_host(host.clone()));
        drop(context.launch_external_web(target()));
        assert_eq!(launcher.0.get(), 0);
        assert_eq!(
            block_on(context.launch_external_web(target())).unwrap(),
            ExternalWebLaunch::NoBrowser
        );
        assert_eq!(launcher.0.get(), 1);
        assert_eq!(host.calls.get(), 0);

        let script = context.fork_selected_script_worker().unwrap();
        let lab = context.fork_parallel_lab(ports).unwrap();
        for worker in [script, lab] {
            assert_eq!(
                block_on(worker.launch_external_web(target()))
                    .unwrap_err()
                    .identifier(),
                Some("RunMat:host:ExternalWebUnavailable")
            );
        }
        {
            let _assignment = context.enter_execution_assignment(Some(
                runmat_execution::ProgramExecutionAssignment {
                    scope_id: ExecutionScopeId::derive(&[b"web-scope"]),
                    pool_id: PoolId::derive(&[b"web-pool"]),
                    task_id: TaskId::derive(&[b"web-task"]),
                    attempt_id: AttemptId::derive(&[b"web-attempt"]),
                    worker_id: WorkerId::derive(&[b"web-worker"]),
                    backend: runmat_execution::PoolBackend::LocalProcesses,
                    resources: Default::default(),
                },
            ));
            // The dedicated port must not take over the installed host's route.
            assert_eq!(
                block_on(context.launch_external_web(target())).unwrap(),
                ExternalWebLaunch::Opened
            );
        }
        assert_eq!(host.calls.get(), 1);

        let cancellation = runmat_execution::cancellation::CancellationSource::new();
        let cancelled = context.with_cancellation_token(cancellation.token());
        let request = cancelled.launch_external_web(target());
        cancellation.cancel(runmat_execution::CancellationReason::User);
        assert!(crate::runtime_error::error_has_control_cancellation_origin(
            &block_on(request).unwrap_err()
        ));
        assert_eq!(launcher.0.get(), 1);
        assert_eq!(host.calls.get(), 1);
    }

    #[test]
    fn external_web_uses_the_selected_host_and_observed_status() {
        let context =
            || RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()));
        let target = || ExternalWebTarget::parse("https://example.test").unwrap();
        let ambient_host = Rc::new(Host {
            calls: Cell::new(0),
            response: ExternalWebLaunch::Opened,
        });
        let ambient_context = context()
            .with_service_ports(RuntimeServicePorts::default().with_host(ambient_host.clone()));
        let _ambient = ambient_context.enter();
        assert_eq!(
            block_on(context().launch_external_web(target()))
                .unwrap_err()
                .identifier(),
            Some("RunMat:host:ExternalWebUnavailable")
        );
        for (response, code) in [
            (ExternalWebLaunch::Opened, 0),
            (ExternalWebLaunch::NoBrowser, 1),
            (ExternalWebLaunch::LaunchFailed, 2),
        ] {
            let host = Rc::new(Host {
                calls: Cell::new(0),
                response,
            });
            let selected = context()
                .with_service_ports(RuntimeServicePorts::default().with_host(host.clone()));
            drop(selected.launch_external_web(target()));
            assert_eq!(host.calls.get(), 0);
            assert_eq!(
                block_on(selected.launch_external_web(target()))
                    .unwrap()
                    .status_code(),
                code,
            );
            assert_eq!(host.calls.get(), 1);
        }
        for (result, expected) in [
            ("opened", ExternalWebLaunch::Opened),
            ("no_browser", ExternalWebLaunch::NoBrowser),
            ("launch_failed", ExternalWebLaunch::LaunchFailed),
        ] {
            let reply = serde_json::from_value::<ExternalWebLaunch>(result.into()).unwrap();
            assert_eq!(reply, expected);
        }
        assert!(serde_json::from_value::<ExternalWebLaunch>(0.into()).is_err());
        assert_eq!(ambient_host.calls.get(), 0);
    }
}
