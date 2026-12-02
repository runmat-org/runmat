//! The local CLI selects the operating-system clipboard for its own script and
//! REPL sessions. Shared session factories and workers never install it.
use runmat_core::RunMatSession;
use runmat_runtime::context::{
    ClipboardRequest, ClipboardResponse, RuntimeClipboardService, RuntimeServiceFuture,
};
use runmat_runtime::{build_runtime_error, RuntimeError};
use std::cell::RefCell;
use std::rc::Rc;

/// The text operations the CLI needs from a platform clipboard. Tests supply
/// a stand-in because CI machines have no desktop clipboard.
pub(crate) trait ClipboardBackend {
    /// `Ok(None)` means the clipboard holds no text, which `clipboard('paste')`
    /// returns as empty characters.
    fn read_text(&mut self) -> Result<Option<String>, ClipboardBackendError>;
    fn write_text(&mut self, text: &str) -> Result<(), ClipboardBackendError>;
}

#[derive(Debug)]
pub(crate) enum ClipboardBackendError {
    /// No clipboard can be opened, for example without a display session.
    Unavailable(String),
    /// The clipboard was opened but the operation failed.
    Failed(String),
}

pub(crate) fn install_cli_clipboard(session: &mut RunMatSession) {
    session.install_clipboard_service(Rc::new(CliClipboard::new(OsClipboard::default())));
}

pub(crate) struct CliClipboard<B> {
    backend: Rc<RefCell<B>>,
}

impl<B: ClipboardBackend> CliClipboard<B> {
    pub(crate) fn new(backend: B) -> Self {
        Self {
            backend: Rc::new(RefCell::new(backend)),
        }
    }

    // The clipboard service trait answers with the runtime's error type.
    #[allow(clippy::result_large_err)]
    fn perform(
        backend: &RefCell<B>,
        request: &ClipboardRequest,
    ) -> Result<ClipboardResponse, RuntimeError> {
        let mut backend = backend.borrow_mut();
        let result = match request {
            ClipboardRequest::ReadText => backend
                .read_text()
                .map(|text| ClipboardResponse::Text { text }),
            ClipboardRequest::WriteText { text } => backend
                .write_text(text)
                .map(|()| ClipboardResponse::Written),
        };
        result.map_err(|error| match error {
            ClipboardBackendError::Unavailable(detail) => build_runtime_error(format!(
                "The operating-system clipboard is unavailable: {detail}"
            ))
            .with_identifier("RunMat:host:ClipboardUnavailable")
            .with_gpu_gather_retry(runmat_runtime::GpuGatherRetry::Never)
            .build(),
            ClipboardBackendError::Failed(detail) => build_runtime_error(format!(
                "The operating-system clipboard operation failed: {detail}"
            ))
            .with_identifier("RunMat:host:ClipboardFailed")
            .with_gpu_gather_retry(runmat_runtime::GpuGatherRetry::Never)
            .build(),
        })
    }
}

impl<B: ClipboardBackend + 'static> RuntimeClipboardService for CliClipboard<B> {
    fn request_clipboard(
        &self,
        request: Rc<ClipboardRequest>,
    ) -> RuntimeServiceFuture<Result<ClipboardResponse, RuntimeError>> {
        // The platform call is short and synchronous. It runs on first poll,
        // so a request dropped before polling has no clipboard effect.
        let backend = self.backend.clone();
        Box::pin(async move { Self::perform(&backend, &request) })
    }
}

/// The platform clipboard, opened on first use and kept for the session so
/// that text written on Linux stays available while RunMat runs.
#[derive(Default)]
pub(crate) struct OsClipboard {
    clipboard: Option<arboard::Clipboard>,
}

impl OsClipboard {
    fn open(&mut self) -> Result<&mut arboard::Clipboard, ClipboardBackendError> {
        if self.clipboard.is_none() {
            self.clipboard = Some(
                arboard::Clipboard::new()
                    .map_err(|error| ClipboardBackendError::Unavailable(error.to_string()))?,
            );
        }
        Ok(self.clipboard.as_mut().expect("clipboard opened above"))
    }
}

impl ClipboardBackend for OsClipboard {
    fn read_text(&mut self) -> Result<Option<String>, ClipboardBackendError> {
        match self.open()?.get_text() {
            Ok(text) => Ok(Some(text)),
            Err(arboard::Error::ContentNotAvailable) => Ok(None),
            Err(error) => Err(ClipboardBackendError::Failed(error.to_string())),
        }
    }

    fn write_text(&mut self, text: &str) -> Result<(), ClipboardBackendError> {
        self.open()?
            .set_text(text)
            .map_err(|error| ClipboardBackendError::Failed(error.to_string()))
    }
}

#[cfg(test)]
#[path = "clipboard/tests.rs"]
mod tests;
