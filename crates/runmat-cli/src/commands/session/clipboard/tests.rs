//! The CLI clipboard through a stand-in backend: CI machines have no desktop
//! clipboard, and tests never touch a developer's clipboard.
use super::*;
use runmat_core::abi::{DiagnosticSeverity, ExecutionRequest, HostExecutionPolicy, SourceInput};

#[derive(Default)]
struct StandIn {
    text: Rc<RefCell<Option<String>>>,
    failure: Option<fn() -> ClipboardBackendError>,
}

impl ClipboardBackend for StandIn {
    fn read_text(&mut self) -> Result<Option<String>, ClipboardBackendError> {
        if let Some(failure) = self.failure {
            return Err(failure());
        }
        Ok(self.text.borrow().clone())
    }

    fn write_text(&mut self, text: &str) -> Result<(), ClipboardBackendError> {
        if let Some(failure) = self.failure {
            return Err(failure());
        }
        *self.text.borrow_mut() = Some(text.to_owned());
        Ok(())
    }
}

fn session(backend: StandIn) -> RunMatSession {
    let mut session = RunMatSession::with_options(false, false).expect("session");
    session.install_clipboard_service(Rc::new(CliClipboard::new(backend)));
    session
}

fn run(session: &mut RunMatSession, source: &str) {
    let request = ExecutionRequest::for_source(
        SourceInput::Text {
            name: "<cli-clipboard-test>".into(),
            text: source.into(),
        },
        session.compat_mode(),
        HostExecutionPolicy::default(),
        session.workspace_handle(),
    );
    let outcome = futures::executor::block_on(session.execute_request(request))
        .result
        .unwrap_or_else(|error| panic!("{source}: {error:?}"));
    assert!(
        outcome
            .diagnostics
            .iter()
            .all(|diagnostic| diagnostic.severity != DiagnosticSeverity::Error),
        "{source}: {:?}",
        outcome.diagnostics
    );
}

/// clipboard.html R2026a: clipboard('copy',data), clipboard('paste') and
/// str = clipboard('paste'), through the CLI's session clipboard port.
#[test]
fn cli_clipboard_copies_and_pastes_documented_forms_through_session_port() {
    let text = Rc::new(RefCell::new(None));
    let mut session = session(StandIn {
        text: text.clone(),
        failure: None,
    });
    run(
        &mut session,
        "clipboard('copy','Hello World'); str = clipboard('paste'); assert(ischar(str) && strcmp(str,'Hello World'));",
    );
    assert_eq!(text.borrow().as_deref(), Some("Hello World"));
    run(
        &mut session,
        "clipboard('copy',[1 2;3 4]); clipboard('paste'); assert(strcmp(ans,'[1 2;3 4]'));",
    );
    run(
        &mut session,
        "clipboard('copy',\"string scalar\"); assert(strcmp(clipboard('paste'),'string scalar'));",
    );
    // Text placed on the clipboard by another application.
    *text.borrow_mut() = Some("from another application".into());
    run(
        &mut session,
        "assert(strcmp(clipboard('paste'),'from another application'));",
    );
    // A clipboard holding no text pastes as empty characters.
    *text.borrow_mut() = None;
    run(
        &mut session,
        "s = clipboard('paste'); assert(ischar(s) && isempty(s));",
    );
}

#[test]
fn cli_clipboard_reports_unavailable_and_failed_platform_clipboards() {
    let mut unavailable = session(StandIn {
        failure: Some(|| ClipboardBackendError::Unavailable("no display".into())),
        ..StandIn::default()
    });
    run(
        &mut unavailable,
        "caught=false; try; clipboard('paste'); catch err; caught=strcmp(err.identifier,'RunMat:host:ClipboardUnavailable'); end; assert(caught);",
    );
    let mut failed = session(StandIn {
        failure: Some(|| ClipboardBackendError::Failed("busy".into())),
        ..StandIn::default()
    });
    run(
        &mut failed,
        "caught=false; try; clipboard('copy','x'); catch err; caught=strcmp(err.identifier,'RunMat:host:ClipboardFailed'); end; assert(caught);",
    );
}

#[test]
fn cli_clipboard_request_has_no_effect_until_polled() {
    let text = Rc::new(RefCell::new(None));
    let service = CliClipboard::new(StandIn {
        text: text.clone(),
        failure: None,
    });
    drop(
        service.request_clipboard(Rc::new(ClipboardRequest::WriteText {
            text: "dropped".into(),
        })),
    );
    assert!(text.borrow().is_none());
}
