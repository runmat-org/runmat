//! One call that returns numbers, computed in a session of its own.

use super::*;
use crate::abi::{DiagnosticSeverity, ExecutionRequest, HostExecutionPolicy, SourceInput};
use crate::design_value::{line_of, DesignCall};
use runmat_execution::cancellation::CancellationSource;
use runmat_runtime::context::computation_only::{Place, RefusedOutsideCode, SCRIPT_NAME};
use runmat_runtime::context::ComputationFiles;
use runmat_value::Value;

/// A calculation another thread can stop and look at.
pub struct RunningComputation {
    pub interrupt: CancellationSource,
    /// The place in the call's files it is at.
    pub place: Place,
}

/// Why a call returned no numbers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ComputeError {
    pub message: String,
    /// The file and line the error is at.
    pub at: Option<(String, usize)>,
    /// The functions the error came through, outermost first.
    pub callstack: Vec<String>,
    /// The first call the session refused because it runs outside code, also when the function
    /// caught that error and failed later.
    pub outside_code: Option<RefusedOutsideCode>,
}

impl ComputeError {
    fn new(message: impl std::fmt::Display) -> Self {
        Self {
            message: message.to_string(),
            at: None,
            callstack: Vec::new(),
            outside_code: None,
        }
    }

    pub(super) fn in_file(message: impl std::fmt::Display, file: &str, line: usize) -> Self {
        Self {
            at: Some((file.to_owned(), line)),
            ..Self::new(message)
        }
    }

    /// The error of a call that never ran.
    fn before_running(error: RunError) -> Self {
        match error {
            RunError::SourceCompile(crate::SourceCompileError { error, source }) => {
                match error.span {
                    Some(span) => Self::in_file(
                        error.message,
                        &source.display_name,
                        line_of(&source.text, span.start),
                    ),
                    None => Self::in_file(error.message, &source.display_name, 1),
                }
            }
            error => Self::new(error),
        }
    }
}

/// The file and line of a rendered frame, `function @ file:line:column`. Evaluated text and the
/// call itself are no files.
fn frame_place(frame: &str) -> Option<(String, usize)> {
    let (_, place) = frame.split_once(" @ ")?;
    let mut parts = place.rsplitn(3, ':');
    let line = parts.nth(1)?.parse().ok()?;
    let file = parts.next()?;
    file.ends_with(".m").then(|| (file.to_owned(), line))
}

impl std::fmt::Display for ComputeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)?;
        self.callstack
            .iter()
            .try_for_each(|frame| write!(f, "\n{frame}"))
    }
}

/// Makes `call` in a new computation-only session that reads `files`
/// ([`RunMatSession::for_computation`]), and returns the elements of its result.
/// `started` gets what another thread needs to stop the session and see where it is.
pub async fn compute_numbers(
    files: ComputationFiles,
    call: &DesignCall,
    started: impl FnOnce(RunningComputation),
) -> std::result::Result<Vec<f64>, ComputeError> {
    let mut answer = std::pin::pin!(compute(files, call, started));
    // Python, MEX functions and native libraries run in processes this driver waits for.
    #[cfg(not(target_arch = "wasm32"))]
    let driver = super::host_driver::host_driver().map_err(ComputeError::new)?;
    let mut own = runmat_runtime::context::computation_only::OwnThreadValues::default();
    // Only while this call has the thread: another session may run between its steps.
    std::future::poll_fn(|cx| {
        #[cfg(not(target_arch = "wasm32"))]
        let _entered = driver.enter();
        let _limited = runmat_types::limit_facts();
        let _own = own.enter();
        answer.as_mut().poll(cx)
    })
    .await
}

async fn compute(
    files: ComputationFiles,
    call: &DesignCall,
    started: impl FnOnce(RunningComputation),
) -> std::result::Result<Vec<f64>, ComputeError> {
    #[cfg(not(target_arch = "wasm32"))]
    let outside_code = files.allows_outside_code();
    let mut session = RunMatSession::for_computation(files).map_err(ComputeError::new)?;
    let place = session.runtime_context.computation_place();
    place.follow(call.given().iter().map(|(file, _)| file.clone()));
    started(RunningComputation {
        interrupt: session.interrupt_handle(),
        place,
    });
    let answer = run(&mut session, call).await;
    #[cfg(not(target_arch = "wasm32"))]
    if outside_code {
        if let Err(error) = session.shutdown_foreign_runtime().await {
            tracing::warn!(%error, "outside code of a computed value did not end in order");
        }
    }
    answer.map_err(|error| ComputeError {
        outside_code: session.runtime_context.refused_outside_code(),
        ..error
    })
}

async fn run(
    session: &mut RunMatSession,
    call: &DesignCall,
) -> std::result::Result<Vec<f64>, ComputeError> {
    let given = super::compile::given_sources::compose(call.given(), session.compat_mode())?;
    session.given_sources = Some(given);
    let request = ExecutionRequest::for_source(
        SourceInput::Text {
            name: SCRIPT_NAME.into(),
            text: call.script(),
        },
        session.compat_mode(),
        HostExecutionPolicy::default(),
        session.workspace_handle(),
    );
    let response = session.execute_request(request).await;
    let rooted = response.result.map_err(ComputeError::before_running)?;
    // Read the result while it is still rooted.
    let outcome = rooted.value();
    if let Some(d) = outcome
        .diagnostics
        .iter()
        .find(|d| d.severity == DiagnosticSeverity::Error)
    {
        return Err(ComputeError {
            message: d.message.clone(),
            // The innermost function in a file: evaluated text has no line to name.
            at: d
                .callstack
                .iter()
                .rev()
                .find_map(|frame| frame_place(frame)),
            callstack: d.callstack.clone(),
            outside_code: None,
        });
    }
    match outcome.flow.durable_workspace_value() {
        Some(Value::Num(v)) => Ok(vec![*v]),
        Some(Value::Bool(b)) => Ok(vec![f64::from(u8::from(*b))]),
        Some(Value::Tensor(t)) => Ok(t.materialize_f64()),
        Some(other) => Err(ComputeError::new(format!(
            "returned {}, not a number",
            crate::matlab_class_name(other)
        ))),
        None => Err(ComputeError::new("returned no value")),
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[path = "compute_tests.rs"]
mod tests;
