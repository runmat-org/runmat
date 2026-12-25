//! One call that returns numbers, computed in a session of its own.

use super::*;
use crate::abi::{DiagnosticSeverity, ExecutionRequest, HostExecutionPolicy, SourceInput};
use runmat_execution::cancellation::CancellationSource;
use runmat_runtime::context::computation_only::{Place, RefusedOutsideCode, SCRIPT_NAME};
use runmat_runtime::context::ComputationFiles;
use runmat_value::Value;

/// A calculation another thread can stop and look at.
pub struct RunningComputation {
    pub interrupt: CancellationSource,
    /// The byte of the script it is at.
    pub place: Place,
}

/// Why a call returned no numbers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ComputeError {
    pub message: String,
    /// The byte of the script the error is at.
    pub at: Option<usize>,
    /// The functions the error came through, outermost first.
    pub callstack: Vec<String>,
    /// The first call the session refused because it runs outside code, also when the script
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

    /// The error of a script that never ran.
    fn before_running(error: RunError) -> Self {
        let (message, at) = match &error {
            RunError::Syntax(error) => (error.message.clone(), Some(error.position)),
            RunError::Semantic(error) => (error.message.clone(), error.span.map(|s| s.start)),
            // A span in another source is no place in this script.
            RunError::Compile(error) if error.source.is_none() => {
                (error.message.clone(), error.span.map(|s| s.start))
            }
            _ => return Self::new(error),
        };
        // Without a place the whole text of the error is the most that can be said.
        match at {
            Some(_) => Self {
                message,
                at,
                callstack: Vec::new(),
                outside_code: None,
            },
            None => Self::new(error),
        }
    }
}

impl std::fmt::Display for ComputeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)?;
        self.callstack
            .iter()
            .try_for_each(|frame| write!(f, "\n{frame}"))
    }
}

/// Runs `script` in a new computation-only session that reads `files`
/// ([`RunMatSession::for_computation`]), and returns the elements of its last expression.
/// `started` gets what another thread needs to stop the session and see where it is.
pub async fn compute_numbers(
    files: ComputationFiles,
    script: String,
    started: impl FnOnce(RunningComputation),
) -> std::result::Result<Vec<f64>, ComputeError> {
    let mut answer = std::pin::pin!(compute(files, script, started));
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
    script: String,
    started: impl FnOnce(RunningComputation),
) -> std::result::Result<Vec<f64>, ComputeError> {
    #[cfg(not(target_arch = "wasm32"))]
    let outside_code = files.allows_outside_code();
    let mut session = RunMatSession::for_computation(files).map_err(ComputeError::new)?;
    started(RunningComputation {
        interrupt: session.interrupt_handle(),
        place: session.runtime_context.computation_place(),
    });
    let answer = run(&mut session, script).await;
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
    script: String,
) -> std::result::Result<Vec<f64>, ComputeError> {
    let request = ExecutionRequest::for_source(
        SourceInput::Text {
            name: SCRIPT_NAME.into(),
            text: script,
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
            at: d.span.map(|span| span.start),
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
