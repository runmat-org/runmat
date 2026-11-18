//! One local selected source producer; no worker or submission permission.
use super::*;
use runmat_runtime::{context::RuntimeContextLocalId, execution::DeferredGraphCapture};

/// Issued only by the invocation's selected admission port. Its immutable
/// Graph and original named result receipt stay paired until the issuing host
/// consumes them. It retains neither a Runtime nor caller mutation authority.
pub struct SelectedScriptWorkspaceCapture {
    context: RuntimeContextLocalId,
    capture: DeferredGraphCapture,
}

impl SelectedScriptWorkspaceCapture {
    pub fn check_issuing_context(&self, runtime: &RuntimeContext) -> Result<(), RuntimeError> {
        if self.context != runtime.local_identity() {
            return Err(
                runmat_runtime::execution::ExecutionServiceError::ForeignScope
                    .into_runtime_error_in_context(Some(runtime)),
            );
        }
        self.capture
            .receipt
            .check_issuing_context(runtime)
            .map_err(|error| error.into_runtime_error_in_context(Some(runtime)))
    }

    /// Release the existing paired capture only to its original host context.
    /// This grants no scheduler placement or worker capability and performs no
    /// serialization, source lookup, workspace mutation or execution.
    pub fn into_graph_capture(
        self,
        runtime: &RuntimeContext,
    ) -> Result<DeferredGraphCapture, RuntimeError> {
        self.check_issuing_context(runtime)?;
        runmat_runtime::context::host_allocation::require_unbounded_workspace(
            Some(runtime),
            "batch",
            "selected Script capture transfer requires admitted control storage",
        )?;
        Ok(self.capture)
    }
}

impl DynamicEvalAdmissionPort {
    /// Borrow the original source witness, retained snapshot and inherited
    /// registry from this invocation. The host must preserve their exact
    /// provenance; it cannot reselect a file or read a later caller workspace.
    pub fn freeze_selected_script_workspace(
        &self,
        runtime: &RuntimeContext,
        selected: &runmat_runtime::builtins::io::repl_fs::run::SelectedRunScriptSource,
        expected_revision: &runmat_execution::Digest,
        view: &runmat_runtime::workspace::CapturedWorkspaceReadView,
        inherited: &FunctionRegistry,
        limits: runmat_execution::value::ValueLimits,
    ) -> Result<SelectedScriptWorkspaceCapture, RuntimeError> {
        runmat_runtime::context::host_allocation::require_unbounded_workspace(
            Some(runtime),
            "batch",
            "selected Script freeze requires admitted control storage",
        )?;
        let capture = self.host.freeze_selected_script_workspace(
            runtime,
            selected,
            expected_revision,
            view,
            inherited,
            limits,
        )?;
        capture
            .receipt
            .check_issuing_context(runtime)
            .map_err(|error| error.into_runtime_error_in_context(Some(runtime)))?;
        if capture.required_schema
            != runmat_execution::value::GraphRequiredSchema::ScriptWorkspaceV15
            || !matches!(
                &capture.roots,
                runmat_execution::value::GraphInvocationRoots::ScriptWorkspace { .. }
            )
        {
            return Err(unavailable("selected host returned a non-Script capture"));
        }
        Ok(SelectedScriptWorkspaceCapture {
            context: runtime.local_identity(),
            capture,
        })
    }
}

pub(super) fn unavailable(message: impl Into<String>) -> RuntimeError {
    runmat_runtime::build_runtime_error(message.into())
        .with_identifier("RunMat:batch:ScriptCaptureUnavailable")
        .build()
}
