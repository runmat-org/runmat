//! One local selected source producer; no worker or submission permission.
use super::*;
use runmat_runtime::{context::RuntimeContextLocalId, execution::DeferredGraphCapture};

/// Issued only by the invocation's selected admission port. Its immutable
/// Graph and original named result receipt stay paired until the issuing host
/// consumes them. It retains neither a Runtime nor caller mutation authority.
pub struct SelectedScriptWorkspaceCapture {
    context: RuntimeContextLocalId,
    capture: DeferredGraphCapture,
    controls: runmat_execution_artifact::GraphInvocationControls,
}

impl runmat_runtime::execution::SelectedScriptSubmission for SelectedScriptWorkspaceCapture {
    fn check_issuing_context(&self, runtime: &RuntimeContext) -> Result<(), RuntimeError> {
        SelectedScriptWorkspaceCapture::check_issuing_context(self, runtime)
    }

    fn materialize(
        self: Box<Self>,
        runtime: &RuntimeContext,
        target: runmat_execution_artifact::ProgramTarget,
    ) -> Result<
        (
            runmat_execution_artifact::GraphExecutionRequest,
            Rc<dyn runmat_runtime::execution::GraphResultReceipt>,
        ),
        RuntimeError,
    > {
        SelectedScriptWorkspaceCapture::materialize(*self, runtime, target)
    }
}

impl SelectedScriptWorkspaceCapture {
    /// Consume the original snapshot and invocation controls through Graph's
    /// canonical builder. Project-only policy is attached by its existing
    /// selected host owner before assignment. No ambient settings are read.
    pub fn materialize(
        self,
        runtime: &RuntimeContext,
        target: runmat_execution_artifact::ProgramTarget,
    ) -> Result<
        (
            runmat_execution_artifact::GraphExecutionRequest,
            Rc<dyn runmat_runtime::execution::GraphResultReceipt>,
        ),
        RuntimeError,
    > {
        self.check_issuing_context(runtime)?;
        runmat_runtime::context::host_allocation::require_unbounded_workspace(
            Some(runtime),
            "batch",
            "Script materialization requires admitted control storage",
        )?;
        let (_, request, receipt) = crate::program_execution::materialize_graph_capture(
            self.capture,
            runmat_execution::OutputContract {
                requested_outputs: 0,
                owned_work: None,
            },
            target,
            crate::program_execution::GraphInvocationMaterialization::Script(self.controls),
        )
        .map_err(|error| error.into_runtime_error_in_context(Some(runtime)))?;
        receipt
            .check_issuing_context(runtime)
            .map_err(|error| error.into_runtime_error_in_context(Some(runtime)))?;
        runmat_runtime::context::host_allocation::require_unbounded_workspace(
            Some(runtime),
            "batch",
            "Script materialization requires admitted control storage",
        )?;
        Ok((request, receipt))
    }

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
    pub fn freeze_prepared_script_workspace(
        &self,
        runtime: &RuntimeContext,
        selected: &runmat_runtime::builtins::io::repl_fs::run::SelectedRunScriptSource,
        expected_revision: &runmat_execution::Digest,
        inputs: runmat_runtime::execution::value_codec::PreparedBatchScriptWorkspace<'_>,
        inherited: &FunctionRegistry,
        limits: runmat_execution::value::ValueLimits,
    ) -> Result<SelectedScriptWorkspaceCapture, RuntimeError> {
        runmat_runtime::context::host_allocation::require_unbounded_workspace(
            Some(runtime),
            "batch",
            "selected Script freeze requires admitted control storage",
        )?;
        inputs
            .check_issuing_context(runtime)
            .map_err(|error| unavailable(error.to_string()))?;
        let capture = self.host.freeze_prepared_script_workspace(
            runtime,
            selected,
            expected_revision,
            inputs,
            inherited,
            limits,
        )?;
        finish_script_capture(runtime, capture)
    }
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
        finish_script_capture(runtime, capture)
    }
}

fn finish_script_capture(
    runtime: &RuntimeContext,
    capture: DeferredGraphCapture,
) -> Result<SelectedScriptWorkspaceCapture, RuntimeError> {
    crate::call::builtins::check_dynamic_workspace_source_policy(runtime, "batch")?;
    capture
        .receipt
        .check_issuing_context(runtime)
        .map_err(|error| error.into_runtime_error_in_context(Some(runtime)))?;
    if capture.required_schema != runmat_execution::value::GraphRequiredSchema::ScriptWorkspaceV15
        || !matches!(
            &capture.roots,
            runmat_execution::value::GraphInvocationRoots::ScriptWorkspace { .. }
        )
    {
        return Err(unavailable("selected host returned a non-Script capture"));
    }
    // This callback is synchronous and cannot run the source or publish
    // caller effects. Check its actual issuer before observing controls.
    runmat_runtime::context::host_allocation::require_unbounded_workspace(
        Some(runtime),
        "batch",
        "selected Script controls require admitted storage",
    )?;
    let controls = runmat_execution_artifact::GraphInvocationControls {
        environment: runmat_runtime::execution::capture_deferred_environment(runtime)?,
        console: runtime
            .service_ports()
            .host()
            .and_then(|host| host.console_limits()),
    };
    controls
        .validate()
        .map_err(|error| unavailable(error.to_string()))?;
    Ok(SelectedScriptWorkspaceCapture {
        context: runtime.local_identity(),
        capture,
        controls,
    })
}

pub(super) fn unavailable(message: impl Into<String>) -> RuntimeError {
    runmat_runtime::build_runtime_error(message.into())
        .with_identifier("RunMat:batch:ScriptCaptureUnavailable")
        .build()
}
