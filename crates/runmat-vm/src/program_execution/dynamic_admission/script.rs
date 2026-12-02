//! One local selected source producer; no worker or submission permission.
use super::*;
use runmat_execution_artifact::{GraphExecutionRequest, GraphInvocationControls, ProgramTarget};
use runmat_runtime::{
    context::RuntimeContextLocalId,
    execution::{
        CapturedScriptInvocation, DeferredGraphCapture, GraphResultReceipt,
        SelectedScriptSubmission,
    },
};

/// Issued only by the invocation's selected admission port. Its immutable
/// Graph and original named result receipt stay paired until the issuing host
/// consumes them. It retains neither a Runtime nor caller mutation authority.
pub struct SelectedScriptWorkspaceCapture {
    context: RuntimeContextLocalId,
    capture: DeferredGraphCapture,
    controls: GraphInvocationControls,
}

impl SelectedScriptSubmission for SelectedScriptWorkspaceCapture {
    fn check_issuing_context(&self, runtime: &RuntimeContext) -> Result<(), RuntimeError> {
        SelectedScriptWorkspaceCapture::check_issuing_context(self, runtime)
    }

    fn into_invocation(
        self: Box<Self>,
        runtime: &RuntimeContext,
    ) -> Result<CapturedScriptInvocation, RuntimeError> {
        (*self).consume_invocation(runtime)
    }
}

/// Build the request and result receipt together at the VM/artifact boundary.
/// The selected host supplies its target and keeps project-policy ownership.
pub fn materialize_selected_script_submission(
    submission: Box<dyn SelectedScriptSubmission>,
    runtime: &RuntimeContext,
    target: ProgramTarget,
) -> Result<(GraphExecutionRequest, Rc<dyn GraphResultReceipt>), RuntimeError> {
    let invocation = submission.into_invocation(runtime)?;
    materialize_invocation(runtime, invocation, target)
}

impl SelectedScriptWorkspaceCapture {
    fn consume_invocation(
        self,
        runtime: &RuntimeContext,
    ) -> Result<CapturedScriptInvocation, RuntimeError> {
        self.check_issuing_context(runtime)?;
        runmat_runtime::context::host_allocation::require_unbounded_workspace(
            Some(runtime),
            "batch",
            "Script materialization requires admitted control storage",
        )?;
        Ok(CapturedScriptInvocation {
            graph: self.capture,
            environment: self.controls.environment,
            console: self.controls.console,
            current_folder: self.controls.current_folder,
            pool: self.controls.pool,
        })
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
}

fn materialize_invocation(
    runtime: &RuntimeContext,
    invocation: CapturedScriptInvocation,
    target: ProgramTarget,
) -> Result<(GraphExecutionRequest, Rc<dyn GraphResultReceipt>), RuntimeError> {
    invocation
        .graph
        .receipt
        .check_issuing_context(runtime)
        .map_err(|error| error.into_runtime_error_in_context(Some(runtime)))?;
    runmat_runtime::context::host_allocation::require_unbounded_workspace(
        Some(runtime),
        "batch",
        "Script materialization requires admitted control storage",
    )?;
    let (_, request, receipt) = crate::program_execution::materialize_graph_capture(
        invocation.graph,
        runmat_execution::OutputContract {
            requested_outputs: 0,
            owned_work: None,
        },
        target,
        crate::program_execution::GraphInvocationMaterialization::Script(GraphInvocationControls {
            environment: invocation.environment,
            console: invocation.console,
            current_folder: invocation.current_folder,
            pool: invocation.pool,
            num_threads: None,
            task_hooks: Vec::new(),
        }),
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

impl DynamicEvalAdmissionPort {
    #[allow(clippy::too_many_arguments)]
    pub fn freeze_prepared_script_workspace(
        &self,
        runtime: &RuntimeContext,
        selected: &runmat_runtime::builtins::io::repl_fs::run::SelectedRunScriptSource,
        expected_revision: &runmat_execution::Digest,
        inputs: runmat_runtime::execution::value_codec::PreparedBatchScriptWorkspace<'_>,
        inherited: &FunctionRegistry,
        sources: crate::ScriptSelectedSources,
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
            sources,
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
    let controls = GraphInvocationControls {
        environment: runmat_runtime::execution::capture_deferred_environment(runtime)?,
        console: runtime
            .service_ports()
            .host()
            .and_then(|host| host.console_limits()),
        current_folder: None,
        pool: None,
        num_threads: None,
        task_hooks: Vec::new(),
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
