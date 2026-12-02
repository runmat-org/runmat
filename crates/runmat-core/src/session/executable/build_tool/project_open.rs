//! Bind the original captured BuildFile to the native session's Project
//! lifetime. Startup runs in the existing foreground script owner.

use super::{
    check_task_admission, ensure_invocation_allowed, require_task_admission_workspace,
    BuildProjectAssociation, BuildToolAction, BuildToolOutcome, InvocationControl, RunError,
    RunMatSession, RuntimeContext, SelectedBuildFile, SelectedBuildFileSource, SelectedBuildPlan,
};
use crate::abi::{CapturedPathSource, ExecutionRequest, HostExecutionPolicy, SourceInput};
use runmat_filesystem::{CapturedReadScope, FsPathNamespace};
use runmat_runtime::context::{MatlabProjectOpenLease, SelectedMatlabProject};
use std::path::Path;

impl RunMatSession {
    /// Selected native host entry. Open the admitted project before authoring,
    /// then keep the successful opening with this session. This is not the
    /// default stock CLI or the explicitly closed inspection.
    #[doc(hidden)]
    pub async fn execute_captured_build_tool_with_project_open(
        &mut self,
        selected: SelectedBuildFileSource,
        action: BuildToolAction,
        control: &InvocationControl,
    ) -> Result<BuildToolOutcome, RunError> {
        self.require_build_tool_foreground(control)?;
        let external = control.cancellation();
        let admission = self.admit_execution(external.as_ref());
        let runtime = self
            .runtime_context
            .clone()
            .with_cancellation_token(admission.token());
        if selected.session != runtime.local_identity() {
            return Err(project_error(
                "the opening requires the original BuildFile session",
            ));
        }
        if action.is_run() {
            let root = selected
                .path()
                .parent()
                .ok_or_else(|| project_error("BuildFile has no task root"))?;
            self.require_project_execution_directory(&selected.filesystem, root, &runtime)
                .await?;
        }
        // Validate the exact BuildFile compiler product before any startup
        // effects. Authoring, not compilation, is the later user-code step.
        let file = self
            .compile_selected_build_file_source(selected, control)
            .await?;
        let filesystem = file
            .read_scope()
            .ok_or_else(|| project_error("BuildFile has no captured filesystem"))?;
        let project = file
            .project_association()
            .ok_or_else(|| project_error("BuildFile has no project observation"))?;
        let open = self
            .prepare_build_project_open(project, filesystem, &runtime, control)
            .await?;
        if let Some(open) = open {
            self.native_build_project = Some(open);
        }
        self.execute_selected_build_tool(
            &file,
            action,
            None,
            runmat_types::verbosity::Verbosity::default(),
            control,
            &runtime,
        )
        .await
    }

    /// Selected Plan.run owner. Only a Project opened for this specific run
    /// retires at its completion, error, cancellation or drop.
    #[doc(hidden)]
    pub async fn run_selected_build_plan_with_project_open(
        &mut self,
        file: &SelectedBuildFile,
        plan: &SelectedBuildPlan,
        requested: &[&str],
        control: &InvocationControl,
    ) -> Result<(), RunError> {
        self.require_build_tool_foreground(control)?;
        let external = control.cancellation();
        let admission = self.admit_execution(external.as_ref());
        let runtime = self
            .execution_runtime_context(file.executable().revision().program_revision.clone())
            .with_cancellation_token(admission.token());
        if !plan.is_issued_in(&runtime) || !plan.matches_captured_file(file) {
            return Err(project_error(
                "Plan.run requires the original selected BuildFile",
            ));
        }
        plan.ordered_tasks(requested)
            .map_err(|error| project_error(error.to_string()))?;
        let filesystem = file
            .read_scope()
            .ok_or_else(|| project_error("BuildFile has no captured filesystem"))?;
        let root = plan
            .root_folder()
            .ok_or_else(|| project_error("BuildFile has no task root"))?;
        self.require_project_execution_directory(filesystem, root, &runtime)
            .await?;
        let project = file
            .project_association()
            .ok_or_else(|| project_error("BuildFile has no project observation"))?;
        let _opened_for_run = self
            .prepare_build_project_open(project, filesystem, &runtime, control)
            .await?;
        self.run_selected_build_plan(file, plan, requested, control)
            .await
    }

    /// Borrow the native opening under its original session. A returned
    /// observation never keeps the Project open.
    #[doc(hidden)]
    pub fn selected_native_build_project(&self) -> Option<SelectedMatlabProject> {
        self.native_build_project.as_ref().and_then(|lease| {
            lease.selection().read(&self.runtime_context).ok()?;
            Some(lease.selection().clone())
        })
    }

    /// Retire a native opening of the supported shutdown-free Project kind.
    #[doc(hidden)]
    pub fn close_selected_native_build_project(&mut self) -> Result<(), RunError> {
        self.require_build_tool_foreground(&InvocationControl::default())?;
        drop(self.native_build_project.take());
        Ok(())
    }

    async fn require_project_execution_directory(
        &self,
        filesystem: &CapturedReadScope,
        root: &Path,
        runtime: &RuntimeContext,
    ) -> Result<(), RunError> {
        runtime
            .cpu_cooperation()
            .await_cancellable(runtime.scope(filesystem.isolated_execution_at(root)))
            .await
            .map_err(|error| RunError::Runtime(error.into_runtime_error()))?
            .map_err(|error| project_error(error.to_string()))?;
        Ok(())
    }

    async fn prepare_build_project_open(
        &mut self,
        association: &BuildProjectAssociation,
        filesystem: &CapturedReadScope,
        runtime: &RuntimeContext,
        control: &InvocationControl,
    ) -> Result<Option<MatlabProjectOpenLease>, RunError> {
        ensure_invocation_allowed(control, runtime)?;
        check_task_admission(runtime)?;
        require_task_admission_workspace(runtime)?;
        let capture = match association {
            BuildProjectAssociation::Absent => return Ok(None),
            BuildProjectAssociation::Present(capture) => capture,
            BuildProjectAssociation::Unavailable(error) => {
                return Err(project_error(format!(
                    "no verified BuildFile project: {}",
                    error.cause()
                )));
            }
        };
        // This operation does not acquire authority from a path argument.
        // The original locator and native selection must still be installed.
        let scope = filesystem
            .run(runtime.scope(async {
                filesystem.check_active_read()?;
                if runmat_filesystem::current_provider().path_namespace()
                    != FsPathNamespace::NativeOs
                {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::PermissionDenied,
                        "native Project opening requires native path authority",
                    ));
                }
                Ok(())
            }))
            .await;
        scope
            .and_then(std::convert::identity)
            .map_err(|error| project_error(error.to_string()))?;
        if let Some(opened) = &self.native_build_project {
            if !opened.is_capture(capture) {
                return Err(project_error(
                    "cannot replace a different retained open Project",
                ));
            }
            opened.selection().read(runtime)?;
            return Ok(None);
        }
        let inputs = capture.admit_local_open(runtime)?;
        let mut requests = Vec::with_capacity(inputs.len());
        let options = runmat_parser::ParserOptions::new(self.compat_mode);
        for input in inputs {
            ensure_invocation_allowed(control, runtime)?;
            let text = std::str::from_utf8(input.source())
                .map_err(|error| project_error(error.to_string()))?;
            let parsed = runmat_parser::parse_with_options(text, options)
                .map_err(|error| project_error(error.to_string()))?;
            // No interpretation of function files or class definitions as
            // successful startup scripts.
            if !parsed.body.first().is_some_and(|stmt| {
                !matches!(
                    stmt,
                    runmat_parser::Stmt::Function { .. } | runmat_parser::Stmt::ClassDef { .. }
                )
            }) {
                return Err(project_error(
                    "project startup requires an executable .m script",
                ));
            }
            let path = capture.root().join(input.path());
            let path = path
                .to_str()
                .ok_or_else(|| project_error("project startup path is not UTF-8"))?;
            let input = SourceInput::CapturedPath(CapturedPathSource::new(
                path.to_owned(),
                path.to_owned(),
                text.to_owned(),
            ));
            let mut request = ExecutionRequest::for_source(
                input,
                self.compat_mode,
                HostExecutionPolicy {
                    top_level_await: self.top_level_await_enabled,
                    dynamic_eval: self.dynamic_eval_enabled,
                },
                self.workspace_handle(),
            );
            request.requested_outputs = runmat_hir::RequestedOutputCount::Zero;
            requests.push(request);
        }

        // One invocation-local project CWD, using the original provider's
        // policy. Startup has the normal session base workspace, never an
        // ambient process set_current_dir or a throwaway interpreter.
        let startup_scope = runtime
            .cpu_cooperation()
            .await_cancellable(runtime.scope(filesystem.isolated_execution_at(capture.root())))
            .await
            .map_err(|error| RunError::Runtime(error.into_runtime_error()))?
            .map_err(|error| project_error(error.to_string()))?;
        startup_scope
            .run(async {
                for request in requests {
                    ensure_invocation_allowed(control, runtime)?;
                    check_task_admission(runtime)?;
                    let outcome = self
                        .execute_captured_project_startup(request)
                        .await
                        .result?;
                    if outcome.suspension.is_some() {
                        return Err(project_error("project startup did not finish"));
                    }
                }
                Ok::<_, RunError>(())
            })
            .await
            .map_err(|error| project_error(error.to_string()))??;
        ensure_invocation_allowed(control, runtime)?;
        check_task_admission(runtime)?;
        Ok(Some(capture.publish_local_open_after_startup(runtime)?))
    }
}

fn project_error(message: impl Into<String>) -> RunError {
    RunError::Runtime(
        runmat_runtime::build_runtime_error(message)
            .with_identifier("RunMat:buildplan:ProjectUnavailable")
            .with_gpu_gather_retry(runmat_runtime::GpuGatherRetry::Never)
            .build(),
    )
}
