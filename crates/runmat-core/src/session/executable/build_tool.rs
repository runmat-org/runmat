//! Gated host admission of live task handles using ordinary executable setup.

#[cfg(not(target_arch = "wasm32"))]
mod project_open;

use std::path::Path;
#[cfg(not(target_arch = "wasm32"))]
use std::path::PathBuf;

#[cfg(not(target_arch = "wasm32"))]
use runmat_runtime::context::MatlabProjectInspectionLease;
use runmat_runtime::context::RuntimeContext;
use runmat_runtime::execution::RootedValue;
#[cfg(not(target_arch = "wasm32"))]
use runmat_runtime::RuntimeError;
#[cfg(not(target_arch = "wasm32"))]
use runmat_value::Value;

use crate::build_tool::{
    check_task_admission, probe_build_project, require_task_admission_workspace,
    AdmittedBuildTaskFunctions, BuildProjectAssociation, SelectedBuildFile, SelectedBuildPlan,
    SerialBuildReporting,
};
#[cfg(not(target_arch = "wasm32"))]
use crate::build_tool::{
    BuildToolAction, BuildToolCommand, BuildToolListedTask, BuildToolOutcome,
    SelectedBuildFileSource,
};
use crate::{ExecutableSource, InvocationControl, RunError, RunMatSession};

use super::{ensure_invocation_allowed, runtime_error};

impl RunMatSession {
    /// Execute an already-resolved foreground BuildTool command in this
    /// session's installed project. The caller owns name resolution; parsed
    /// words alone must not bypass a shadowing variable or function. An
    /// explicit path uses this session's provider and project source policy.
    /// This entry does not open or switch projects.
    #[cfg(not(target_arch = "wasm32"))]
    #[doc(hidden)]
    pub async fn execute_foreground_build_tool_command(
        &mut self,
        command: BuildToolCommand,
        control: &InvocationControl,
    ) -> Result<BuildToolOutcome, RunError> {
        self.require_build_tool_foreground(control)?;
        let external = control.cancellation();
        let _admission = self.admit_execution(external.as_ref());
        let selected = self
            .select_build_file_source(command.build_file.as_deref().map(Path::new), control)
            .await?;
        self.execute_captured_build_tool_with_verbosity(
            selected,
            command.action,
            None,
            command.options.verbosity.unwrap_or_default(),
            control,
        )
        .await
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn require_build_tool_foreground(&self, control: &InvocationControl) -> Result<(), RunError> {
        if self.is_executing
            || !self.program_service.can_select_foreground_build_file()
            || runmat_runtime::context::legacy::active_local_identity()
                .is_some_and(|caller| caller != self.runtime_context.local_identity())
        {
            return Err(build_file_error(
                "BuildTool requires the original idle foreground session",
            ));
        }
        ensure_invocation_allowed(control, &self.runtime_context)
    }

    /// Execute a foreground command after the host has selected immutable
    /// BuildFile bytes and installed the appropriate project configuration.
    /// This borrows the session; it is not a reentrant call into a running VM.
    #[cfg(not(target_arch = "wasm32"))]
    #[doc(hidden)]
    pub async fn execute_captured_build_tool(
        &mut self,
        selected: SelectedBuildFileSource,
        action: BuildToolAction,
        control: &InvocationControl,
    ) -> Result<BuildToolOutcome, RunError> {
        self.execute_captured_build_tool_with_project_inspection(selected, action, None, control)
            .await
    }

    /// Bind the explicit native marker before resolving packages or running
    /// the BuildFile. This checks only its original capture.
    #[cfg(not(target_arch = "wasm32"))]
    #[doc(hidden)]
    pub async fn inspect_captured_build_tool_project(
        &mut self,
        selected: &SelectedBuildFileSource,
        marker: &Path,
        control: &InvocationControl,
    ) -> Result<MatlabProjectInspectionLease, RunError> {
        self.require_build_tool_foreground(control)?;
        let external = control.cancellation();
        let admission = self.admit_execution(external.as_ref());
        let runtime = self
            .runtime_context
            .clone()
            .with_cancellation_token(admission.token());
        if selected.session != runtime.local_identity() {
            return Err(build_file_error(
                "selected BuildFile belongs to another session",
            ));
        }
        require_task_admission_workspace(&runtime)?;
        check_task_admission(&runtime)?;
        // Reject a revoked or substituted original read selection. This
        // check neither opens the supplied marker nor touches process CWD.
        selected
            .filesystem
            .run(runtime.scope(async {
                selected.filesystem.check_active_read()?;
                if runmat_filesystem::current_provider().path_namespace()
                    != runmat_filesystem::FsPathNamespace::NativeOs
                {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::PermissionDenied,
                        "explicit MATLAB project inspection requires native path authority",
                    ));
                }
                Ok::<(), std::io::Error>(())
            }))
            .await
            .and_then(std::convert::identity)
            .map_err(|error| build_file_error(error.to_string()))?;
        ensure_invocation_allowed(control, &runtime)?;
        match selected.project_association() {
            BuildProjectAssociation::Present(project) => {
                Ok(project.bind_explicit_local_inspection(&runtime, marker)?)
            }
            BuildProjectAssociation::Absent => Err(build_file_error(
                "the selected BuildFile has no MATLAB project descriptor",
            )),
            BuildProjectAssociation::Unavailable(error) => Err(build_file_error(format!(
                "cannot inspect the selected BuildFile project: {}",
                error.cause()
            ))),
        }
    }

    /// Run the originally captured BuildFile with the optional exact local
    /// inspection. Keep its lease through authoring and task execution.
    #[cfg(not(target_arch = "wasm32"))]
    #[doc(hidden)]
    pub async fn execute_captured_build_tool_with_project_inspection(
        &mut self,
        selected: SelectedBuildFileSource,
        action: BuildToolAction,
        inspection: Option<MatlabProjectInspectionLease>,
        control: &InvocationControl,
    ) -> Result<BuildToolOutcome, RunError> {
        self.execute_captured_build_tool_with_verbosity(
            selected,
            action,
            inspection,
            runmat_types::verbosity::Verbosity::default(),
            control,
        )
        .await
    }

    /// Run or list a captured BuildFile as the `buildtool` command does, and
    /// report task progress at `verbosity` (`-verbosity` in the command form).
    #[cfg(not(target_arch = "wasm32"))]
    #[doc(hidden)]
    pub async fn execute_captured_build_tool_with_verbosity(
        &mut self,
        selected: SelectedBuildFileSource,
        action: BuildToolAction,
        inspection: Option<MatlabProjectInspectionLease>,
        verbosity: runmat_types::verbosity::Verbosity,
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
            return Err(build_file_error(
                "selected BuildFile belongs to another session",
            ));
        }
        require_task_admission_workspace(&runtime)?;
        check_task_admission(&runtime)?;
        if let Some(inspection) = &inspection {
            let BuildProjectAssociation::Present(project) = selected.project_association() else {
                return Err(build_file_error(
                    "the selected BuildFile lost its project capture",
                ));
            };
            if !project
                .select(&runtime)?
                .is_some_and(|project| inspection.owns(project))
            {
                return Err(build_file_error(
                    "project inspection belongs to a different BuildFile capture",
                ));
            }
        }
        if action.is_run() {
            // The authoring function is executable user code. Refuse a
            // missing task root or unavailable isolation before invoking it;
            // the runner still derives a fresh directory for every task.
            let root = selected
                .path
                .parent()
                .ok_or_else(|| build_file_error("selected BuildFile has no task root"))?;
            runtime
                .cpu_cooperation()
                .await_cancellable(runtime.scope(selected.filesystem.isolated_execution_at(root)))
                .await
                .map_err(|error| RunError::Runtime(error.into_runtime_error()))?
                .map_err(|error| build_file_error(error.to_string()))?;
        }
        let file = self
            .compile_selected_build_file_source(selected, control)
            .await?;
        self.execute_selected_build_tool(
            &file,
            action,
            inspection.as_ref(),
            verbosity,
            control,
            &runtime,
        )
        .await
    }

    /// Author and run one already-admitted BuildFile from the original scope.
    /// Both the ordinary command and the selected Project opening use it.
    #[cfg(not(target_arch = "wasm32"))]
    async fn execute_selected_build_tool(
        &mut self,
        file: &SelectedBuildFile,
        action: BuildToolAction,
        inspection: Option<&MatlabProjectInspectionLease>,
        verbosity: runmat_types::verbosity::Verbosity,
        control: &InvocationControl,
        runtime: &RuntimeContext,
    ) -> Result<BuildToolOutcome, RunError> {
        let plan = self.author_selected_build_file(file, control).await?;
        if let Some(inspection) = inspection {
            let association = plan
                .select_captured_project(runtime)?
                .filter(|project| inspection.owns(project))
                .ok_or_else(|| build_file_error("the authored Plan lost its selected project"))?;
            association.read(runtime)?;
        }
        let list_all = matches!(action, BuildToolAction::ListAll);
        match action {
            BuildToolAction::List | BuildToolAction::ListAll => {
                let mut tasks = Vec::new();
                for task in plan.listed_tasks(list_all) {
                    ensure_invocation_allowed(control, runtime)?;
                    check_task_admission(runtime)?;
                    tasks.push(BuildToolListedTask {
                        name: task.name.to_owned(),
                        description: task.description.to_owned(),
                        group_member: task.group_member,
                    });
                }
                ensure_invocation_allowed(control, runtime)?;
                check_task_admission(runtime)?;
                Ok(BuildToolOutcome::Listed(tasks))
            }
            BuildToolAction::Run(task_names) => {
                let requested = task_names.iter().map(String::as_str).collect::<Vec<_>>();
                self.run_selected_build_plan_command(
                    file,
                    &plan,
                    &requested,
                    &[],
                    CommandReporting::new(false, verbosity),
                    control,
                )
                .await?;
                Ok(BuildToolOutcome::Ran)
            }
            BuildToolAction::RunWithSkip { task_names, skip } => {
                let requested = task_names.iter().map(String::as_str).collect::<Vec<_>>();
                self.run_selected_build_plan_command(
                    file,
                    &plan,
                    &requested,
                    &skip,
                    CommandReporting::new(false, verbosity),
                    control,
                )
                .await?;
                Ok(BuildToolOutcome::Ran)
            }
            BuildToolAction::RunContinuing { task_names, skip } => {
                let requested = task_names.iter().map(String::as_str).collect::<Vec<_>>();
                self.run_selected_build_plan_command(
                    file,
                    &plan,
                    &requested,
                    &skip,
                    CommandReporting::new(true, verbosity),
                    control,
                )
                .await?;
                Ok(BuildToolOutcome::Ran)
            }
            BuildToolAction::Init => Err(build_file_error(
                "-init creates a build file and does not run a selected one",
            )),
        }
    }

    /// Capture an explicit .m file or a directory's buildfile.m. If no path is
    /// supplied, capture the nearest buildfile.m through the selected CWD.
    /// The native host may now install its frozen package graph for this path
    /// before compilation, without reopening the primary source.
    #[cfg(not(target_arch = "wasm32"))]
    #[doc(hidden)]
    pub async fn select_build_file_source(
        &mut self,
        explicit: Option<&Path>,
        control: &InvocationControl,
    ) -> Result<SelectedBuildFileSource, RunError> {
        ensure_invocation_allowed(control, &self.runtime_context)?;
        let external = control.cancellation();
        let admission = self.admit_execution(external.as_ref());
        let runtime = self
            .runtime_context
            .clone()
            .with_cancellation_token(admission.token());
        let selected = BuildToolReadSelection::capture(&runtime, explicit)?
            .read(&runtime)
            .await?;
        ensure_invocation_allowed(control, &runtime)?;
        Ok(selected)
    }

    /// Compile the primary bytes captured by the original session and provider.
    #[cfg(not(target_arch = "wasm32"))]
    #[doc(hidden)]
    pub async fn compile_selected_build_file_source(
        &mut self,
        selected: SelectedBuildFileSource,
        control: &InvocationControl,
    ) -> Result<SelectedBuildFile, RunError> {
        ensure_invocation_allowed(control, &self.runtime_context)?;
        let SelectedBuildFileSource {
            path,
            text,
            filesystem,
            project,
            session,
        } = selected;
        if session != self.runtime_context.local_identity() {
            return Err(build_file_error(
                "selected BuildFile belongs to another session",
            ));
        }
        let external = control.cancellation();
        let admission = self.admit_execution(external.as_ref());
        let runtime = self
            .runtime_context
            .clone()
            .with_cancellation_token(admission.token());
        require_task_admission_workspace(&runtime)?;
        runtime
            .cpu_cooperation()
            .await_cancellable(runtime.scope(filesystem.run(async {
                check_task_admission(&runtime)?;
                self.ensure_user_path_hydrated().await?;
                self.compile_captured_build_file(
                    &path,
                    Some((text, project)),
                    &filesystem,
                    control,
                    &runtime,
                )
                .await
            })))
            .await
            .map_err(|error| RunError::Runtime(error.into_runtime_error()))?
            .map_err(|error| build_file_error(error.to_string()))?
    }

    /// Evaluate the exact BuildFile primary with no inputs and admit the Plan
    /// it returns. This host entrypoint selects the interpreter and keeps the
    /// original filesystem read policy; it does not discover or run tasks.
    #[cfg(not(target_arch = "wasm32"))]
    #[doc(hidden)]
    pub async fn author_selected_build_file(
        &mut self,
        file: &SelectedBuildFile,
        control: &InvocationControl,
    ) -> Result<SelectedBuildPlan, RunError> {
        self.finish_selected_build_file(
            file,
            control,
            false,
            super::super::program::BuildFileGuard::finish,
        )
        .await
    }

    /// Load one editable Plan in the original native session. The default
    /// path is the current directory itself; it never searches ancestors.
    /// A descriptor alone never authorizes opening a project or its scripts.
    #[cfg(not(target_arch = "wasm32"))]
    #[doc(hidden)]
    pub async fn load_selected_build_plan_value(
        &mut self,
        file_or_folder: Option<&Path>,
        control: &InvocationControl,
    ) -> Result<RootedValue, RunError> {
        self.require_build_tool_foreground(control)?;
        let selected = self
            .select_build_file_source(
                Some(file_or_folder.unwrap_or_else(|| Path::new("."))),
                control,
            )
            .await?;
        require_loaded_plan_project(&selected.project, &self.runtime_context)?;
        let file = self
            .compile_selected_build_file_source(selected, control)
            .await?;
        self.finish_selected_build_file(
            &file,
            control,
            true,
            super::super::program::BuildFileGuard::finish_loaded,
        )
        .await
    }

    /// Observe the exact loaded value in a later invocation. Revalidate the
    /// current value's edits, then invoke the retained graph without another
    /// path lookup or BuildFile authoring.
    #[cfg(not(target_arch = "wasm32"))]
    #[doc(hidden)]
    pub async fn observe_loaded_build_plan(
        &mut self,
        value: &Value,
        requested: &[&str],
        skip: &[String],
        control: &InvocationControl,
    ) -> Result<crate::build_tool::BuildPlanRunReceipt, RunError> {
        self.require_build_tool_foreground(control)?;
        let external = control.cancellation();
        let admission = self.admit_execution(external.as_ref());
        let runtime = self
            .runtime_context
            .clone()
            .with_cancellation_token(admission.token());
        let (file, graph) = self
            .program_service
            .resolve_loaded_build_plan(&runtime, value)?
            .ok_or_else(|| build_file_error("the Plan does not retain an admitted BuildFile"))?;
        require_loaded_plan_project(
            file.project_association()
                .ok_or_else(|| build_file_error("loaded Plan lost its project observation"))?,
            &runtime,
        )?;
        self.observe_selected_build_plan(&file, &graph, requested, skip, control)
            .await
    }

    #[cfg(not(target_arch = "wasm32"))]
    async fn finish_selected_build_file<T>(
        &mut self,
        file: &SelectedBuildFile,
        control: &InvocationControl,
        use_build_file_directory: bool,
        publish: impl FnOnce(
            super::super::program::BuildFileGuard,
            &RuntimeContext,
            &Value,
        ) -> Result<T, RuntimeError>,
    ) -> Result<T, RunError> {
        ensure_invocation_allowed(control, &self.runtime_context)?;
        let external = control.cancellation();
        let admission = self.admit_execution(external.as_ref());
        let unit = file.executable();
        let runtime = self
            .execution_runtime_context(unit.revision().program_revision.clone())
            .with_cancellation_token(admission.token());
        check_task_admission(&runtime)?;
        require_task_admission_workspace(&runtime)?;
        let filesystem = file
            .read_scope()
            .ok_or_else(|| build_file_error("selected BuildFile has no captured filesystem"))?;
        let root = file
            .captured_path()
            .and_then(Path::parent)
            .ok_or_else(|| build_file_error("selected BuildFile has no captured directory"))?;
        let scope = self.program_service.select_build_file(file)?;
        let invocation = crate::ProcedureInvocation {
            target: crate::ProcedureTarget::SemanticFunction(file.primary().function),
            arguments: Vec::new().into(),
            requested_outputs: 1,
        };
        // Plan.load authors in the BuildFile folder; earlier BuildTool
        // callers retain their selected CWD when one is already admitted.
        let invoke = self.invoke_executable(unit, invocation, control);
        let output = runtime
            .cpu_cooperation()
            .await_cancellable(async {
                if use_build_file_directory {
                    filesystem
                        .run_with_selected_read_directory(root, invoke)
                        .await
                } else {
                    filesystem.run_with_default_directory(root, invoke).await
                }
            })
            .await
            .map_err(|error| {
                RunError::Runtime(error.into_runtime_error_in_context(Some(&runtime)))
            })?
            .map_err(|error| build_file_error(error.to_string()))??;
        ensure_invocation_allowed(control, &runtime)?;
        let [plan] = output.as_slice() else {
            return Err(build_file_error("BuildFile must return one Plan value"));
        };
        Ok(publish(scope, &runtime, plan)?)
    }

    /// Compile an explicit build file through the selected filesystem.
    /// The caller chooses the file; this method never searches parent
    /// folders or the language path. Its primary function does not run.
    pub async fn capture_build_file(
        &mut self,
        path: &Path,
        control: &InvocationControl,
    ) -> Result<SelectedBuildFile, RunError> {
        ensure_invocation_allowed(control, &self.runtime_context)?;
        if !path
            .extension()
            .and_then(std::ffi::OsStr::to_str)
            .is_some_and(|extension| extension.eq_ignore_ascii_case("m"))
        {
            return Err(build_file_error("select an explicit .m build file"));
        }
        let external = control.cancellation();
        let admission = self.admit_execution(external.as_ref());
        let runtime = self
            .runtime_context
            .clone()
            .with_cancellation_token(admission.token());
        {
            let _scope = runtime.enter();
            check_task_admission(&runtime)?;
            require_task_admission_workspace(&runtime)?;
        }
        runtime
            .cpu_cooperation()
            .await_cancellable(runtime.scope(self.ensure_user_path_hydrated()))
            .await
            .map_err(|error| RunError::Runtime(error.into_runtime_error()))??;
        let (filesystem, resolved) = {
            let _scope = runtime.enter();
            check_task_admission(&runtime)?;
            runmat_filesystem::CapturedReadScope::capture_selected(&[path], None)
                .map_err(|error| build_file_error(error.to_string()))?
        };
        let [path] = resolved.as_slice() else {
            return Err(build_file_error(
                "the selected filesystem did not issue one source path",
            ));
        };
        runtime
            .cpu_cooperation()
            .await_cancellable(
                runtime.scope(filesystem.run(self.compile_captured_build_file(
                    path,
                    None,
                    &filesystem,
                    control,
                    &runtime,
                ))),
            )
            .await
            .map_err(|error| RunError::Runtime(error.into_runtime_error()))?
            .map_err(|error| build_file_error(error.to_string()))?
    }

    async fn compile_captured_build_file(
        &mut self,
        path: &Path,
        captured: Option<(String, BuildProjectAssociation)>,
        filesystem: &runmat_filesystem::CapturedReadScope,
        control: &InvocationControl,
        runtime: &RuntimeContext,
    ) -> Result<SelectedBuildFile, RunError> {
        check_task_admission(runtime)?;
        let project = self
            .project_handoff
            .as_ref()
            .map(|handoff| &handoff.project);
        let (path, source, association) = match captured {
            Some((text, association)) => (
                path.to_path_buf(),
                ExecutableSource::from_selected_path_text(path, text, project)
                    .await
                    .map_err(build_file_error)?,
                association,
            ),
            None => {
                let (path, source) = ExecutableSource::capture_selected_path(path, project)
                    .await
                    .map_err(build_file_error)?;
                let association = probe_build_project(&path, filesystem, runtime).await?;
                (path, source, association)
            }
        };
        check_task_admission(runtime)?;
        let executable = self.compile_executable_unit(source, None).await?;
        ensure_invocation_allowed(control, runtime)?;
        check_task_admission(runtime)?;
        let file = SelectedBuildFile::from_executable(executable)
            .map_err(build_file_error)?
            .with_captured_path(path, filesystem.clone(), association);
        ensure_invocation_allowed(control, runtime)?;
        Ok(file)
    }

    /// Run one exact, prerequisite-free callback under the original read-only
    /// capture. The working directory must already be the BuildFile root.
    /// This host primitive does not schedule prerequisites or claim plan
    /// success. The writable host graph entrypoint uses a separate CWD owner.
    #[doc(hidden)]
    pub async fn invoke_selected_build_task_readonly(
        &mut self,
        file: &SelectedBuildFile,
        plan: &SelectedBuildPlan,
        task: &str,
        control: &InvocationControl,
    ) -> Result<(), RunError> {
        ensure_invocation_allowed(control, &self.runtime_context)?;
        let external = control.cancellation();
        let admission = self.admit_execution(external.as_ref());
        let runtime = self
            .execution_runtime_context(file.executable().revision().program_revision.clone())
            .with_cancellation_token(admission.token());
        if !plan.is_issued_in(&runtime) || !plan.matches_captured_file(file) {
            return Err(build_file_error(
                "task plan differs from the original BuildFile selection",
            ));
        }
        let selected = plan
            .task(task)
            .ok_or_else(|| build_file_error("task is not part of the selected build plan"))?;
        if selected.dependencies().next().is_some() {
            return Err(build_file_error(
                "task prerequisites require the build graph runner",
            ));
        }
        let read_scope = file
            .read_scope()
            .ok_or_else(|| build_file_error("selected BuildFile has no captured filesystem"))?;
        let root = plan
            .root_folder()
            .ok_or_else(|| build_file_error("selected BuildFile has no captured directory"))?;
        runtime
            .scope(read_scope.run(async {
                let cwd = runmat_filesystem::current_dir()
                    .map_err(|error| build_file_error(error.to_string()))?;
                if cwd != root {
                    return Err(build_file_error(
                        "captured working directory must already be the BuildFile root",
                    ));
                }
                self.invoke_prepared_build_task(file, plan, task, control, &runtime)
                    .await
            }))
            .await
            .map_err(|error| build_file_error(error.to_string()))?
    }

    /// Run the selected tasks of an ordinary, captured BuildFile. An empty
    /// request selects its defaults. A task's relative I/O and `cd` use a
    /// private CWD starting at the BuildFile root, with the original provider's
    /// write policy. Effects already performed by failed tasks are retained.
    #[doc(hidden)]
    pub async fn run_selected_build_plan(
        &mut self,
        file: &SelectedBuildFile,
        plan: &SelectedBuildPlan,
        requested: &[&str],
        control: &InvocationControl,
    ) -> Result<(), RunError> {
        self.run_selected_build_plan_command(
            file,
            plan,
            requested,
            &[],
            CommandReporting::new(false, runmat_types::verbosity::Verbosity::default()),
            control,
        )
        .await
    }

    async fn run_selected_build_plan_command(
        &mut self,
        file: &SelectedBuildFile,
        plan: &SelectedBuildPlan,
        requested: &[&str],
        skip: &[String],
        reporting: CommandReporting,
        control: &InvocationControl,
    ) -> Result<(), RunError> {
        self.drive_selected_build_plan(
            file,
            plan,
            requested,
            skip,
            None,
            control,
            SerialBuildReporting::for_command(reporting.continue_on_failure),
            reporting.verbosity,
        )
        .await
        .map(|_| ())
    }

    /// Observe one original serial execution for a future typed BuildResult.
    /// The task graph and effects are the same as the command runner. This
    /// does not open a Project or retain its lease.
    #[doc(hidden)]
    pub async fn observe_selected_build_plan(
        &mut self,
        file: &SelectedBuildFile,
        plan: &SelectedBuildPlan,
        requested: &[&str],
        skip: &[String],
        control: &InvocationControl,
    ) -> Result<crate::build_tool::BuildPlanRunReceipt, RunError> {
        self.drive_selected_build_plan(
            file,
            plan,
            requested,
            skip,
            None,
            control,
            SerialBuildReporting::Observe {
                continue_on_failure: false,
            },
            runmat_types::verbosity::Verbosity::default(),
        )
        .await
        .map(|receipt| receipt.expect("the admitted observer recorded this build"))
    }

    /// Observe the same selected graph with explicitly supplied task inputs.
    #[doc(hidden)]
    pub async fn observe_selected_build_plan_with_arguments(
        &mut self,
        file: &SelectedBuildFile,
        plan: &SelectedBuildPlan,
        requested: &[&str],
        arguments: &runmat_runtime::context::RuntimeBuildTaskArguments,
        control: &InvocationControl,
    ) -> Result<crate::build_tool::BuildPlanRunReceipt, RunError> {
        self.drive_selected_build_plan(
            file,
            plan,
            requested,
            &[],
            Some(arguments),
            control,
            SerialBuildReporting::Observe {
                continue_on_failure: false,
            },
            runmat_types::verbosity::Verbosity::default(),
        )
        .await
        .map(|receipt| receipt.expect("the admitted observer recorded this build"))
    }

    #[allow(clippy::too_many_arguments)]
    async fn drive_selected_build_plan(
        &mut self,
        file: &SelectedBuildFile,
        plan: &SelectedBuildPlan,
        requested: &[&str],
        skip: &[String],
        task_arguments: Option<&runmat_runtime::context::RuntimeBuildTaskArguments>,
        control: &InvocationControl,
        reporting: SerialBuildReporting,
        verbosity: runmat_types::verbosity::Verbosity,
    ) -> Result<Option<crate::build_tool::BuildPlanRunReceipt>, RunError> {
        ensure_invocation_allowed(control, &self.runtime_context)?;
        let external = control.cancellation();
        let admission = self.admit_execution(external.as_ref());
        let runtime = self
            .execution_runtime_context(file.executable().revision().program_revision.clone())
            .with_cancellation_token(admission.token());
        if !plan.is_issued_in(&runtime) || !plan.matches_captured_file(file) {
            return Err(build_file_error(
                "task plan differs from the original BuildFile selection",
            ));
        }
        if let Some(arguments) = task_arguments {
            arguments.check_runtime(&runtime)?;
        }
        let original = file
            .read_scope()
            .ok_or_else(|| build_file_error("selected BuildFile has no captured filesystem"))?;
        let root = plan
            .root_folder()
            .ok_or_else(|| build_file_error("selected BuildFile has no captured directory"))?;
        let observe = reporting.observes();
        runtime
            .scope(plan.drive_serial(
                requested,
                skip,
                task_arguments,
                reporting,
                verbosity,
                || {
                    ensure_invocation_allowed(control, &runtime)?;
                    check_task_admission(&runtime)?;
                    require_task_admission_workspace(&runtime)?;
                    Ok(())
                },
                async |task, group| {
                    let filesystem = runtime
                        .cpu_cooperation()
                        .await_cancellable(original.isolated_execution_at(root))
                        .await
                        .map_err(|error| RunError::Runtime(error.into_runtime_error()))?
                        .map_err(|error| build_file_error(error.to_string()))?;
                    let start = observe.then(runmat_time::Instant::now);
                    let result = filesystem
                        .run(self.invoke_prepared_build_task_effect(
                            file, plan, task, group, control, &runtime,
                        ))
                        .await
                        .map_err(|error| build_file_error(error.to_string()))??;
                    Ok((
                        result,
                        start.map(|start| start.elapsed()).unwrap_or_default(),
                    ))
                },
            ))
            .await
    }

    async fn invoke_prepared_build_task(
        &mut self,
        file: &SelectedBuildFile,
        plan: &SelectedBuildPlan,
        task: &str,
        control: &InvocationControl,
        runtime: &RuntimeContext,
    ) -> Result<(), RunError> {
        self.invoke_prepared_build_task_effect(file, plan, task, None, control, runtime)
            .await?
    }

    /// Separate task/context admission from the result of invoking its
    /// retained actions, so the observer cannot turn rejection into a run.
    async fn invoke_prepared_build_task_effect(
        &mut self,
        file: &SelectedBuildFile,
        plan: &SelectedBuildPlan,
        task: &str,
        group: Option<runmat_runtime::context::RuntimeBuildTaskArgumentGroup<'_>>,
        control: &InvocationControl,
        runtime: &RuntimeContext,
    ) -> Result<Result<(), RunError>, RunError> {
        check_task_admission(runtime)?;
        require_task_admission_workspace(runtime)?;
        ensure_invocation_allowed(control, runtime)?;
        if let Some(builtin) = plan.task(task).and_then(|node| node.builtin()).cloned() {
            let result = self
                .run_builtin_build_task(plan, task, &builtin, group, runtime)
                .await;
            ensure_invocation_allowed(control, runtime)?;
            check_task_admission(runtime)?;
            return Ok(result);
        }
        if plan
            .task(task)
            .is_some_and(|task| task.actions().len() == 0)
        {
            return Ok(Ok(()));
        }
        let (actions, context) = plan.prepare_selected_task(runtime.clone(), task)?;
        for action in actions {
            ensure_invocation_allowed(control, runtime)?;
            check_task_admission(runtime)?;
            let arguments = runmat_runtime::context::prepare_build_task_invocation_arguments(
                runtime, &context, group,
            )?;
            let result = self
                .invoke_executable(
                    file.executable(),
                    crate::ProcedureInvocation::retained_callable(
                        action.callback().clone(),
                        arguments,
                    ),
                    control,
                )
                .await;
            if let Err(error) = result {
                return Ok(Err(error));
            }
        }
        ensure_invocation_allowed(control, runtime)?;
        check_task_admission(runtime)?;
        Ok(Ok(()))
    }

    /// Run the action of a built-in task class with this session's test
    /// services installed for `TestTask`.
    async fn run_builtin_build_task(
        &mut self,
        plan: &SelectedBuildPlan,
        task: &str,
        builtin: &runmat_runtime::context::BuiltInBuildTask,
        group: Option<runmat_runtime::context::RuntimeBuildTaskArgumentGroup<'_>>,
        runtime: &RuntimeContext,
    ) -> Result<(), RunError> {
        let _services = runmat_runtime::testing::install_test_services_in(
            runtime,
            self.builtin_test_services(),
        );
        runmat_runtime::testing::ensure_testing_classes();
        crate::build_tool::run_builtin_task(runtime, plan, task, builtin, group)
            .await
            .map_err(RunError::Runtime)
    }

    /// Select real callable descriptors for the file's declared task
    /// functions, in source order, without running the build-file constructor.
    /// This is not a substitute for calling an authored `buildplan(fcns)`
    /// whose selected handles, order, or plan mutations can differ.
    pub fn discover_build_file_task_functions(
        &mut self,
        build_file: &SelectedBuildFile,
        control: &InvocationControl,
    ) -> Result<AdmittedBuildTaskFunctions, RunError> {
        ensure_invocation_allowed(control, &self.runtime_context)?;
        require_task_admission_workspace(&self.runtime_context)?;
        let prepared = self.prepare_direct_executable(build_file.executable())?;
        ensure_invocation_allowed(control, &prepared.runtime)?;
        let result = {
            let _scope = prepared.runtime.enter();
            build_file.admit_declared_task_functions(
                &prepared.runtime,
                prepared.selected.source_owner(),
                &prepared.bytecode.function_registry,
            )?
        };
        ensure_invocation_allowed(control, &prepared.runtime)?;
        Ok(result)
    }

    /// Admit existing handles against the selected build file, without running
    /// its primary function or executing any task. Language entrypoints must
    /// use the already active prepared graph instead of reentering a session.
    #[doc(hidden)]
    pub fn admit_build_task_functions(
        &mut self,
        build_file: &SelectedBuildFile,
        functions: RootedValue,
        control: &InvocationControl,
    ) -> Result<AdmittedBuildTaskFunctions, RunError> {
        ensure_invocation_allowed(control, &self.runtime_context)?;
        require_task_admission_workspace(&self.runtime_context)?;
        let prepared = self.prepare_direct_executable(build_file.executable())?;
        ensure_invocation_allowed(control, &prepared.runtime)?;
        let selected = build_file.admit_task_functions(
            &prepared.runtime,
            prepared.selected.source_owner(),
            &prepared.bytecode.function_registry,
            functions,
        )?;
        ensure_invocation_allowed(control, &prepared.runtime)?;
        Ok(selected)
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub(in crate::session) struct BuildToolReadSelection {
    filesystem: runmat_filesystem::CapturedReadScope,
    start: PathBuf,
    explicit: bool,
}

#[cfg(not(target_arch = "wasm32"))]
impl BuildToolReadSelection {
    /// Capture CWD and provider at request admission, before yielding.
    pub(in crate::session) fn capture(
        runtime: &RuntimeContext,
        explicit: Option<&Path>,
    ) -> Result<Self, RunError> {
        let _scope = runtime.enter();
        check_task_admission(runtime)?;
        require_task_admission_workspace(runtime)?;
        let (filesystem, resolved) = runmat_filesystem::CapturedReadScope::capture_selected(
            &[explicit.unwrap_or_else(|| Path::new("."))],
            None,
        )
        .map_err(|error| build_file_error(error.to_string()))?;
        let [start]: [PathBuf; 1] = resolved.try_into().map_err(|_| {
            build_file_error("the selected filesystem did not issue one source path")
        })?;
        Ok(Self {
            filesystem,
            start,
            explicit: explicit.is_some(),
        })
    }

    pub(in crate::session) async fn read(
        self,
        runtime: &RuntimeContext,
    ) -> Result<SelectedBuildFileSource, RunError> {
        let Self {
            filesystem,
            start,
            explicit,
        } = self;
        let (path, text, project) = runtime
            .cpu_cooperation()
            .await_cancellable(runtime.scope(filesystem.run(async {
                let path = locate_build_file(&start, explicit, runtime).await?;
                check_task_admission(runtime)?;
                let (path, text) = ExecutableSource::capture_selected_path_text(&path)
                    .await
                    .map_err(build_file_error)?;
                let project = probe_build_project(&path, &filesystem, runtime).await?;
                Ok::<_, RunError>((path, text, project))
            })))
            .await
            .map_err(|error| RunError::Runtime(error.into_runtime_error_in_context(Some(runtime))))?
            .map_err(|error| build_file_error(error.to_string()))??;
        check_task_admission(runtime)?;
        Ok(SelectedBuildFileSource {
            path,
            text,
            filesystem,
            project,
            session: runtime.local_identity(),
        })
    }
}

#[cfg(not(target_arch = "wasm32"))]
async fn locate_build_file(
    start: &Path,
    explicit: bool,
    runtime: &RuntimeContext,
) -> Result<PathBuf, RunError> {
    const FILE: &str = "buildfile.m";
    check_task_admission(runtime)?;
    if explicit {
        let metadata = runmat_filesystem::metadata_async(start)
            .await
            .map_err(|error| {
                build_file_error(format!("cannot open {}: {error}", start.display()))
            })?;
        check_task_admission(runtime)?;
        if metadata.is_dir() {
            let path = start.join(FILE);
            return match runmat_filesystem::metadata_async(&path).await {
                Ok(metadata) if metadata.is_file() => Ok(path),
                Ok(_) => Err(build_file_error(format!(
                    "{} is not a file",
                    path.display()
                ))),
                Err(error) => Err(build_file_error(format!(
                    "cannot open {}: {error}",
                    path.display()
                ))),
            };
        }
        if metadata.is_file()
            && start
                .extension()
                .and_then(std::ffi::OsStr::to_str)
                .is_some_and(|extension| extension.eq_ignore_ascii_case("m"))
        {
            return Ok(start.to_path_buf());
        }
        return Err(build_file_error(
            "select a .m BuildFile or a directory containing buildfile.m",
        ));
    }

    let directory = runmat_filesystem::canonicalize_async(start)
        .await
        .map_err(|error| {
            build_file_error(format!(
                "cannot resolve the BuildFile search directory: {error}"
            ))
        })?;
    for ancestor in directory.ancestors() {
        check_task_admission(runtime)?;
        let path = ancestor.join(FILE);
        match runmat_filesystem::metadata_async(&path).await {
            Ok(metadata) if metadata.is_file() => return Ok(path),
            Ok(_) => {
                return Err(build_file_error(format!(
                    "{} is not a file",
                    path.display()
                )))
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => (),
            Err(error) => {
                return Err(build_file_error(format!(
                    "cannot open {}: {error}",
                    path.display()
                )))
            }
        }
    }
    Err(build_file_error(format!(
        "no buildfile.m found at {} or its ancestors; use --build-file to select it",
        directory.display()
    )))
}

fn build_file_error(message: impl Into<String>) -> RunError {
    runtime_error("RunMat:BuildTool:SelectedBuildFile", message.into())
}

#[cfg(not(target_arch = "wasm32"))]
fn require_loaded_plan_project(
    project: &BuildProjectAssociation,
    runtime: &RuntimeContext,
) -> Result<(), RunError> {
    use runmat_runtime::context::MatlabProjectLoadState;
    match project {
        BuildProjectAssociation::Absent => Ok(()),
        BuildProjectAssociation::Present(project)
            if project.retained_local_project().is_some_and(|selected| {
                selected
                    .read(runtime)
                    .is_ok_and(|view| view.state.load_state == MatlabProjectLoadState::Open)
            }) => Ok(()),
        _ => Err(runtime_error(
            "RunMat:buildplan:ProjectUnavailable",
            "loading or running this Plan requires verified Project absence or an admitted open Project",
        )),
    }
}

/// How a `buildtool` command run reports: whether independent tasks continue
/// after a failure, and the output detail.
#[derive(Clone, Copy)]
struct CommandReporting {
    continue_on_failure: bool,
    verbosity: runmat_types::verbosity::Verbosity,
}

impl CommandReporting {
    fn new(continue_on_failure: bool, verbosity: runmat_types::verbosity::Verbosity) -> Self {
        Self {
            continue_on_failure,
            verbosity,
        }
    }
}
