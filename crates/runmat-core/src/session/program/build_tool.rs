//! Live caller admission for the BuildTool continuation.

use std::cell::Cell;
use std::future::{poll_fn, Future};
use std::path::{Path, PathBuf};
use std::rc::{Rc, Weak};
use std::task::Poll;

use runmat_execution::{CancellationToken, ProgramRevision};
use runmat_runtime::context::{
    legacy, prepare_build_task_invocation_arguments, RuntimeAuthoredBuildPlan,
    RuntimeBuildPlanRunOptions, RuntimeBuildTaskArgumentGroup, RuntimeBuildToolIntent,
    RuntimeBuildToolSource, RuntimeBuildToolTask, RuntimeCompiledBuildFile, RuntimeContext,
    RuntimeContextLocalId, RuntimeLanguagePolicy, RuntimeProgramService, RuntimeServiceFuture,
};
use runmat_runtime::{CallFrameSourceOwner, RuntimeError};
use runmat_types::{ProgramSourceId, SourceId};

use super::SessionProgramService;
use crate::build_tool::{
    check_task_admission, require_task_admission_workspace, SelectedBuildFile,
    SelectedBuildFileSource, SelectedBuildPlan, SerialBuildReporting,
};
use crate::session::dynamic::{compile_build_tool_source, DynamicFunctionEnvironment};
use crate::session::executable::build_tool::BuildToolReadSelection;
use crate::session::executable::selected_product::prepare_local_build_tool_graph;
use crate::session::source_evaluation::SelectedGraphPrimary;
use crate::{ExecutableUnit, RunError};

#[path = "build_tool/command.rs"]
mod command;
#[path = "build_tool/running_task.rs"]
mod running_task;
pub(in crate::session) use running_task::RunningTaskPlan;
#[path = "build_tool/parallel.rs"]
mod parallel;

const PRIMARY: ProgramSourceId = ProgramSourceId(0);

pub(super) struct ForegroundBuildToolFrame {
    session: RuntimeContextLocalId,
    program: ProgramRevision,
    source: SourceId,
    issuance: CallFrameSourceOwner,
    cancellation: CancellationToken,
    service: Weak<SessionProgramService>,
    compiler: Rc<DynamicFunctionEnvironment>,
    command_unit: ExecutableUnit,
    live: Cell<bool>,
}

impl ForegroundBuildToolFrame {
    /// Whether `runtime` is the foreground interpreter this frame admits.
    fn admits(&self, runtime: &RuntimeContext) -> bool {
        self.check(runtime).is_ok()
    }

    fn check(&self, runtime: &RuntimeContext) -> Result<(), RuntimeError> {
        self.check_frame(runtime)?;
        check_task_admission(runtime)?;
        require_task_admission_workspace(runtime)?;
        self.check_frame(runtime)
    }

    fn check_frame(&self, runtime: &RuntimeContext) -> Result<(), RuntimeError> {
        let active = legacy::active().ok_or_else(frame_required)?;
        if !self.matches(runtime)
            || !self.matches(&active)
            || runmat_runtime::source_context::current_source_info().and_then(|info| info.source_id)
                != Some(self.source)
        {
            return Err(frame_required());
        }
        Ok(())
    }

    fn matches(&self, runtime: &RuntimeContext) -> bool {
        self.live.get()
            && runtime.local_identity() == self.session
            && self.cancellation.has_execution_generation()
            && runtime.program_revision() == Some(&self.program)
            && runtime.execution_assignment().is_none()
            && runtime.execution_job().is_none()
            && runtime.cancellation().same_generation(&self.cancellation)
            && runtime.service_ports().program().is_some_and(|installed| {
                self.service.upgrade().is_some_and(|service| {
                    let service: Rc<dyn RuntimeProgramService> = service;
                    Rc::ptr_eq(&service, installed)
                })
            })
            && runtime
                .call_frame_source_owner_for_program_source(PRIMARY)
                .is_some_and(|owner| owner.same_issuance(&self.issuance))
    }
}

pub(in crate::session) struct ForegroundBuildToolGuard {
    service: Rc<SessionProgramService>,
}

impl Drop for ForegroundBuildToolGuard {
    fn drop(&mut self) {
        if let Some(frame) = self.service.build_tool_frame.borrow_mut().take() {
            frame.live.set(false);
        }
    }
}

impl SessionProgramService {
    pub(in crate::session) fn set_build_tool_environment(
        &self,
        environment: &Rc<DynamicFunctionEnvironment>,
    ) {
        self.build_tool_environment
            .replace(Rc::downgrade(environment));
    }

    pub(in crate::session) fn enter_foreground_build_tool(
        self: &Rc<Self>,
        unit: &ExecutableUnit,
        runtime: &RuntimeContext,
    ) -> Option<ForegroundBuildToolGuard> {
        let mut slot = self.build_tool_frame.borrow_mut();
        if slot.is_some() || !self.can_select_foreground_build_file() {
            return None;
        }
        let frame = ForegroundBuildToolFrame {
            session: runtime.local_identity(),
            program: unit.revision().program_revision.clone(),
            source: runtime.program_source_id(PRIMARY)?,
            issuance: runtime.call_frame_source_owner_for_program_source(PRIMARY)?,
            cancellation: runtime.cancellation(),
            service: Rc::downgrade(self),
            compiler: self.build_tool_environment.borrow().upgrade()?,
            command_unit: unit.clone(),
            live: Cell::new(true),
        };
        if !frame.matches(runtime) {
            return None;
        }
        slot.replace(Rc::new(frame));
        Some(ForegroundBuildToolGuard {
            service: Rc::clone(self),
        })
    }

    /// Called only for an admitted foreground native script publication.
    /// Native HostState selects the immutable current file from this exact
    /// entrypoint's source ordinal before polling any language effects.
    pub(in crate::session) fn enter_native_foreground_build_tool(
        self: &Rc<Self>,
        unit: &ExecutableUnit,
        runtime: &RuntimeContext,
        entrypoint: runmat_types::FunctionId,
    ) -> Option<ForegroundBuildToolGuard> {
        if unit.has_local_script_vault_code()
            || unit.script_entrypoint() != Some(entrypoint)
            || !unit
                .mir()
                .functions
                .get(&entrypoint)
                .is_some_and(|metadata| {
                    metadata.kind == runmat_hir::FunctionKind::SyntheticEntrypoint
                        && metadata.source == PRIMARY
                })
        {
            return None;
        }
        runtime.admitted_program_source_id(PRIMARY).ok().flatten()?;
        self.enter_foreground_build_tool(unit, runtime)
    }

    #[allow(clippy::type_complexity)]
    pub(super) fn capture_from_foreground_build_tool(
        &self,
        runtime: RuntimeContext,
        explicit: Option<PathBuf>,
    ) -> Result<
        RuntimeServiceFuture<Result<Box<dyn RuntimeBuildToolSource>, RuntimeError>>,
        RuntimeError,
    > {
        let frame = self
            .build_tool_frame
            .borrow()
            .clone()
            .ok_or_else(frame_required)?;
        frame.check(&runtime)?;
        let selection = BuildToolReadSelection::capture(&runtime, explicit.as_deref())
            .map_err(capture_error)?;
        frame.check(&runtime)?;
        let frame = Rc::downgrade(&frame);
        Ok(Box::pin(async move {
            let source = poll_in_frame(&frame, &runtime, async {
                selection.read(&runtime).await.map_err(capture_error)
            })
            .await?;
            Ok(Box::new(CapturedBuildToolSource { frame, source })
                as Box<dyn RuntimeBuildToolSource>)
        }))
    }

    pub(super) fn load_foreground_build_plan(
        &self,
        runtime: RuntimeContext,
        file_or_folder: Option<PathBuf>,
    ) -> Result<
        RuntimeServiceFuture<Result<runmat_runtime::execution::RootedValue, RuntimeError>>,
        RuntimeError,
    > {
        if let Some(plan) = self.running_task_plan(&runtime, file_or_folder.as_deref())? {
            return Ok(Box::pin(async move { Ok(plan) }));
        }
        let captured = self.capture_from_foreground_build_tool(
            runtime.clone(),
            Some(file_or_folder.unwrap_or_else(|| PathBuf::from("."))),
        )?;
        Ok(Box::pin(async move {
            captured
                .await?
                .compile(runtime.clone())?
                .await?
                .load_plan(runtime)?
                .await
        }))
    }

    pub(super) fn run_foreground_build_plan(
        &self,
        runtime: RuntimeContext,
        plan: &runmat_value::Value,
        requested: Vec<String>,
        options: RuntimeBuildPlanRunOptions,
    ) -> Result<
        RuntimeServiceFuture<Result<runmat_runtime::execution::RootedValue, RuntimeError>>,
        RuntimeError,
    > {
        let frame = self
            .build_tool_frame
            .borrow()
            .clone()
            .ok_or_else(frame_required)?;
        frame.check(&runtime)?;
        let (owner, graph) = self
            .select_retained_build_plan(&runtime, plan)?
            .ok_or_else(|| {
                build_file_error("Plan.run requires a Plan loaded in this session".into())
            })?;
        let frame = Rc::downgrade(&frame);
        Ok(Box::pin(async move {
            poll_in_frame(&frame, &runtime, async {
                let (file, retained) = owner.retained_interpreter().ok_or_else(|| {
                    build_file_error("the Plan has no selected foreground interpreter".into())
                })?;
                require_project_authority(file, &runtime)?;
                let caller = frame.upgrade().ok_or_else(frame_required)?;
                let child = PreparedBuildToolChild::restore(&caller, &runtime, file, retained)?;
                drop(caller);
                let receipt = child
                    .drive(
                        &frame,
                        &runtime,
                        file,
                        &graph,
                        &requested,
                        &options,
                        SerialBuildReporting::Observe {
                            continue_on_failure: options.continue_on_failure,
                        },
                    )
                    .await?
                    .expect("an observed Plan run records a receipt");
                receipt.project_in(&runtime)
            })
            .await
        }))
    }
}

struct CapturedBuildToolSource {
    frame: Weak<ForegroundBuildToolFrame>,
    source: SelectedBuildFileSource,
}

impl RuntimeBuildToolSource for CapturedBuildToolSource {
    fn path(&self) -> &Path {
        self.source.path()
    }

    fn text(&self) -> &str {
        &self.source.text
    }

    fn compile(
        self: Box<Self>,
        runtime: RuntimeContext,
    ) -> Result<
        RuntimeServiceFuture<Result<Box<dyn RuntimeCompiledBuildFile>, RuntimeError>>,
        RuntimeError,
    > {
        let Self { frame, source } = *self;
        let SelectedBuildFileSource {
            path,
            text,
            filesystem,
            project,
            session,
        } = source;
        let selected = frame.upgrade().ok_or_else(frame_required)?;
        selected.check(&runtime)?;
        if runtime.local_identity() != session {
            return Err(frame_required());
        }
        let compiler = Rc::clone(&selected.compiler);
        Ok(Box::pin(async move {
            let executable =
                poll_in_frame(&frame, &runtime, async {
                    runtime
                        .cpu_cooperation()
                        .await_cancellable(runtime.scope(
                            filesystem.run(compile_build_tool_source(&path, text, &compiler)),
                        ))
                        .await
                        .map_err(|error| error.into_runtime_error_in_context(Some(&runtime)))?
                        .map_err(|error| build_file_error(error.to_string()))?
                })
                .await?;
            let file = SelectedBuildFile::from_executable(executable)
                .map_err(build_file_error)?
                .with_captured_path(path, filesystem, project);
            frame
                .upgrade()
                .ok_or_else(frame_required)?
                .check(&runtime)?;
            Ok(Box::new(CompiledBuildToolSource { frame, file })
                as Box<dyn RuntimeCompiledBuildFile>)
        }))
    }
}

struct CompiledBuildToolSource {
    frame: Weak<ForegroundBuildToolFrame>,
    file: SelectedBuildFile,
}

impl RuntimeCompiledBuildFile for CompiledBuildToolSource {
    fn path(&self) -> &Path {
        self.file
            .captured_path()
            .expect("compiled BuildTool source carries its captured path")
    }

    fn revision(&self) -> &ProgramRevision {
        &self.file.executable().revision().program_revision
    }

    fn check_selected(&self, runtime: &RuntimeContext) -> Result<(), RuntimeError> {
        self.frame
            .upgrade()
            .ok_or_else(frame_required)?
            .check(runtime)
    }

    fn load_plan(
        self: Box<Self>,
        runtime: RuntimeContext,
    ) -> Result<
        RuntimeServiceFuture<Result<runmat_runtime::execution::RootedValue, RuntimeError>>,
        RuntimeError,
    > {
        self.check_selected(&runtime)?;
        let Self { frame, file } = *self;
        Ok(Box::pin(async move {
            poll_in_frame(&frame, &runtime, async {
                require_project_authority(&file, &runtime)?;
                let caller = frame.upgrade().ok_or_else(frame_required)?;
                let service = caller.service.upgrade().ok_or_else(frame_required)?;
                let child = PreparedBuildToolChild::prepare(&caller, &runtime, &file)?;
                drop(caller);
                child
                    .author(&service, &file, true, |guard, runtime, plan| {
                        guard.finish_loaded_with_interpreter(
                            runtime,
                            plan,
                            Rc::clone(&child.retained),
                        )
                    })
                    .await
            })
            .await
        }))
    }

    fn author(
        self: Box<Self>,
        runtime: RuntimeContext,
        intent: RuntimeBuildToolIntent,
    ) -> Result<
        RuntimeServiceFuture<Result<Box<dyn RuntimeAuthoredBuildPlan>, RuntimeError>>,
        RuntimeError,
    > {
        self.check_selected(&runtime)?;
        let Self { frame, file } = *self;
        Ok(Box::pin(async move {
            let (child, plan) = poll_in_frame(&frame, &runtime, async {
                require_project_authority(&file, &runtime)?;
                if intent == RuntimeBuildToolIntent::Run {
                    // The host must supply a writable task root before the
                    // authoring function can perform any effects.
                    task_filesystem(&file, &runtime).await?;
                }
                let caller = frame.upgrade().ok_or_else(frame_required)?;
                let service = caller.service.upgrade().ok_or_else(frame_required)?;
                let child = PreparedBuildToolChild::prepare(&caller, &runtime, &file)?;
                drop(caller);
                let plan = child
                    .author(&service, &file, false, super::BuildFileGuard::finish)
                    .await?;
                Ok((child, plan))
            })
            .await?;
            Ok(Box::new(AuthoredBuildTool {
                frame,
                file,
                child,
                plan,
                intent,
            }) as Box<dyn RuntimeAuthoredBuildPlan>)
        }))
    }
}

struct PreparedBuildToolChild {
    runtime: RuntimeContext,
    retained: Rc<RetainedBuildToolChild>,
}

/// The admitted definitions/source for a loaded Plan, without any caller's
/// RuntimeContext, invocation services or cancellation generation.
pub(super) struct RetainedBuildToolChild {
    selected: Rc<SelectedGraphPrimary>,
    registry: Rc<runmat_vm::FunctionRegistry>,
}

impl PreparedBuildToolChild {
    fn prepare(
        caller: &ForegroundBuildToolFrame,
        runtime: &RuntimeContext,
        file: &SelectedBuildFile,
    ) -> Result<Self, RuntimeError> {
        let unit = file.executable();
        let base = Self::child_context(caller, runtime, unit)?;
        let runtime = unit.bind_runtime_sources(base).map_err(build_file_error)?;
        let mut bytecode = unit.runtime_bytecode(&runtime).map_err(build_file_error)?;
        let selected = Rc::new(
            prepare_local_build_tool_graph(unit, &runtime, &mut bytecode).map_err(capture_error)?,
        );
        let retained = Rc::new(RetainedBuildToolChild {
            selected,
            registry: Rc::new(bytecode.function_registry),
        });
        Self::bind(caller, runtime, unit, retained)
    }

    fn restore(
        caller: &ForegroundBuildToolFrame,
        runtime: &RuntimeContext,
        file: &SelectedBuildFile,
        retained: &Rc<RetainedBuildToolChild>,
    ) -> Result<Self, RuntimeError> {
        let unit = file.executable();
        let runtime = retained
            .selected
            .source_owner()
            .bind_runtime(Self::child_context(caller, runtime, unit)?)
            .map_err(|_| frame_required())?;
        Self::bind(caller, runtime, unit, Rc::clone(retained))
    }

    fn child_context(
        caller: &ForegroundBuildToolFrame,
        runtime: &RuntimeContext,
        unit: &ExecutableUnit,
    ) -> Result<RuntimeContext, RuntimeError> {
        caller.check(runtime)?;
        // The child installs only the exact local product. It must not
        // borrow the caller's workspace, graph, loader or foreign receipt.
        let ports = runtime
            .service_ports()
            .clone()
            .without_workspace()
            .without_base_workspace()
            .without_callable_artifacts()
            .without_foreign()
            .without_source_evaluation();
        Ok(runtime
            .clone()
            .without_selected_graph_program()
            .with_selected_native_route(None)
            .without_session_source_lookup()
            .with_service_ports(ports)
            .with_child_program_revision(unit.revision().program_revision.clone())
            .with_language_policy(RuntimeLanguagePolicy {
                language_mode: runtime.language_mode(),
                extensions_enabled: runtime.runmat_extensions_enabled(),
                top_level_await_enabled: false,
                dynamic_eval_enabled: false,
            }))
    }

    fn bind(
        caller: &ForegroundBuildToolFrame,
        runtime: RuntimeContext,
        unit: &ExecutableUnit,
        retained: Rc<RetainedBuildToolChild>,
    ) -> Result<Self, RuntimeError> {
        let runtime = caller.compiler.source_evaluator.bind_selected_foreign(
            runtime,
            Rc::clone(&retained.selected),
            None,
            None,
            None,
        )?;
        let runtime = crate::session::source_evaluation::bind_function_resolvers(
            runtime,
            unit,
            Rc::clone(&retained.registry),
            retained.selected.static_targets().to_vec(),
        )
        .map_err(build_file_error)?;
        Ok(Self { runtime, retained })
    }

    async fn author<T>(
        &self,
        service: &Rc<SessionProgramService>,
        file: &SelectedBuildFile,
        use_build_file_directory: bool,
        publish: impl FnOnce(
            super::BuildFileGuard,
            &RuntimeContext,
            &runmat_value::Value,
        ) -> Result<T, RuntimeError>,
    ) -> Result<T, RuntimeError> {
        let runtime = &self.runtime;
        let unit = file.executable();
        let function = unit
            .local_function_for_origin(file.primary())
            .map_err(build_file_error)?
            .ok_or_else(|| build_file_error("BuildFile has no exact primary body".into()))?;
        let filesystem = file
            .read_scope()
            .ok_or_else(|| build_file_error("BuildFile lost its selected filesystem".into()))?;
        let root = file
            .captured_path()
            .and_then(Path::parent)
            .ok_or_else(|| build_file_error("BuildFile has no selected authoring root".into()))?;
        let author = async {
            let authoring = service.select_build_file(file)?;
            let output = {
                let _program =
                    service.enter_exact_execution(unit, runtime, &self.retained.registry)?;
                let empty =
                    runmat_runtime::execution::RootedValues::in_context(Vec::new(), runtime)?;
                self.invoke(
                    function,
                    runmat_runtime::call::RootedFunctionArguments::ordinary(empty),
                    1,
                    None,
                )
                .await?
            };
            let [plan] = output.as_slice() else {
                return Err(build_file_error(
                    "BuildFile must return one Plan value".into(),
                ));
            };
            publish(authoring, runtime, plan)
        };
        runtime
            .scope(async {
                if use_build_file_directory {
                    filesystem
                        .run_with_selected_read_directory(root, author)
                        .await
                } else {
                    filesystem.run_with_default_directory(root, author).await
                }
            })
            .await
            .map_err(|error| build_file_error(error.to_string()))?
    }

    #[allow(clippy::too_many_arguments)]
    async fn drive(
        &self,
        frame: &Weak<ForegroundBuildToolFrame>,
        runtime: &RuntimeContext,
        file: &SelectedBuildFile,
        plan: &SelectedBuildPlan,
        requested: &[String],
        options: &RuntimeBuildPlanRunOptions,
        reporting: SerialBuildReporting,
    ) -> Result<Option<crate::build_tool::BuildPlanRunReceipt>, RuntimeError> {
        if !plan.matches_captured_file(file) || !plan.is_issued_in(&self.runtime) {
            return Err(build_file_error(
                "authored plan lost its selected BuildFile".into(),
            ));
        }
        let check = || frame.upgrade().ok_or_else(frame_required)?.check(runtime);
        if let Some(arguments) = &options.task_arguments {
            arguments.check_runtime(runtime)?;
        }
        let selected = requested.iter().map(String::as_str).collect::<Vec<_>>();
        plan.drive_serial(
            &selected,
            &options.skip,
            options.task_arguments.as_ref(),
            reporting,
            options.verbosity,
            || Ok(check()?),
            async |task, group| {
                let filesystem = task_filesystem(file, runtime).await?;
                check()?;
                let start = runmat_time::Instant::now();
                let service = frame.upgrade().and_then(|frame| frame.service.upgrade());
                let result = self
                    .task_effect(check, service, &filesystem, file, plan, task, group)
                    .await?;
                Ok((result.map_err(RunError::from), start.elapsed()))
            },
        )
        .await
        .map_err(capture_error)
    }

    #[allow(clippy::too_many_arguments)]
    async fn task_effect(
        &self,
        check: impl Fn() -> Result<(), RuntimeError>,
        service: Option<Rc<SessionProgramService>>,
        filesystem: &runmat_filesystem::CapturedExecutionScope,
        file: &SelectedBuildFile,
        plan: &SelectedBuildPlan,
        task: &str,
        group: Option<RuntimeBuildTaskArgumentGroup<'_>>,
    ) -> Result<Result<(), RuntimeError>, RuntimeError> {
        if let Some(builtin) = plan.task(task).and_then(|node| node.builtin()) {
            check()?;
            let effect = self
                .runtime
                .scope(filesystem.run(crate::build_tool::run_builtin_task(
                    &self.runtime,
                    plan,
                    task,
                    builtin,
                    group,
                )))
                .await
                .map_err(|error| build_file_error(error.to_string()))?;
            check()?;
            return Ok(effect);
        }
        if plan
            .task(task)
            .is_some_and(|task| task.actions().len() == 0)
        {
            return Ok(Ok(()));
        }
        let (actions, context) = {
            let _scope = self.runtime.enter();
            plan.prepare_selected_task(self.runtime.clone(), task)?
        };
        let _running = match &service {
            Some(service) => {
                service.enter_running_task(&self.runtime, plan.root_folder(), context.value())?
            }
            None => None,
        };
        for action in actions {
            check()?;
            let effect = self
                .runtime
                .scope(filesystem.run(async {
                    let (selected, function) = crate::executable::callback::select_owned(
                        file.executable(),
                        &self.runtime,
                        &self.retained.registry,
                        action.callback().clone(),
                    )?;
                    let lexical = match selected.selected_target() {
                        runmat_runtime::call::descriptor::CallableTarget::BoundLexical {
                            closure,
                            ..
                        } => closure.as_closure().lexical_environment.clone(),
                        _ => None,
                    };
                    let arguments =
                        prepare_build_task_invocation_arguments(&self.runtime, &context, group)?;
                    let arguments = selected.prepare_arguments(Some(&self.runtime), arguments)?;
                    Ok::<_, RuntimeError>(
                        self.invoke(function, arguments, 0, lexical)
                            .await
                            .map(|_| ()),
                    )
                }))
                .await
                .map_err(|error| build_file_error(error.to_string()))??;
            if effect.is_err() {
                return Ok(effect);
            }
        }
        Ok(Ok(()))
    }

    async fn invoke(
        &self,
        function: runmat_hir::FunctionId,
        arguments: runmat_runtime::call::RootedFunctionArguments,
        outputs: usize,
        lexical: Option<runmat_value::LexicalEnvironment>,
    ) -> Result<runmat_runtime::execution::RootedValueSequence, RuntimeError> {
        use runmat_runtime::user_functions::{
            install_scoped_name_target_resolver, install_semantic_function_resolver,
            install_semantic_name_candidates,
        };
        // The child enters these projections only inside its own Runtime
        // scope. Missing names cannot fall through to the caller's registry.
        let _names = install_semantic_function_resolver(None)?;
        let _candidates = install_semantic_name_candidates(None)?;
        let _private = install_scoped_name_target_resolver(None)?;
        runmat_vm::invoke_semantic_function_with_rooted_arguments_and_dynamic_admission_in_context(
            function.0,
            arguments,
            outputs,
            &self.retained.registry,
            self.runtime.clone(),
            lexical,
            None,
        )
        .await
        .map_err(|mut error| {
            runmat_runtime::execution::preserve_source_call_stack_in_context(
                &mut error,
                &self.runtime,
            );
            error
        })
    }
}

struct AuthoredBuildTool {
    frame: Weak<ForegroundBuildToolFrame>,
    file: SelectedBuildFile,
    child: PreparedBuildToolChild,
    plan: SelectedBuildPlan,
    intent: RuntimeBuildToolIntent,
}

impl RuntimeAuthoredBuildPlan for AuthoredBuildTool {
    fn check_selected(&self, runtime: &RuntimeContext) -> Result<(), RuntimeError> {
        self.frame
            .upgrade()
            .ok_or_else(frame_required)?
            .check(runtime)?;
        if !self.plan.matches_captured_file(&self.file)
            || !self.plan.is_issued_in(&self.child.runtime)
        {
            return Err(build_file_error(
                "authored plan lost its selected BuildFile".into(),
            ));
        }
        Ok(())
    }

    fn tasks(&self, runtime: &RuntimeContext) -> Result<Vec<RuntimeBuildToolTask>, RuntimeError> {
        self.check_selected(runtime)?;
        let tasks = self
            .plan
            .listed_tasks(true)
            .into_iter()
            .map(|task| RuntimeBuildToolTask {
                name: task.name.to_owned(),
                description: task.description.to_owned(),
                group_member: task.group_member,
            })
            .collect();
        self.check_selected(runtime)?;
        Ok(tasks)
    }

    fn run(
        self: Box<Self>,
        runtime: RuntimeContext,
        requested: Vec<String>,
        options: RuntimeBuildPlanRunOptions,
    ) -> Result<RuntimeServiceFuture<Result<(), RuntimeError>>, RuntimeError> {
        self.check_selected(&runtime)?;
        if self.intent != RuntimeBuildToolIntent::Run {
            return Err(build_file_error(
                "BuildFile was authored only for listing".into(),
            ));
        }
        Ok(Box::pin(async move {
            poll_in_frame(&self.frame, &runtime, async {
                if options.parallel {
                    self.child
                        .drive_parallel(
                            &self.frame,
                            &runtime,
                            &self.file,
                            &self.plan,
                            &requested,
                            &options,
                        )
                        .await?;
                } else {
                    self.child
                        .drive(
                            &self.frame,
                            &runtime,
                            &self.file,
                            &self.plan,
                            &requested,
                            &options,
                            SerialBuildReporting::for_command(options.continue_on_failure),
                        )
                        .await?;
                }
                self.check_selected(&runtime)
            })
            .await
        }))
    }
}

async fn task_filesystem(
    file: &SelectedBuildFile,
    runtime: &RuntimeContext,
) -> Result<runmat_filesystem::CapturedExecutionScope, RuntimeError> {
    let read = file
        .read_scope()
        .ok_or_else(|| build_file_error("BuildFile lost its selected filesystem".into()))?;
    let root = file
        .captured_path()
        .and_then(Path::parent)
        .ok_or_else(|| build_file_error("BuildFile has no selected task root".into()))?;
    runtime
        .cpu_cooperation()
        .await_cancellable(read.isolated_execution_at(root))
        .await
        .map_err(|error| error.into_runtime_error_in_context(Some(runtime)))?
        .map_err(|error| build_file_error(error.to_string()))
}

fn require_project_authority(
    file: &SelectedBuildFile,
    runtime: &RuntimeContext,
) -> Result<(), RuntimeError> {
    use crate::build_tool::BuildProjectAssociation;
    use runmat_runtime::context::MatlabProjectLoadState;

    // Reading a descriptor cannot authorize scripts in an ancestor project.
    let admitted = match file.project_association() {
        Some(BuildProjectAssociation::Absent) => true,
        Some(BuildProjectAssociation::Present(project)) => {
            project.retained_local_project().is_some_and(|selected| {
                selected
                    .read(runtime)
                    .is_ok_and(|project| project.state.load_state == MatlabProjectLoadState::Open)
            })
        }
        _ => false,
    };
    if admitted {
        Ok(())
    } else {
        Err(runmat_runtime::build_runtime_error(
            "BuildTool requires an admitted open MATLAB Project or verified absence",
        )
        .with_identifier("RunMat:buildplan:ProjectUnavailable")
        .build())
    }
}

async fn poll_in_frame<T>(
    frame: &Weak<ForegroundBuildToolFrame>,
    runtime: &RuntimeContext,
    operation: impl Future<Output = Result<T, RuntimeError>>,
) -> Result<T, RuntimeError> {
    let mut operation = Box::pin(operation);
    poll_fn(|cx| {
        let Some(frame) = frame.upgrade() else {
            return Poll::Ready(Err(frame_required()));
        };
        if let Err(error) = frame.check(runtime) {
            return Poll::Ready(Err(error));
        }
        match operation.as_mut().poll(cx) {
            Poll::Pending => Poll::Pending,
            Poll::Ready(result) => Poll::Ready(frame.check(runtime).and(result)),
        }
    })
    .await
}

fn frame_required() -> RuntimeError {
    runmat_runtime::build_runtime_error("BuildTool requires the original foreground interpreter")
        .with_identifier("RunMat:BuildTool:ActiveInterpreter")
        .build()
}

fn capture_error(error: RunError) -> RuntimeError {
    match error {
        RunError::Runtime(error) => error,
        error => build_file_error(error.to_string()),
    }
}

fn build_file_error(message: String) -> RuntimeError {
    runmat_runtime::build_runtime_error(message)
        .with_identifier("RunMat:BuildTool:SelectedBuildFile")
        .build()
}
