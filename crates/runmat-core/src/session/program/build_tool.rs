//! Live caller admission for the BuildTool continuation.

use std::cell::Cell;
use std::future::{poll_fn, Future};
use std::path::{Path, PathBuf};
use std::rc::{Rc, Weak};
use std::task::Poll;

use runmat_execution::{CancellationToken, ProgramRevision};
use runmat_runtime::context::{
    legacy, RuntimeAuthoredBuildPlan, RuntimeBuildToolIntent, RuntimeBuildToolSource,
    RuntimeBuildToolTask, RuntimeCompiledBuildFile, RuntimeContext, RuntimeContextLocalId,
    RuntimeLanguagePolicy, RuntimeProgramService, RuntimeServiceFuture,
};
use runmat_runtime::{CallFrameSourceOwner, RuntimeError};
use runmat_types::{ProgramSourceId, SourceId};

use super::SessionProgramService;
use crate::build_tool::{
    check_task_admission, require_task_admission_workspace, SelectedBuildFile,
    SelectedBuildFileSource, SelectedBuildPlan,
};
use crate::session::dynamic::{compile_build_tool_source, DynamicFunctionEnvironment};
use crate::session::executable::build_tool::BuildToolReadSelection;
use crate::session::executable::selected_product::prepare_local_build_tool_graph;
use crate::{ExecutableUnit, RunError};

#[path = "build_tool/command.rs"]
mod command;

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
                let plan = child.author(&service, &file).await?;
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
    registry: Rc<runmat_vm::FunctionRegistry>,
}

impl PreparedBuildToolChild {
    fn prepare(
        caller: &ForegroundBuildToolFrame,
        runtime: &RuntimeContext,
        file: &SelectedBuildFile,
    ) -> Result<Self, RuntimeError> {
        caller.check(runtime)?;
        let unit = file.executable();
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
        let runtime = unit
            .bind_runtime_sources(
                runtime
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
                    }),
            )
            .map_err(build_file_error)?;
        let mut bytecode = unit.runtime_bytecode(&runtime).map_err(build_file_error)?;
        let selected = Rc::new(
            prepare_local_build_tool_graph(unit, &runtime, &mut bytecode).map_err(capture_error)?,
        );
        let registry = Rc::new(bytecode.function_registry);
        let runtime = caller.compiler.source_evaluator.bind_selected_foreign(
            runtime,
            Rc::clone(&selected),
            None,
            None,
            None,
        )?;
        let runtime = crate::session::source_evaluation::bind_function_resolvers(
            runtime,
            unit,
            Rc::clone(&registry),
            selected.static_targets().to_vec(),
        )
        .map_err(build_file_error)?;
        Ok(Self { runtime, registry })
    }

    async fn author(
        &self,
        service: &Rc<SessionProgramService>,
        file: &SelectedBuildFile,
    ) -> Result<SelectedBuildPlan, RuntimeError> {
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
        runtime
            .scope(filesystem.run_with_default_directory(root, async {
                let authoring = service.select_build_file(file)?;
                let output = {
                    let _program = service.enter_exact_execution(unit, runtime, &self.registry)?;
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
                authoring.finish(runtime, plan)
            }))
            .await
            .map_err(|error| build_file_error(error.to_string()))?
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
            &self.registry,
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
            .tasks()
            .map(|task| RuntimeBuildToolTask {
                name: task.name().to_owned(),
                description: task.description().to_owned(),
            })
            .collect();
        self.check_selected(runtime)?;
        Ok(tasks)
    }

    fn run(
        self: Box<Self>,
        runtime: RuntimeContext,
        requested: Vec<String>,
        skip: Vec<String>,
    ) -> Result<RuntimeServiceFuture<Result<(), RuntimeError>>, RuntimeError> {
        self.check_selected(&runtime)?;
        if self.intent != RuntimeBuildToolIntent::Run {
            return Err(build_file_error(
                "BuildFile was authored only for listing".into(),
            ));
        }
        Ok(Box::pin(async move {
            poll_in_frame(&self.frame, &runtime, async {
                let selected = requested.iter().map(String::as_str).collect::<Vec<_>>();
                let ordered = self
                    .plan
                    .ordered_tasks_skipping(&selected, &skip)
                    .map_err(|error| build_file_error(error.to_string()))?;
                for task in ordered {
                    self.check_selected(&runtime)?;
                    let filesystem = task_filesystem(&self.file, &runtime).await?;
                    self.check_selected(&runtime)?;
                    if self
                        .plan
                        .task(task)
                        .is_some_and(|task| task.actions().len() == 0)
                    {
                        continue;
                    }
                    let child = &self.child;
                    let (actions, context) = {
                        let _scope = child.runtime.enter();
                        self.plan
                            .prepare_selected_task(child.runtime.clone(), task)?
                    };
                    for action in actions {
                        self.check_selected(&runtime)?;
                        child
                            .runtime
                            .scope(filesystem.run(async {
                                let (selected, function) =
                                    crate::executable::callback::select_owned(
                                        self.file.executable(),
                                        &child.runtime,
                                        &child.registry,
                                        action.callback().clone(),
                                    )?;
                                let lexical = match selected.selected_target() {
                                runmat_runtime::call::descriptor::CallableTarget::BoundLexical {
                                    closure, ..
                                } => closure.as_closure().lexical_environment.clone(),
                                _ => None,
                            };
                                let arguments =
                                    runmat_runtime::call::BuiltinArguments::from_borrowed(
                                        std::slice::from_ref(context.value()),
                                        Some(&child.runtime),
                                    )?;
                                let arguments =
                                    selected.prepare_arguments(Some(&child.runtime), arguments)?;
                                child.invoke(function, arguments, 0, lexical).await?;
                                Ok::<(), RuntimeError>(())
                            }))
                            .await
                            .map_err(|error| build_file_error(error.to_string()))??;
                    }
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
