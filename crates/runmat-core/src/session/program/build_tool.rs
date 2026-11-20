//! Live caller admission for the BuildTool continuation.

use std::cell::Cell;
use std::future::{poll_fn, Future};
use std::path::{Path, PathBuf};
use std::rc::{Rc, Weak};
use std::task::Poll;

use runmat_execution::{CancellationToken, ProgramRevision};
use runmat_runtime::context::{
    legacy, RuntimeBuildToolSource, RuntimeCompiledBuildFile, RuntimeContext,
    RuntimeContextLocalId, RuntimeProgramService, RuntimeServiceFuture,
};
use runmat_runtime::{CallFrameSourceOwner, RuntimeError};
use runmat_types::{ProgramSourceId, SourceId};

use super::SessionProgramService;
use crate::build_tool::{
    check_task_admission, require_task_admission_workspace, SelectedBuildFile,
};
use crate::session::dynamic::{compile_build_tool_source, DynamicFunctionEnvironment};
use crate::session::executable::build_tool::BuildToolReadSelection;
use crate::{ExecutableUnit, RunError};

const PRIMARY: ProgramSourceId = ProgramSourceId(0);

pub(super) struct ForegroundBuildToolFrame {
    session: RuntimeContextLocalId,
    program: ProgramRevision,
    source: SourceId,
    issuance: CallFrameSourceOwner,
    cancellation: CancellationToken,
    service: Weak<dyn RuntimeProgramService>,
    compiler: Rc<DynamicFunctionEnvironment>,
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
                self.service
                    .upgrade()
                    .is_some_and(|service| Rc::ptr_eq(&service, installed))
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
        let service: Rc<dyn RuntimeProgramService> = self.clone();
        let frame = ForegroundBuildToolFrame {
            session: runtime.local_identity(),
            program: unit.revision().program_revision.clone(),
            source: runtime.program_source_id(PRIMARY)?,
            issuance: runtime.call_frame_source_owner_for_program_source(PRIMARY)?,
            cancellation: runtime.cancellation(),
            service: Rc::downgrade(&service),
            compiler: self.build_tool_environment.borrow().upgrade()?,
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
            let (path, text, filesystem) = poll_in_frame(&frame, &runtime, async {
                selection.read(&runtime).await.map_err(capture_error)
            })
            .await?;
            Ok(Box::new(CapturedBuildToolSource {
                frame,
                path,
                text,
                filesystem,
            }) as Box<dyn RuntimeBuildToolSource>)
        }))
    }
}

struct CapturedBuildToolSource {
    frame: Weak<ForegroundBuildToolFrame>,
    path: PathBuf,
    text: String,
    filesystem: runmat_filesystem::CapturedReadScope,
}

impl RuntimeBuildToolSource for CapturedBuildToolSource {
    fn path(&self) -> &Path {
        &self.path
    }

    fn text(&self) -> &str {
        &self.text
    }

    fn compile(
        self: Box<Self>,
        runtime: RuntimeContext,
    ) -> Result<
        RuntimeServiceFuture<Result<Box<dyn RuntimeCompiledBuildFile>, RuntimeError>>,
        RuntimeError,
    > {
        let Self {
            frame,
            path,
            text,
            filesystem,
        } = *self;
        let selected = frame.upgrade().ok_or_else(frame_required)?;
        selected.check(&runtime)?;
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
                .with_captured_path(path, filesystem);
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
