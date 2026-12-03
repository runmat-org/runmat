use std::cell::RefCell;
use std::rc::Rc;

mod invocation;
mod retained;
mod build_plan;
#[cfg(not(target_arch = "wasm32"))]
pub(in crate::session) use build_plan::BuildFileGuard;
#[cfg(not(target_arch = "wasm32"))]
mod build_tool;

use runmat_execution::FunctionBindingOrigin;
use runmat_runtime::context::{RuntimeContext, RuntimeProgramCallable, RuntimeProgramService};

use crate::ExecutableUnit;

#[derive(Default)]
pub(super) struct SessionProgramService {
    active: RefCell<Vec<ActiveProgram>>,
    retained: RefCell<retained::RetainedPrograms>,
    build_file_authoring: RefCell<Option<Rc<build_plan::BuildFileAuthoring>>>,
    #[cfg(not(target_arch = "wasm32"))]
    build_tool_frame: RefCell<Option<Rc<build_tool::ForegroundBuildToolFrame>>>,
    #[cfg(not(target_arch = "wasm32"))]
    build_tool_environment: RefCell<std::rc::Weak<super::dynamic::DynamicFunctionEnvironment>>,
    /// Plans of the tasks whose actions are running, innermost last.
    #[cfg(not(target_arch = "wasm32"))]
    running_task_plans: RefCell<Vec<build_tool::RunningTaskPlan>>,
}

struct ActiveProgram {
    unit: ExecutableUnit,
    build: Option<build_plan::ActiveBuildFile>,
}

impl SessionProgramService {
    pub(super) fn enter(self: &Rc<Self>, unit: &ExecutableUnit) -> ActiveProgramGuard {
        self.push(unit, None)
    }

    pub(super) fn enter_exact_execution(
        self: &Rc<Self>,
        unit: &ExecutableUnit,
        runtime: &RuntimeContext,
        registry: &runmat_vm::FunctionRegistry,
    ) -> Result<ActiveProgramGuard, runmat_runtime::RuntimeError> {
        let selected = self.build_file_authoring.borrow();
        let build = selected
            .as_ref()
            .filter(|entry| entry.matches(unit))
            .map(|entry| {
                let owner = unit.selected_source_owner(runtime).map_err(program_error)?;
                Ok::<_, runmat_runtime::RuntimeError>(build_plan::ActiveBuildFile {
                    selected: Rc::clone(entry),
                    owner,
                    registry: registry.clone(),
                })
            })
            .transpose()?;
        Ok(self.push(unit, build))
    }

    fn push(
        self: &Rc<Self>,
        unit: &ExecutableUnit,
        build: Option<build_plan::ActiveBuildFile>,
    ) -> ActiveProgramGuard {
        self.active.borrow_mut().push(ActiveProgram {
            unit: unit.clone(),
            build,
        });
        ActiveProgramGuard {
            service: Rc::clone(self),
        }
    }
}

impl RuntimeProgramService for SessionProgramService {
    #[cfg(not(target_arch = "wasm32"))]
    fn load_build_plan(
        &self,
        runtime: RuntimeContext,
        file_or_folder: Option<std::path::PathBuf>,
    ) -> Result<
        runmat_runtime::context::RuntimeServiceFuture<
            runmat_runtime::BuiltinResult<runmat_runtime::execution::RootedValue>,
        >,
        runmat_runtime::RuntimeError,
    > {
        self.load_foreground_build_plan(runtime, file_or_folder)
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn run_build_plan(
        &self,
        runtime: RuntimeContext,
        plan: &runmat_value::Value,
        requested: Vec<String>,
        options: runmat_runtime::context::RuntimeBuildPlanRunOptions,
    ) -> Result<
        runmat_runtime::context::RuntimeServiceFuture<
            runmat_runtime::BuiltinResult<runmat_runtime::execution::RootedValue>,
        >,
        runmat_runtime::RuntimeError,
    > {
        self.run_foreground_build_plan(runtime, plan, requested, options)
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn is_selected_build_tool_command(
        &self,
        runtime: &RuntimeContext,
        source: runmat_runtime::source_context::RuntimeSourceRef,
        span: runmat_types::Span,
        word_count: usize,
    ) -> bool {
        self.build_tool_command_at(runtime, source, span, word_count)
            .is_some()
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn invoke_selected_build_tool_command(
        &self,
        runtime: RuntimeContext,
        source: runmat_runtime::source_context::RuntimeSourceRef,
        span: runmat_types::Span,
        words: Vec<String>,
    ) -> Option<
        runmat_runtime::context::RuntimeServiceFuture<
            Result<runmat_runtime::execution::RootedValueSequence, runmat_runtime::RuntimeError>,
        >,
    > {
        self.foreground_build_tool_command(runtime, source, span, words)
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn capture_build_tool_source(
        &self,
        runtime: RuntimeContext,
        explicit: Option<std::path::PathBuf>,
    ) -> Result<
        runmat_runtime::context::RuntimeServiceFuture<
            Result<
                Box<dyn runmat_runtime::context::RuntimeBuildToolSource>,
                runmat_runtime::RuntimeError,
            >,
        >,
        runmat_runtime::RuntimeError,
    > {
        self.capture_from_foreground_build_tool(runtime, explicit)
    }

    fn admit_build_task_actions(
        &self,
        runtime: &RuntimeContext,
        actions: &[&runmat_value::Value],
    ) -> Result<Vec<runmat_runtime::execution::RootedValue>, runmat_runtime::RuntimeError> {
        let build = self
            .active
            .borrow()
            .last()
            .and_then(|entry| entry.build.clone())
            .ok_or_else(build_plan::build_file_required)?;
        build.admit_actions(runtime, actions)
    }

    fn validate_build_plan_edit(
        &self,
        runtime: &RuntimeContext,
        original: &runmat_value::Value,
        proposal: &runmat_value::Value,
    ) -> Result<bool, runmat_runtime::RuntimeError> {
        #[cfg(not(target_arch = "wasm32"))]
        if self.validate_loaded_build_plan_edit(runtime, original, proposal)? {
            return Ok(true);
        }
        let build = self
            .active
            .borrow()
            .last()
            .and_then(|entry| entry.build.clone());
        match build {
            Some(build) => build
                .validate_edit(runtime, original, proposal)
                .map(|()| true),
            None if self.build_file_authoring.borrow().is_none() => Ok(false),
            None => Err(build_plan::build_file_required()),
        }
    }

    fn author_build_plan(
        &self,
        runtime: &RuntimeContext,
        functions: Option<&runmat_value::Value>,
    ) -> Result<Option<runmat_runtime::execution::RootedValue>, runmat_runtime::RuntimeError> {
        let build = self
            .active
            .borrow()
            .last()
            .and_then(|entry| entry.build.clone());
        match build {
            Some(build) => build.author(runtime, functions).map(Some),
            None if functions.is_none() && self.build_file_authoring.borrow().is_none() => Ok(None),
            None => Err(build_plan::build_file_required()),
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn inspect_standalone_build_plan(
        &self,
        runtime: RuntimeContext,
    ) -> Option<
        runmat_runtime::context::RuntimeServiceFuture<
            runmat_runtime::BuiltinResult<runmat_runtime::context::StandaloneBuildPlanLocation>,
        >,
    > {
        Some(Box::pin(build_plan::standalone_location(runtime)))
    }

    fn freeze_executable(
        &self,
        origin: FunctionBindingOrigin,
        invocation_revision: &runmat_execution::ProgramRevision,
    ) -> Result<runmat_execution::ExecutableUnitEnvelope, runmat_runtime::RuntimeError> {
        let active = self.active.borrow();
        let caller = active
            .last()
            .map(|entry| &entry.unit)
            .ok_or_else(|| program_error("no executable is active"))?;
        if &caller.revision().program_revision != invocation_revision {
            return Err(program_error(
                "invocation revision differs from its active original product",
            ));
        }
        self.resolve(caller, origin)?
            .portable_envelope_for_function(origin.function)
            .map_err(program_error)
    }

    fn freeze_bound_callable(
        &self,
        origin: FunctionBindingOrigin,
        display_name: &str,
    ) -> Result<RuntimeProgramCallable, runmat_runtime::RuntimeError> {
        let active = self.active.borrow();
        let caller = active
            .last()
            .map(|entry| &entry.unit)
            .ok_or_else(|| program_error("no executable is active"))?;
        let unit = self.resolve(caller, origin)?;
        let function = unit
            .local_function_for_origin(origin)
            .map_err(program_error)?
            .ok_or_else(|| program_error("original callable is absent"))?;
        let bytecode = unit
            .functions()
            .get(function)
            .ok_or_else(|| program_error("active executable callable bytecode is absent"))?;
        if bytecode.display_name != display_name {
            return Err(program_error(format!(
                "callable name `{display_name}` does not match active function `{}`",
                bytecode.display_name
            )));
        }
        let executable_source_digest = unit
            .revision()
            .source_digest
            .parse::<runmat_execution::Digest>()
            .map_err(|error| program_error(format!("invalid executable source digest: {error}")))?;
        let executable = unit
            .portable_envelope_for_function(origin.function)
            .map_err(program_error)?;
        Ok(RuntimeProgramCallable {
            owner_identity: unit.source().owner_identity.clone(),
            display_name: display_name.to_string(),
            source_digest: runmat_execution::Digest::sha256(unit.source().text.as_bytes()),
            executable_source_digest,
            executable,
        })
    }
}

pub(super) struct ActiveProgramGuard {
    service: Rc<SessionProgramService>,
}

impl Drop for ActiveProgramGuard {
    fn drop(&mut self) {
        self.service
            .active
            .borrow_mut()
            .pop()
            .expect("active program guard stack is balanced");
    }
}

fn program_error(message: impl Into<String>) -> runmat_runtime::RuntimeError {
    runmat_runtime::build_runtime_error(message.into())
        .with_identifier("RunMat:ProgramProduct")
        .build()
}

#[cfg(test)]
mod tests;
