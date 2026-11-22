//! Connect the language constructor and returned value to one live BuildFile.

use super::{RuntimeContext, SessionProgramService};
#[cfg(not(target_arch = "wasm32"))]
use crate::build_tool::SelectedBuildPlan;
use crate::build_tool::{AdmittedBuildTaskFunction, SelectedBuildFile, SelectedBuildPlanAuthoring};
use crate::ExecutableUnit;
use runmat_runtime::{
    execution::RootedValue, source_context::SelectedProgramSourceOwner, RuntimeError,
};
use runmat_value::Value;
use std::{cell::RefCell, rc::Rc};

/// Inspect only the provider and CWD admitted by this ordinary interpreter.
/// An unavailable scan cannot change the Plan's descriptive root or make
/// an apparent empty Project. No project is opened during construction.
#[cfg(not(target_arch = "wasm32"))]
pub(super) async fn standalone_location(
    runtime: RuntimeContext,
) -> runmat_runtime::BuiltinResult<runmat_runtime::context::StandaloneBuildPlanLocation> {
    use crate::build_tool::{
        check_task_admission, probe_standalone_folder, require_task_admission_workspace,
    };
    use runmat_runtime::context::StandaloneBuildPlanLocation;
    use runmat_types::EffectKind;
    use std::path::Path;

    let root_error = |error: std::io::Error| {
        runmat_runtime::build_runtime_error(format!("cannot read the Plan root folder: {error}"))
            .with_identifier("RunMat:buildplan:RootFolderUnavailable")
            .with_builtin("buildplan")
            .build()
    };
    let selected = runtime.scope(async {
        require_task_admission_workspace(&runtime)?;
        check_task_admission(&runtime)?;
        for effect in [EffectKind::EnvironmentRead, EffectKind::FilesystemRead] {
            runtime
                .service_ports()
                .require_selected_local_effect(effect)?;
        }
        let (filesystem, _) =
            runmat_filesystem::CapturedReadScope::capture_selected(&[Path::new(".")], None)
                .map_err(root_error)?;
        filesystem
            .run(async {
                let root = runmat_filesystem::current_dir().map_err(root_error)?;
                let project = probe_standalone_folder(&root, &filesystem, &runtime)
                    .await?
                    .language_projection();
                check_task_admission(&runtime)?;
                Ok::<_, RuntimeError>(StandaloneBuildPlanLocation { root, project })
            })
            .await
            .map_err(root_error)?
    });
    runtime
        .cpu_cooperation()
        .await_cancellable(selected)
        .await
        .map_err(|error| error.into_runtime_error_in_context(Some(&runtime)))?
}

pub(super) struct BuildFileAuthoring {
    file: SelectedBuildFile,
    drafts: RefCell<Vec<SelectedBuildPlanAuthoring>>,
    explicit_actions: RefCell<Vec<AdmittedBuildTaskFunction>>,
    #[cfg(not(target_arch = "wasm32"))]
    interpreter: std::cell::OnceCell<Rc<super::build_tool::RetainedBuildToolChild>>,
}

impl BuildFileAuthoring {
    pub(super) fn matches(&self, unit: &ExecutableUnit) -> bool {
        // `ExecutableUnit::clone` keeps the same immutable compiler source
        // owner. Revision equality alone does not select a host capture.
        std::ptr::eq(self.file.executable().source(), unit.source())
            && std::ptr::eq(self.file.executable().functions(), unit.functions())
    }
}

#[derive(Clone)]
pub(super) struct ActiveBuildFile {
    pub(super) selected: Rc<BuildFileAuthoring>,
    pub(super) owner: SelectedProgramSourceOwner,
    pub(super) registry: runmat_vm::FunctionRegistry,
}

impl ActiveBuildFile {
    pub(super) fn admit_actions(
        &self,
        runtime: &RuntimeContext,
        values: &[&Value],
    ) -> Result<Vec<RootedValue>, RuntimeError> {
        self.check_runtime(runtime)?;
        let actions = values
            .iter()
            .map(|value| {
                self.selected.file.admit_explicit_task_action(
                    runtime,
                    &self.owner,
                    &self.registry,
                    value,
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        self.check_runtime(runtime)?;
        let callbacks = actions
            .iter()
            .map(|action| action.callback().clone())
            .collect();
        self.selected.explicit_actions.borrow_mut().extend(actions);
        Ok(callbacks)
    }

    fn check_runtime(&self, runtime: &RuntimeContext) -> Result<(), RuntimeError> {
        crate::build_tool::check_task_admission(runtime)?;
        crate::build_tool::require_task_admission_workspace(runtime)?;
        let primary = runtime.program_source_id(runmat_types::ProgramSourceId(0));
        if !self.owner.is_bound_in(runtime)
            || primary.is_none()
            || runmat_runtime::source_context::current_source_info().and_then(|info| info.source_id)
                != primary
        {
            return Err(build_file_required());
        }
        Ok(())
    }

    pub(super) fn validate_edit(
        &self,
        runtime: &RuntimeContext,
        original: &Value,
        proposal: &Value,
    ) -> Result<(), RuntimeError> {
        self.check_runtime(runtime)?;
        let drafts = self.selected.drafts.borrow();
        self.selected
            .matching_draft(runtime, original, &drafts)?
            .finalize(
                runtime,
                proposal,
                &drafts,
                &self.selected.explicit_actions.borrow(),
            )?;
        Ok(())
    }

    pub(super) fn author(
        &self,
        runtime: &RuntimeContext,
        functions: Option<&Value>,
    ) -> Result<RootedValue, RuntimeError> {
        self.check_runtime(runtime)?;
        let selected = if let Some(functions) = functions {
            let functions = RootedValue::in_context(functions.clone(), runtime)?;
            self.selected.file.admit_task_functions(
                runtime,
                &self.owner,
                &self.registry,
                functions,
            )?
        } else {
            self.selected
                .file
                .admit_empty_task_list(runtime, &self.owner)?
        };
        let draft = selected.begin_plan_authoring(runtime)?;
        draft.finalize(runtime, draft.value().value(), &[], &[])?;
        let output = draft.value().clone();
        self.selected.drafts.borrow_mut().push(draft);
        Ok(output)
    }
}

impl BuildFileAuthoring {
    fn matching_draft<'a>(
        &self,
        runtime: &RuntimeContext,
        value: &Value,
        drafts: &'a [SelectedBuildPlanAuthoring],
    ) -> Result<&'a SelectedBuildPlanAuthoring, RuntimeError> {
        for draft in drafts.iter().rev() {
            if runtime.matches_authored_build_plan(draft.value().value(), value)? {
                return Ok(draft);
            }
        }
        Err(runmat_runtime::build_runtime_error(
            "the Plan was not authored in the selected BuildFile invocation",
        )
        .with_identifier("RunMat:buildplan:ReturnedPlan")
        .build())
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn finalize(
        &self,
        runtime: &RuntimeContext,
        value: &Value,
    ) -> Result<SelectedBuildPlan, RuntimeError> {
        crate::build_tool::check_task_admission(runtime)?;
        let drafts = self.drafts.borrow();
        self.matching_draft(runtime, value, &drafts)?.finalize(
            runtime,
            value,
            &drafts,
            &self.explicit_actions.borrow(),
        )
    }
}

impl SessionProgramService {
    #[cfg(not(target_arch = "wasm32"))]
    pub(in crate::session) fn resolve_loaded_build_plan(
        &self,
        runtime: &RuntimeContext,
        plan: &Value,
    ) -> Result<Option<(SelectedBuildFile, SelectedBuildPlan)>, RuntimeError> {
        self.select_retained_build_plan(runtime, plan)
            .map(|selection| selection.map(|(owner, graph)| (owner.file.clone(), graph)))
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn select_retained_build_plan(
        &self,
        runtime: &RuntimeContext,
        plan: &Value,
    ) -> Result<Option<(Rc<BuildFileAuthoring>, SelectedBuildPlan)>, RuntimeError> {
        let Some(owner) = runtime.retained_loaded_build_plan::<BuildFileAuthoring>(plan)? else {
            return Ok(None);
        };
        let current = owner.finalize(runtime, plan)?;
        Ok(Some((owner, current)))
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn validate_loaded_build_plan_edit(
        &self,
        runtime: &RuntimeContext,
        original: &Value,
        proposal: &Value,
    ) -> Result<bool, RuntimeError> {
        let Some(owner) = runtime.retained_loaded_build_plan::<BuildFileAuthoring>(original)?
        else {
            return Ok(false);
        };
        let successor = runtime
            .retained_loaded_build_plan::<BuildFileAuthoring>(proposal)?
            .ok_or_else(build_file_required)?;
        if !Rc::ptr_eq(&owner, &successor) {
            return Err(build_file_required());
        }
        owner.finalize(runtime, proposal)?;
        Ok(true)
    }
    #[cfg(not(target_arch = "wasm32"))]
    pub(in crate::session) fn can_select_foreground_build_file(&self) -> bool {
        self.build_file_authoring.borrow().is_none() && self.active.borrow().is_empty()
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(in crate::session) fn select_build_file(
        self: &Rc<Self>,
        file: &SelectedBuildFile,
    ) -> Result<BuildFileGuard, RuntimeError> {
        if file.captured_path().is_none() || !self.can_select_foreground_build_file() {
            return Err(build_file_required());
        }
        let selected = Rc::new(BuildFileAuthoring {
            file: file.clone(),
            drafts: RefCell::new(Vec::new()),
            explicit_actions: RefCell::new(Vec::new()),
            interpreter: std::cell::OnceCell::new(),
        });
        self.build_file_authoring
            .replace(Some(Rc::clone(&selected)));
        Ok(BuildFileGuard {
            service: Rc::clone(self),
            selected,
        })
    }

    pub(in crate::session) fn is_authoring_build_file(&self, unit: &ExecutableUnit) -> bool {
        self.build_file_authoring
            .borrow()
            .as_ref()
            .is_some_and(|entry| entry.matches(unit))
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub(in crate::session) struct BuildFileGuard {
    service: Rc<SessionProgramService>,
    selected: Rc<BuildFileAuthoring>,
}

#[cfg(not(target_arch = "wasm32"))]
impl BuildFileGuard {
    pub(in crate::session) fn finish(
        self,
        runtime: &RuntimeContext,
        value: &Value,
    ) -> Result<SelectedBuildPlan, RuntimeError> {
        self.selected.finalize(runtime, value)
    }

    pub(in crate::session) fn finish_loaded(
        self,
        runtime: &RuntimeContext,
        value: &Value,
    ) -> Result<RootedValue, RuntimeError> {
        let graph = self.selected.finalize(runtime, value)?;
        // The stored drafts were authored before this token existed. They
        // retain root/callback receipts without retaining a copy of the token.
        let lease = runmat_value::BuildPlanSourceLease::from_retained_owner(
            graph.source_owner().session_lease(),
            Rc::clone(&self.selected),
        );
        runtime.attach_loaded_build_plan(value, lease)
    }

    pub(super) fn finish_loaded_with_interpreter(
        self,
        runtime: &RuntimeContext,
        value: &Value,
        interpreter: Rc<super::build_tool::RetainedBuildToolChild>,
    ) -> Result<RootedValue, RuntimeError> {
        self.selected
            .interpreter
            .set(interpreter)
            .map_err(|_| build_file_required())?;
        self.finish_loaded(runtime, value)
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl BuildFileAuthoring {
    pub(super) fn retained_interpreter(
        &self,
    ) -> Option<(
        &SelectedBuildFile,
        &Rc<super::build_tool::RetainedBuildToolChild>,
    )> {
        self.interpreter.get().map(|child| (&self.file, child))
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl Drop for BuildFileGuard {
    fn drop(&mut self) {
        self.service.build_file_authoring.borrow_mut().take();
    }
}

pub(super) fn build_file_required() -> RuntimeError {
    runmat_runtime::build_runtime_error("buildplan requires the active selected BuildFile")
        .with_identifier("RunMat:buildplan:BuildFileRequired")
        .build()
}
