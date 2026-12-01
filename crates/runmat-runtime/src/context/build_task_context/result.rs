//! Language values from the original executor's serial build observations.

use super::{fields, object_array, RuntimeContext};
use crate::builtins::duration::{duration_object_from_days_tensor, DEFAULT_DURATION_FORMAT};
use crate::class_registry::{ClassRegistration, RuntimeClass, RuntimeProperty};
use crate::execution::RootedValue;
use crate::{BuiltinResult, RuntimeError};
use runmat_types::standard::{
    BUILD_RESULT, BUILD_TASK_RESULT, BUILD_TASK_SKIP_REASON, BUILD_TASK_SKIP_REASON_MEMBERS,
};
use runmat_types::{MemberAccess, MemberName, StaticClassIdentity};
use runmat_value::{Tensor, Value};
use std::time::Duration;

/// The actual state observed by the serial executor. Keep a halted build
/// distinct from a failed graph dependency in the execution receipt.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BuildTaskResultState {
    Completed,
    Failed,
    UserRequested,
    /// Incremental build: inputs, outputs and the task are unchanged since
    /// the last successful run.
    UpToDate,
    DependencyFailed,
    NotRunAfterFailure,
}

#[doc(hidden)]
pub struct BuildTaskResultView<'a> {
    pub name: &'a str,
    pub duration: Duration,
    pub state: BuildTaskResultState,
}

impl RuntimeContext {
    /// Materialize the runner-issued result of a selected serial build. The
    /// execution owner retains the original error; the MATLAB value exposes
    /// the documented logical failure and duration projections.
    #[doc(hidden)]
    pub fn prepare_selected_build_result<'a>(
        &self,
        source: &crate::source_context::SelectedProgramSourceOwner,
        duration: Duration,
        tasks: impl ExactSizeIterator<Item = BuildTaskResultView<'a>> + Clone,
    ) -> BuiltinResult<RootedValue> {
        if !source.is_issued_in(self) {
            return Err(unavailable(
                "the build result belongs to another or ended session",
            ));
        }
        super::super::host_allocation::require_unbounded_workspace(
            Some(self),
            "selected build result",
            "build result values require unrestricted workspace",
        )?;
        for task in tasks.clone() {
            super::check_cancellation(self)?;
            if task.name.is_empty()
                || task.duration > duration
                || (skip_member(task.state).is_some() && !task.duration.is_zero())
            {
                return Err(unavailable("invalid observed task name or timing"));
            }
        }
        let _scope = self.enter();
        ensure_classes(self)?;
        let count = tasks.len();
        let mut rows = object_array::ObjectArrayConstruction::new(
            Some(self),
            object_array::Class::Name(BUILD_TASK_RESULT.display_name()),
            count,
            &[1, count],
            std::iter::empty(),
            true,
        )?;
        let mut failed = false;
        for task in tasks {
            super::check_cancellation(self)?;
            let task_failed = task.state == BuildTaskResultState::Failed;
            failed |= task_failed;
            let skip = skip_member(task.state);
            let reason = match skip {
                Some(member) => crate::object::resolve::enumeration_value_in(
                    Some(self),
                    &BUILD_TASK_SKIP_REASON.owned(),
                    member,
                )?,
                None => object_array::ObjectArrayConstruction::new(
                    Some(self),
                    object_array::Class::Name(BUILD_TASK_SKIP_REASON.display_name()),
                    0,
                    &[0, 0],
                    std::iter::empty(),
                    true,
                )?
                .finish()?,
            };
            let row = fields(
                self,
                BUILD_TASK_RESULT,
                &[
                    ("Name", Value::string(task.name)),
                    ("Failed", Value::Bool(task_failed)),
                    ("Skipped", Value::Bool(skip.is_some())),
                    ("SkipReason", reason.value().clone()),
                    (
                        "UpToDate",
                        Value::Bool(task.state == BuildTaskResultState::UpToDate),
                    ),
                    ("Duration", scalar_duration(self, task.duration)?),
                ],
            )?;
            rows.push(row.value().clone())?;
        }
        let rows = rows.finish()?;
        super::check_cancellation(self)?;
        fields(
            self,
            BUILD_RESULT,
            &[
                ("Failed", Value::Bool(failed)),
                ("Duration", scalar_duration(self, duration)?),
                ("TaskResults", rows.value().clone()),
            ],
        )
    }
}

fn scalar_duration(runtime: &RuntimeContext, value: Duration) -> BuiltinResult<Value> {
    // Pass elapsed wall-clock time through the canonical duration scalar,
    // whose backing unit is days rather than seconds.
    let days =
        Tensor::new(vec![value.as_secs_f64() / 86_400.0], vec![1, 1]).map_err(unavailable)?;
    duration_object_from_days_tensor(Some(runtime), days, DEFAULT_DURATION_FORMAT)
}

fn skip_member(state: BuildTaskResultState) -> Option<&'static str> {
    match state {
        BuildTaskResultState::UserRequested => Some("UserRequested"),
        BuildTaskResultState::UpToDate => Some("UpToDate"),
        // The public enum classifies skips caused by failure. The serial
        // receipt retains whether the failed task was a graph prerequisite.
        BuildTaskResultState::DependencyFailed | BuildTaskResultState::NotRunAfterFailure => {
            Some("DependencyFailed")
        }
        _ => None,
    }
}

fn ensure_classes(runtime: &RuntimeContext) -> BuiltinResult<()> {
    use crate::class_registry::{get_class, issue_builtin_class_in_context};
    for (class, registration, properties) in [
        (
            BUILD_RESULT,
            &RESULT,
            &["Failed", "Duration", "TaskResults"][..],
        ),
        (
            BUILD_TASK_RESULT,
            &TASK,
            &[
                "Name",
                "Failed",
                "Skipped",
                "SkipReason",
                "UpToDate",
                "Duration",
            ][..],
        ),
        (BUILD_TASK_SKIP_REASON, &REASON, &[][..]),
    ] {
        let identity = class.owned();
        if get_class(&identity).is_some()
            && issue_builtin_class_in_context(runtime, &identity).is_none()
        {
            return Err(unavailable(
                "a selected source class conflicts with the build result",
            ));
        }
        registration.ensure(|| register_class(class, properties));
        if issue_builtin_class_in_context(runtime, &identity).is_none() {
            return Err(unavailable(
                "the selected build result class is unavailable",
            ));
        }
    }
    Ok(())
}

static RESULT: ClassRegistration = ClassRegistration::new(BUILD_RESULT);
static TASK: ClassRegistration = ClassRegistration::new(BUILD_TASK_RESULT);
static REASON: ClassRegistration = ClassRegistration::new(BUILD_TASK_SKIP_REASON);

fn register_class(class: StaticClassIdentity, properties: &[&str]) {
    crate::class_registry::register_builtin_class(
        class,
        RuntimeClass {
            display: None,
            events: Default::default(),
            name: class.owned(),
            parent: None,
            methods: Default::default(),
            properties: properties
                .iter()
                .map(|name| {
                    let name = MemberName((*name).to_owned());
                    (
                        name.clone(),
                        RuntimeProperty {
                            name,
                            display: None,
                            is_static: false,
                            is_constant: false,
                            is_dependent: false,
                            get_access: MemberAccess::Public,
                            set_access: MemberAccess::Private,
                            default_value: None,
                        },
                    )
                })
                .collect(),
        },
    );
    if class == BUILD_TASK_SKIP_REASON {
        crate::class_registry::register_class_enumerations(
            &class.owned(),
            BUILD_TASK_SKIP_REASON_MEMBERS.map(str::to_owned),
        );
    }
}

fn unavailable(message: impl Into<String>) -> RuntimeError {
    crate::build_runtime_error(message)
        .with_identifier("RunMat:BuildTool:ResultUnavailable")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}
