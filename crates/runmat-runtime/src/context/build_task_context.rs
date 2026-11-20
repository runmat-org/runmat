//! Runner-issued class snapshots for one original selected build task.

use super::RuntimeContext;
use crate::class_registry::{ClassRegistration, RuntimeClass, RuntimeProperty};
use crate::execution::{object, object_array, RootedValue};
use crate::{BuiltinResult, RuntimeError};
use runmat_types::{ClassIdentity, MemberAccess, StaticClassIdentity};
use runmat_value::{HandleRef, StringArray, Value};

const CONTEXT: StaticClassIdentity = StaticClassIdentity::new("matlab.buildtool.TaskContext");
const PLAN: StaticClassIdentity = StaticClassIdentity::new("matlab.buildtool.Plan");
const TASK: StaticClassIdentity = StaticClassIdentity::new("matlab.buildtool.Task");
static REGISTRATION: ClassRegistration = ClassRegistration::new(CONTEXT);

pub(crate) fn is_installed_build_task_snapshot_class(class: &ClassIdentity) -> bool {
    [CONTEXT, PLAN, TASK]
        .into_iter()
        .any(|identity| class.is(identity))
        && crate::class_registry::is_registered_builtin_class(class)
}

pub struct BuildTaskSnapshot<'a> {
    pub name: &'a str,
    pub description: &'a str,
    pub dependencies: &'a [&'a str],
}

pub struct BuildPlanSnapshot<'a> {
    pub root_folder: &'a str,
    pub defaults: &'a [&'a str],
    pub tasks: &'a [BuildTaskSnapshot<'a>],
}

impl RuntimeContext {
    /// Construct a real TaskContext handle with read-only Plan and Task
    /// snapshots. These values are descriptive and grant no task or filesystem
    /// authority. Core independently admits the actual retained callback.
    pub fn prepare_build_task_context(
        &self,
        source: &crate::source_context::SelectedProgramSourceOwner,
        binding: runmat_execution::FunctionBindingOrigin,
        plan: BuildPlanSnapshot<'_>,
        task: usize,
    ) -> BuiltinResult<RootedValue> {
        if !source.is_bound_in(self)
            || self
                .program_revision()
                .and_then(|r| r.identity_digest().ok())
                != Some(binding.program)
            || task >= plan.tasks.len()
        {
            return Err(invalid(
                "build task does not belong to this selected source",
            ));
        }
        super::host_allocation::require_unbounded_workspace(
            Some(self),
            "selected build task",
            "task snapshots require unrestricted workspace",
        )?;
        let _guard = self.enter();
        ensure_classes(self)?;
        let mut tasks = object_array::ObjectArrayConstruction::new(
            Some(self),
            object_array::Class::Name(TASK.display_name()),
            plan.tasks.len(),
            &[1, plan.tasks.len()],
            std::iter::empty(),
            true,
        )?;
        let mut selected = None;
        for (index, record) in plan.tasks.iter().enumerate() {
            if self.is_cancelled() {
                return Err(crate::execution::ExecutionServiceError::Cancelled
                    .into_runtime_error_in_context(Some(self)));
            }
            let value = fields(
                self,
                TASK,
                &[
                    ("Name", Value::string(record.name)),
                    ("Description", Value::string(record.description)),
                    ("Dependencies", string_row(record.dependencies)?),
                ],
            )?;
            tasks.push(value.value().clone())?;
            if index == task {
                selected = Some(value);
            }
        }
        let selected = selected.ok_or_else(|| invalid("build task snapshot disappeared"))?;
        let tasks = tasks.finish()?;
        let plan = fields(
            self,
            PLAN,
            &[
                ("RootFolder", Value::string(plan.root_folder)),
                ("DefaultTasks", string_row(plan.defaults)?),
                ("Tasks", tasks.value().clone()),
            ],
        )?;
        let context = fields(
            self,
            CONTEXT,
            &[
                ("Task", selected.value().clone()),
                ("Plan", plan.value().clone()),
            ],
        )?;
        let root = runmat_gc::gc_allocate_rooted(context.value().clone())
            .map_err(|error| invalid(format!("cannot allocate TaskContext handle: {error}")))?;
        RootedValue::in_context(
            Value::HandleObject(HandleRef {
                class_name: CONTEXT.into(),
                target: root.handle(),
                valid: true,
            }),
            self,
        )
    }
}

fn fields(
    runtime: &RuntimeContext,
    class: StaticClassIdentity,
    values: &[(&str, Value)],
) -> BuiltinResult<RootedValue> {
    object::construct_object_from_borrowed_fields(
        Some(runtime),
        class.display_name(),
        values.iter().map(|(name, value)| (*name, value)),
    )
}

fn string_row(names: &[&str]) -> BuiltinResult<Value> {
    let names = names
        .iter()
        .map(|name| (*name).to_owned())
        .collect::<Vec<_>>();
    let shape = vec![1, names.len()];
    StringArray::new(names, shape)
        .map(Value::StringArray)
        .map_err(invalid)
}

fn ensure_classes(runtime: &RuntimeContext) -> BuiltinResult<()> {
    use crate::class_registry::{
        get_class, issue_builtin_class_in_context, register_builtin_class,
    };
    for class in [CONTEXT, PLAN, TASK].map(StaticClassIdentity::owned) {
        if get_class(&class).is_some() && issue_builtin_class_in_context(runtime, &class).is_none()
        {
            return Err(invalid(
                "a selected source class conflicts with the build task snapshot",
            ));
        }
    }
    REGISTRATION.ensure(|| {
        for (identity, parent, fields) in [
            (TASK, None, &["Name", "Description", "Dependencies"][..]),
            (PLAN, None, &["RootFolder", "DefaultTasks", "Tasks"][..]),
            (
                CONTEXT,
                Some(runmat_types::standard::HANDLE.owned()),
                &["Task", "Plan"][..],
            ),
        ] {
            register_builtin_class(
                identity,
                RuntimeClass {
                    name: identity.owned(),
                    display: None,
                    parent,
                    properties: fields
                        .iter()
                        .map(|name| {
                            let name = runmat_types::MemberName((*name).to_owned());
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
                    events: Default::default(),
                    methods: Default::default(),
                },
            );
        }
    });
    for class in [CONTEXT, PLAN, TASK].map(StaticClassIdentity::owned) {
        if issue_builtin_class_in_context(runtime, &class).is_none() {
            return Err(invalid("the build task snapshot class is unavailable"));
        }
    }
    Ok(())
}

fn invalid(message: impl Into<String>) -> RuntimeError {
    crate::build_runtime_error(message)
        .with_identifier("RunMat:BuildTool:TaskContext")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}
