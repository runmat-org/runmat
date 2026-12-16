//! Runner-issued class snapshots for one original selected build task.

mod arguments;
mod builtin_tasks;
mod graph;
mod incremental;
mod mex_task;
mod pcode_task;
mod project;
mod reports;
mod result;
mod task_group;
mod worker;

pub use arguments::{
    prepare_build_task_invocation_arguments, RuntimeBuildTaskArgumentGroup,
    RuntimeBuildTaskArguments,
};
#[cfg(not(target_arch = "wasm32"))]
pub(crate) use builtin_tasks::parse_constructor as parse_builtin_task_constructor;
pub use builtin_tasks::{
    failed_test_results, run_code_issues_task, BuiltInBuildTask, CodeIssuesTaskSettings,
    TestTaskSettings,
};
#[cfg(not(target_arch = "wasm32"))]
pub(crate) use graph::{decode_show_all_tasks, plan_dependency_graph, PlanGraphTask};
pub(crate) use incremental::{decode_disable_incremental, decode_file_patterns};
pub use incremental::{expand_file_patterns, BuildTaskIncremental};
#[cfg(not(target_arch = "wasm32"))]
pub(crate) use mex_task::complete_mex_settings;
pub use mex_task::{run_mex_task, MexTaskSettings};
#[cfg(not(target_arch = "wasm32"))]
pub(crate) use pcode_task::planned_pcode_files;
pub use pcode_task::{run_pcode_task, PcodeTaskSettings};
pub use reports::write_test_task_reports;
pub use result::{BuildTaskResultState, BuildTaskResultView};
pub use task_group::AuthoredTaskGroup;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) use task_group::{
    construct as construct_task_group, construct_members as construct_task_group_members,
};
#[cfg(not(target_arch = "wasm32"))]
pub(crate) use worker::run_worker_task_action;

use super::RuntimeContext;
use crate::class_registry::{ClassRegistration, RuntimeClass, RuntimeProperty};
use crate::execution::{object, object_array, RootedValue};
use crate::{BuiltinResult, RuntimeError};
use runmat_types::{ClassIdentity, MemberAccess, StaticClassIdentity};
use runmat_value::{HandleRef, StringArray, Value};

const CONTEXT: StaticClassIdentity = StaticClassIdentity::new("matlab.buildtool.TaskContext");
const PLAN: StaticClassIdentity = runmat_types::standard::BUILD_PLAN;
const TASK: StaticClassIdentity = runmat_types::standard::BUILD_TASK;
const ACTION: StaticClassIdentity = StaticClassIdentity::new("matlab.buildtool.TaskAction");
const CALLBACK: &str = "__runmat_callback";
static REGISTRATION: ClassRegistration = ClassRegistration::new(CONTEXT);
/// The `matlab.buildtool.Task` properties, in display order.
const TASK_FIELDS: &[&str] = &[
    "Name",
    "Description",
    "Dependencies",
    "Actions",
    "Inputs",
    "Outputs",
    "DisableIncremental",
];

pub(crate) fn is_installed_build_task_snapshot_class(class: &ClassIdentity) -> bool {
    ([
        CONTEXT,
        PLAN,
        TASK,
        ACTION,
        incremental::FILES,
        incremental::FILE,
        incremental::GLOB,
        project::PROJECT,
        task_group::GROUP,
    ]
    .into_iter()
    .chain(builtin_tasks::CLASSES)
    .any(|identity| class.is(identity))
        || runmat_types::standard::is_runner_issued_build_result(class))
        && crate::class_registry::is_registered_builtin_class(class)
}

pub struct BuildTaskSnapshot<'a> {
    pub name: &'a str,
    pub description: &'a str,
    pub dependencies: &'a [&'a str],
    pub actions: &'a [&'a Value],
    pub incremental: Option<&'a BuildTaskIncremental>,
    /// The built-in task class and its settings; `None` for a plain Task.
    pub builtin: Option<&'a BuiltInBuildTask>,
}

pub struct BuildPlanSnapshot<'a> {
    pub root_folder: &'a str,
    pub defaults: &'a [&'a str],
    pub tasks: &'a [BuildTaskSnapshot<'a>],
    pub project: BuildPlanProjectProjection,
}

/// The language value that the original BuildFile observation can issue.
/// A descriptor alone does not grant a live Project handle.
pub enum BuildPlanProjectProjection {
    Unavailable,
    ConfirmedAbsent,
    #[cfg(not(target_arch = "wasm32"))]
    SelectedLocalProject(super::SelectedMatlabProject),
}

#[cfg(not(target_arch = "wasm32"))]
#[doc(hidden)]
pub struct StandaloneBuildPlanLocation {
    pub root: std::path::PathBuf,
    pub project: BuildPlanProjectProjection,
}

impl RuntimeContext {
    /// Install the original host retention on a validated authored Plan.
    /// This never changes its public class, properties, or value semantics.
    #[doc(hidden)]
    pub fn attach_loaded_build_plan(
        &self,
        authored: &Value,
        lease: runmat_value::BuildPlanSourceLease,
    ) -> BuiltinResult<RootedValue> {
        check_cancellation(self)?;
        super::host_allocation::require_unbounded_workspace(
            Some(self),
            "selected loaded Plan",
            "loaded Plan values require unrestricted workspace",
        )?;
        if !lease.is_issued_in(&self.session_lease()) {
            return Err(invalid("loaded Plan belongs to another or ended session"));
        }
        let plan = plan_object(authored)?;
        if plan.selected_class().is_some()
            || plan.has_native_payload()
            || crate::class_registry::issue_builtin_class_in_context(self, &PLAN.owned()).is_none()
        {
            return Err(invalid("expected the original unbound authored Plan"));
        }
        let mut object = plan
            .clone()
            .into_unbounded_builder()
            .map_err(|_| invalid("loaded Plan requires an ordinary value generation"))?
            .finish();
        if !object.attach_loaded_build_plan_unbounded(lease) {
            return Err(invalid("could not retain the loaded Plan source"));
        }
        RootedValue::in_context(Value::Object(object), self)
    }

    /// Recover only the exact typed Rust owner already carried by this Plan.
    /// Absence is a detached Plan, not permission to find a file by RootFolder.
    #[doc(hidden)]
    pub fn retained_loaded_build_plan<T: 'static>(
        &self,
        plan: &Value,
    ) -> BuiltinResult<Option<std::rc::Rc<T>>> {
        check_cancellation(self)?;
        let object = plan_object(plan)?;
        let Some(lease) = object.loaded_build_plan_lease() else {
            return Ok(None);
        };
        lease
            .retained_owner(&self.session_lease())
            .map(Some)
            .ok_or_else(|| invalid("loaded Plan lost its exact issuing session or source owner"))
    }

    /// Construct a real TaskContext handle with detached Plan and Task values.
    /// Core independently admits the actual retained callbacks for this task.
    pub fn prepare_build_task_context(
        &self,
        source: &crate::source_context::SelectedProgramSourceOwner,
        binding: runmat_execution::FunctionBindingOrigin,
        plan: BuildPlanSnapshot<'_>,
        task: usize,
    ) -> BuiltinResult<RootedValue> {
        let plan = self.prepare_build_plan_value(source, binding, plan)?;
        self.task_context_handle(&plan, task)
    }

    /// A TaskContext handle for task `task` of a materialized Plan.
    fn task_context_handle(&self, plan: &RootedValue, task: usize) -> BuiltinResult<RootedValue> {
        let selected = task_array(plan.value())?
            .get_linear(task)
            .ok_or_else(|| invalid("build task is absent from the selected plan"))?;
        let _guard = self.enter();
        // The Plan a task sees lists group members inside their TaskGroup,
        // as the Plan the BuildFile returned does.
        #[cfg(not(target_arch = "wasm32"))]
        let grouped = task_group::grouped_plan(self, plan.value())?;
        #[cfg(target_arch = "wasm32")]
        let grouped: Option<RootedValue> = None;
        let context_plan = grouped.as_ref().unwrap_or(plan).value().clone();
        let context = fields(
            self,
            CONTEXT,
            &[("Task", selected.clone()), ("Plan", context_plan)],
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

    /// Materialize the actual language Plan value for a retained BuildFile.
    /// Merely returning or editing a Plan cannot select a different callback.
    #[doc(hidden)]
    pub fn prepare_build_plan_value(
        &self,
        source: &crate::source_context::SelectedProgramSourceOwner,
        binding: runmat_execution::FunctionBindingOrigin,
        plan: BuildPlanSnapshot<'_>,
    ) -> BuiltinResult<RootedValue> {
        if !source.is_bound_in(self)
            || self
                .program_revision()
                .and_then(|r| r.identity_digest().ok())
                != Some(binding.program)
        {
            return Err(invalid(
                "build plan does not belong to this selected source",
            ));
        }
        self.materialize_build_plan(plan)
    }

    /// Construct an empty Plan value without granting BuildFile execution.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn empty_build_plan_at(
        &self,
        root: &str,
        project: BuildPlanProjectProjection,
    ) -> BuiltinResult<RootedValue> {
        self.materialize_build_plan(BuildPlanSnapshot {
            root_folder: root,
            defaults: &[],
            tasks: &[],
            project,
        })
    }

    fn materialize_build_plan(&self, plan: BuildPlanSnapshot<'_>) -> BuiltinResult<RootedValue> {
        super::host_allocation::require_unbounded_workspace(
            Some(self),
            "selected build plan",
            "plan values require unrestricted workspace",
        )?;
        if plan.root_folder.is_empty() {
            return Err(invalid("a Plan requires an admitted root folder"));
        }
        let _guard = self.enter();
        ensure_classes(self)?;
        let mut values = Vec::with_capacity(plan.tasks.len());
        for record in plan.tasks {
            check_cancellation(self)?;
            values.push(self.materialize_build_task(record, plan.root_folder)?);
        }
        let values = values.iter().map(RootedValue::value).collect::<Vec<_>>();
        let tasks = new_task_array(self, &values)?;
        check_cancellation(self)?;
        let project = match plan.project {
            BuildPlanProjectProjection::Unavailable => None,
            BuildPlanProjectProjection::ConfirmedAbsent => project::empty(self)?,
            #[cfg(not(target_arch = "wasm32"))]
            BuildPlanProjectProjection::SelectedLocalProject(inspection) => {
                Some(project::inspected(self, &inspection)?)
            }
        };
        plan_fields(
            self,
            Value::string(plan.root_folder),
            string_row(plan.defaults)?,
            tasks.value().clone(),
            project.as_ref().map(RootedValue::value),
        )
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn construct_selected_task(
        &self,
        actions: &[RootedValue],
        description: &str,
        dependencies: Option<&Value>,
        incremental: &BuildTaskIncremental,
        builtin: Option<&BuiltInBuildTask>,
    ) -> BuiltinResult<RootedValue> {
        super::host_allocation::require_unbounded_workspace(
            Some(self),
            "Task construction",
            "Task values require unrestricted workspace",
        )?;
        check_cancellation(self)?;
        let deps = dependencies
            .map(|value| decode_task_names(value, "Dependencies"))
            .transpose()?
            .unwrap_or_default();
        let deps = deps.iter().map(String::as_str).collect::<Vec<_>>();
        let actions = actions.iter().map(RootedValue::value).collect::<Vec<_>>();
        let _guard = self.enter();
        ensure_classes(self)?;
        self.materialize_build_task(
            &BuildTaskSnapshot {
                name: "",
                description,
                dependencies: &deps,
                actions: &actions,
                incremental: Some(incremental),
                builtin,
            },
            "",
        )
    }

    fn materialize_build_task(
        &self,
        record: &BuildTaskSnapshot<'_>,
        root: &str,
    ) -> BuiltinResult<RootedValue> {
        let actions = self.materialize_task_actions(record.actions)?;
        let declared = record.incremental.cloned().unwrap_or_default();
        let inputs = incremental::file_collection(self, root, &declared.inputs)?;
        let outputs = incremental::file_collection(self, root, &declared.outputs)?;
        let mut values = vec![
            ("Name", Value::string(record.name)),
            ("Description", Value::string(record.description)),
            ("Dependencies", string_row(record.dependencies)?),
            ("Actions", actions.value().clone()),
            ("Inputs", inputs.value().clone()),
            ("Outputs", outputs.value().clone()),
            ("DisableIncremental", Value::Bool(declared.disabled)),
        ];
        let mut _added_roots = Vec::new();
        let class = match record.builtin {
            Some(builtin) => {
                let (added, roots) = builtin.property_values(self, root)?;
                values.extend(added);
                _added_roots = roots;
                builtin.class()
            }
            None => TASK,
        };
        fields(self, class, &values)
    }

    fn materialize_task_actions(&self, callbacks: &[&Value]) -> BuiltinResult<RootedValue> {
        let mut actions = object_array::ObjectArrayConstruction::new(
            Some(self),
            object_array::Class::Name(ACTION.display_name()),
            callbacks.len(),
            &[1, callbacks.len()],
            std::iter::empty(),
            true,
        )?;
        for callback in callbacks {
            check_cancellation(self)?;
            build_task_callback_key(callback)
                .ok_or_else(|| invalid("Task actions require admitted local callables"))?;
            let callback = (**callback).clone();
            let name = Value::from(
                crate::builtins::introspection::function_handle_text::function_handle_text(
                    &callback,
                )?,
            );
            let action = fields(self, ACTION, &[("Name", name), (CALLBACK, callback)])?;
            actions.push(action.value().clone())?;
        }
        actions.finish()
    }

    /// Read one authoring draft under its original retained folder owner.
    /// The returned handles are evidence, never execution authority.
    #[doc(hidden)]
    pub fn authored_build_plan<'a>(
        &self,
        initial: &Value,
        authored: &'a Value,
    ) -> BuiltinResult<AuthoredBuildPlan<'a>> {
        if !self.matches_authored_build_plan(initial, authored)? {
            return Err(invalid(
                "the authored plan differs from its selected root owner",
            ));
        }
        let defaults = plan_object(authored)?
            .property("DefaultTasks")
            .ok_or_else(|| invalid("the authored plan has no DefaultTasks property"))?;
        let defaults = decode_task_names(defaults, "DefaultTasks")?;
        // A task group runs as its members; each member also depends on
        // the group's Dependencies.
        let (leaves, groups) = task_group::leaf_tasks(authored)?;
        let mut tasks = Vec::with_capacity(leaves.len());
        for leaf in leaves {
            check_cancellation(self)?;
            let task = leaf.task;
            let mut dependencies =
                decode_task_names(task_property(task, "Dependencies")?, "Dependencies")?;
            for name in leaf.group_dependencies {
                if !dependencies.contains(&name) {
                    dependencies.push(name);
                }
            }
            tasks.push(AuthoredBuildTask {
                name: task_name(task)?,
                description: string_scalar(task_property(task, "Description")?)
                    .ok_or_else(|| invalid("Description must be a string scalar"))?,
                dependencies,
                callbacks: action_callbacks(self, task_property(task, "Actions")?)?,
                incremental: task_incremental(task)?,
                builtin: builtin_tasks::decode(self, task)?,
            });
        }
        check_cancellation(self)?;
        graph::add_authored_output_dependencies(&mut tasks);
        Ok(AuthoredBuildPlan {
            defaults,
            tasks,
            groups,
        })
    }

    #[doc(hidden)]
    pub fn matches_authored_build_plan(
        &self,
        initial: &Value,
        authored: &Value,
    ) -> BuiltinResult<bool> {
        use crate::class_registry::issue_builtin_class_in_context;
        check_cancellation(self)?;
        if [PLAN, TASK, ACTION]
            .map(StaticClassIdentity::owned)
            .iter()
            .any(|class| issue_builtin_class_in_context(self, class).is_none())
        {
            return Err(invalid("the selected plan classes are unavailable"));
        }
        let initial = plan_object(initial)?;
        let authored = plan_object(authored)?;
        let origin = plan_root_text(initial)
            .and_then(runmat_value::Utf8Text::shared_storage_identity)
            .ok_or_else(|| invalid("plan has no retained root owner"))?;
        // Every Plan has its own immutable RootFolder allocation. A value
        // copy keeps that owner, while another Plan at the same path does not.
        Ok(plan_root_text(authored)
            .and_then(runmat_value::Utf8Text::shared_storage_identity)
            .is_some_and(|candidate| candidate == origin)
            && project::same_projection(initial.property("Project"), authored.property("Project")))
    }
}

fn plan_root_text(plan: &runmat_value::ObjectInstance) -> Option<&runmat_value::Utf8Text> {
    let Value::String(runmat_value::StringElement::Text(root)) = plan.property("RootFolder")?
    else {
        return None;
    };
    Some(root)
}

#[doc(hidden)]
pub struct AuthoredBuildPlan<'a> {
    pub defaults: Vec<String>,
    /// Every task that runs; a group's members stand in for the group.
    pub tasks: Vec<AuthoredBuildTask<'a>>,
    pub groups: Vec<AuthoredTaskGroup>,
}

#[doc(hidden)]
pub struct AuthoredBuildTask<'a> {
    pub name: &'a str,
    pub description: &'a str,
    pub dependencies: Vec<String>,
    pub callbacks: Vec<&'a Value>,
    pub incremental: BuildTaskIncremental,
    /// Set only for a task whose class is a runtime-registered built-in task
    /// class. The runner runs that class's action; no value grants it.
    pub builtin: Option<BuiltInBuildTask>,
}

/// Read a task's declared Inputs, Outputs and DisableIncremental.
fn task_incremental(task: &runmat_value::ObjectInstance) -> BuiltinResult<BuildTaskIncremental> {
    Ok(BuildTaskIncremental {
        inputs: decode_file_patterns(task_property(task, "Inputs")?, "Inputs")?,
        outputs: decode_file_patterns(task_property(task, "Outputs")?, "Outputs")?,
        disabled: decode_disable_incremental(task_property(task, "DisableIncremental")?)?,
    })
}

/// Identify a physically retained callable. Callers must still validate its
/// original executable authority before granting any task execution.
#[doc(hidden)]
pub fn build_task_callback_key(value: &Value) -> Option<runmat_value::CallableInstanceId> {
    match value {
        Value::BoundFunctionHandle(handle) => Some(handle.instance_id()),
        Value::Closure(closure) if closure.binding.is_some() => Some(closure.instance_id()),
        _ => None,
    }
}

fn check_cancellation(runtime: &RuntimeContext) -> BuiltinResult<()> {
    if runtime.is_cancelled() {
        return Err(crate::execution::ExecutionServiceError::Cancelled
            .into_runtime_error_in_context(Some(runtime)));
    }
    Ok(())
}

fn plan_object(value: &Value) -> BuiltinResult<&runmat_value::ObjectInstance> {
    match value {
        Value::Object(object) if object.class_name().is(PLAN) => Ok(object),
        _ => Err(invalid("expected an authored matlab.buildtool.Plan value")),
    }
}

/// A Plan's `Tasks` row. Its class is the most specific class common to its
/// tasks: Task, or one built-in task class when every task has that class.
fn new_task_array(runtime: &RuntimeContext, values: &[&Value]) -> BuiltinResult<RootedValue> {
    let family = runmat_value::BuiltinObjectArrayFamily::BuildTask;
    let class = family
        .common_class(values.iter().map(|value| Some(*value)))
        .ok_or_else(|| invalid("a Plan task must be a matlab.buildtool.Task value"))?;
    let mut tasks = object_array::ObjectArrayConstruction::new(
        Some(runtime),
        object_array::Class::BuiltinFamily(family, class),
        values.len(),
        &[1, values.len()],
        std::iter::empty(),
        true,
    )?;
    for value in values {
        check_cancellation(runtime)?;
        tasks.push((*value).clone())?;
    }
    tasks.finish()
}

fn task_array(value: &Value) -> BuiltinResult<&runmat_value::ObjectArray> {
    match plan_object(value)?.property("Tasks") {
        Some(Value::ObjectArray(tasks))
            if runmat_value::BuiltinObjectArrayFamily::BuildTask
                .leaf_class(tasks.class_name())
                .is_some() =>
        {
            Ok(tasks)
        }
        _ => Err(invalid("the selected plan has no typed task array")),
    }
}

fn task_object(value: &Value) -> BuiltinResult<&runmat_value::ObjectInstance> {
    match value {
        Value::Object(task)
            if task.class_name().is(TASK)
                || task_group::is_group(task)
                || builtin_tasks::CLASSES
                    .into_iter()
                    .any(|class| task.class_name().is(class)) =>
        {
            Ok(task)
        }
        _ => Err(invalid("expected a selected matlab.buildtool.Task value")),
    }
}

fn task_property<'a>(
    task: &'a runmat_value::ObjectInstance,
    name: &str,
) -> BuiltinResult<&'a Value> {
    task.property(name)
        .ok_or_else(|| invalid(format!("selected task has no {name} property")))
}

fn string_scalar(value: &Value) -> Option<&str> {
    match value {
        Value::String(text) => text.as_str(),
        _ => None,
    }
}

fn task_name(task: &runmat_value::ObjectInstance) -> BuiltinResult<&str> {
    string_scalar(task_property(task, "Name")?).ok_or_else(|| invalid("selected task has no name"))
}

fn task_action_callback(action: &Value) -> BuiltinResult<&Value> {
    let invalid_action = || invalid("TaskAction must retain an admitted local callable");
    let Value::Object(action) = action else {
        return Err(invalid_action());
    };
    if !action.class_name().is(ACTION) {
        return Err(invalid_action());
    }
    match action.property(CALLBACK) {
        Some(callback) if build_task_callback_key(callback).is_some() => Ok(callback),
        _ => Err(invalid_action()),
    }
}

fn task_actions_array(value: &Value) -> BuiltinResult<&runmat_value::ObjectArray> {
    let Value::ObjectArray(actions) = value else {
        return Err(invalid("Actions must be a TaskAction object array"));
    };
    if !actions.class_name().is(ACTION) || !matches!(actions.shape(), [1, _] | [_, 1] | [0, 0]) {
        return Err(invalid("Actions must be a vector of TaskAction values"));
    }
    Ok(actions)
}

fn action_callbacks<'a>(
    runtime: &RuntimeContext,
    value: &'a Value,
) -> BuiltinResult<Vec<&'a Value>> {
    let actions = task_actions_array(value)?;
    actions
        .data()
        .iter()
        .map(|action| {
            check_cancellation(runtime)?;
            task_action_callback(action)
        })
        .collect()
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn task_action_inputs<'a>(
    runtime: &RuntimeContext,
    value: &'a Value,
) -> BuiltinResult<Vec<&'a Value>> {
    match value {
        Value::ObjectArray(_) => action_callbacks(runtime, value),
        Value::Object(_) => Ok(vec![task_action_callback(value)?]),
        Value::Cell(values)
            if matches!(values.shape.as_slice(), [1, _] | [_, 1] | [0, 0])
                && values.validate_layout().is_ok() =>
        {
            values
                .data()
                .iter()
                .map(|value| {
                    check_cancellation(runtime)?;
                    build_task_callback_key(value)
                        .map(|_| value)
                        .ok_or_else(invalid_action_input)
                })
                .collect()
        }
        _ if build_task_callback_key(value).is_some() => Ok(vec![value]),
        _ => Err(invalid_action_input()),
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn invalid_action_input() -> RuntimeError {
    crate::build_runtime_error("Actions must be a live local handle, a cell vector of live local handles, or a TaskAction vector")
        .with_identifier("RunMat:buildplan:InvalidTaskActions").build()
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn plan_named_task(
    runtime: &RuntimeContext,
    plan: &Value,
    name: &str,
) -> BuiltinResult<RootedValue> {
    if task_group::split_member_name(name).is_some() {
        return RootedValue::in_context(task_group::named_member(plan, name)?.clone(), runtime);
    }
    let mut found = None;
    for task in task_array(plan)?.data() {
        check_cancellation(runtime)?;
        if task_name(task_object(task)?)? == name && found.replace(task).is_some() {
            return Err(crate::build_runtime_error(format!(
                "more than one task is named `{name}`"
            ))
            .with_identifier("RunMat:buildplan:DuplicateTaskName")
            .build());
        }
    }
    let task = found.ok_or_else(|| {
        crate::build_runtime_error(format!("no task is named `{name}`"))
            .with_identifier("RunMat:buildplan:UnknownTask")
            .build()
    })?;
    RootedValue::in_context(task.clone(), runtime)
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn validate_plan_index_receiver(
    runtime: &RuntimeContext,
    plan: &Value,
) -> BuiltinResult<()> {
    check_cancellation(runtime)?;
    plan_object(plan)?;
    if crate::class_registry::issue_builtin_class_in_context(runtime, &PLAN.owned()).is_none() {
        return Err(invalid("the selected plan class is unavailable"));
    }
    super::host_allocation::require_unbounded_workspace(
        Some(runtime),
        "Plan indexing",
        "the selected Plan indexing route requires unrestricted workspace",
    )
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn validate_task_index_receiver(
    runtime: &RuntimeContext,
    value: &Value,
) -> BuiltinResult<()> {
    check_cancellation(runtime)?;
    if crate::class_registry::issue_builtin_class_in_context(runtime, &TASK.owned()).is_none() {
        return Err(invalid("the selected task class is unavailable"));
    }
    super::host_allocation::require_unbounded_workspace(
        Some(runtime),
        "Task editing",
        "the selected Task editing route requires unrestricted workspace",
    )?;
    action_callbacks(runtime, task_property(task_object(value)?, "Actions")?)?;
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn normalize_task_edit(
    runtime: &RuntimeContext,
    value: &Value,
    key: Option<&str>,
) -> BuiltinResult<RootedValue> {
    normalize_task_with_actions(runtime, value, key, None)
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn replace_task_actions(
    runtime: &RuntimeContext,
    value: &Value,
    actions: &[RootedValue],
) -> BuiltinResult<RootedValue> {
    let callbacks = actions
        .iter()
        .map(|action| action.value())
        .collect::<Vec<_>>();
    let actions = runtime.materialize_task_actions(&callbacks)?;
    normalize_task_with_actions(runtime, value, None, Some(actions.value()))
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn task_action_count(value: &Value) -> BuiltinResult<usize> {
    Ok(task_actions_array(task_property(task_object(value)?, "Actions")?)?.len())
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn replace_task_action_at(
    runtime: &RuntimeContext,
    task: &Value,
    index: usize,
    action: &RootedValue,
) -> BuiltinResult<RootedValue> {
    let source = task_property(task_object(task)?, "Actions")?;
    let count = task_actions_array(source)?.len();
    // A singleton action property is still stored as a typed row. Generic
    // object indexing uses a scalar object carrier for that geometry.
    if index == 1 && count <= 1 {
        return replace_task_actions(runtime, task, std::slice::from_ref(action));
    }
    let replacement = runtime.materialize_task_actions(&[action.value()])?;
    let assigned = crate::indexing::object::assign_scalar_indices_in_context(
        Some(runtime),
        source.clone(),
        &[index],
        replacement.value().clone(),
    )?;
    if !matches!(task_actions_array(&assigned)?.shape(), [1, _]) {
        return Err(invalid("Actions must remain a TaskAction row"));
    }
    let assigned = RootedValue::in_context(assigned, runtime)?;
    normalize_task_with_actions(runtime, task, None, Some(assigned.value()))
}

/// MATLAB task names (R2024b and later) use letters, digits, underscores,
/// dashes and periods, of any length, and do not start with a dash.
#[cfg(not(target_arch = "wasm32"))]
fn validate_task_name(name: &str) -> BuiltinResult<()> {
    let valid = !name.is_empty()
        && !name.starts_with('-')
        && name
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '_' | '-' | '.'));
    if valid {
        Ok(())
    } else {
        Err(crate::build_runtime_error(format!(
            "invalid task name `{name}`: use letters, digits, underscores, dashes and periods, and do not start with a dash"
        ))
        .with_identifier("RunMat:buildplan:InvalidTaskName")
        .build())
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn normalize_task_with_actions(
    runtime: &RuntimeContext,
    value: &Value,
    key: Option<&str>,
    actions: Option<&Value>,
) -> BuiltinResult<RootedValue> {
    use crate::builtins::common::validation::value_text_scalar_string;
    validate_task_index_receiver(runtime, value)?;
    let task = task_object(value)?;
    let name = key.unwrap_or(task_name(task)?);
    if key.is_some() {
        validate_task_name(name)?;
    }
    if task_group::is_group(task) {
        return task_group::normalize(runtime, task, name);
    }
    let description = value_text_scalar_string(task_property(task, "Description")?)
        .ok_or_else(|| invalid("Description must be a string scalar or character row"))?;
    let dependencies = decode_task_names(task_property(task, "Dependencies")?, "Dependencies")?;
    let deps = dependencies.iter().map(String::as_str).collect::<Vec<_>>();
    let declared = task_incremental(task)?;
    // A collection keeps its own root folder; text becomes a new collection
    // that resolves against the plan root when the task runs.
    let collection =
        |property: &str, patterns: &[String]| -> BuiltinResult<(Value, Option<RootedValue>)> {
            match task_property(task, property)? {
                value if incremental::is_file_collection(value) => Ok((value.clone(), None)),
                _ => {
                    let rooted = incremental::file_collection(runtime, "", patterns)?;
                    Ok((rooted.value().clone(), Some(rooted)))
                }
            }
        };
    let (inputs, _inputs_root) = collection("Inputs", &declared.inputs)?;
    let (outputs, _outputs_root) = collection("Outputs", &declared.outputs)?;
    let mut values = vec![
        ("Name", Value::string(name)),
        ("Description", Value::string(description)),
        ("Dependencies", string_row(&deps)?),
        (
            "Actions",
            actions.unwrap_or(task_property(task, "Actions")?).clone(),
        ),
        ("Inputs", inputs),
        ("Outputs", outputs),
        ("DisableIncremental", Value::Bool(declared.disabled)),
    ];
    // A built-in task class keeps its class and its added properties.
    let class = match builtin_tasks::builtin_class(runtime, task)? {
        Some(class) => {
            for &property in builtin_tasks::added_properties(class) {
                values.push((property, task_property(task, property)?.clone()));
            }
            class
        }
        None => TASK,
    };
    fields(runtime, class, &values)
}

/// Give a group member its full `group:task` name without checking it as a
/// Plan key.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn normalize_member_name(
    runtime: &RuntimeContext,
    value: &Value,
    full: &str,
) -> BuiltinResult<RootedValue> {
    let renamed = normalize_task_with_actions(runtime, value, None, None)?;
    let Value::Object(object) = renamed.value() else {
        return Err(invalid("expected a selected matlab.buildtool.Task value"));
    };
    let mut builder = object
        .clone()
        .into_unbounded_builder()
        .map_err(|_| invalid("Task values require an ordinary value generation"))?;
    *builder
        .property_mut("Name")
        .ok_or_else(|| invalid("selected task has no Name property"))? = Value::string(full);
    RootedValue::in_context(Value::Object(builder.finish()), runtime)
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn propose_named_task(
    runtime: &RuntimeContext,
    plan: &Value,
    key: &str,
    rhs: &Value,
) -> BuiltinResult<RootedValue> {
    // `plan("group:task") = task` edits the group stored under `group`.
    let (key, authored) = if task_group::split_member_name(key).is_some() {
        let (group, value) = task_group::propose_member(runtime, plan, key, rhs)?;
        (std::borrow::Cow::Owned(group), value)
    } else {
        (
            std::borrow::Cow::Borrowed(key),
            normalize_task_edit(runtime, rhs, Some(key))?,
        )
    };
    let key = key.as_ref();
    let old = task_array(plan)?.data();
    let mut replacement = None;
    for (index, value) in old.iter().enumerate() {
        check_cancellation(runtime)?;
        if task_name(task_object(value)?)? == key && replacement.replace(index).is_some() {
            return Err(invalid("replacement requires a unique task key"));
        }
    }
    let count = old
        .len()
        .checked_add(usize::from(replacement.is_none()))
        .ok_or_else(|| invalid("Plan task count overflows"))?;
    let replacement = replacement.unwrap_or(old.len());
    let values = (0..count)
        .map(|index| {
            if index == replacement {
                authored.value()
            } else {
                &old[index]
            }
        })
        .collect::<Vec<_>>();
    let tasks = new_task_array(runtime, &values)?;
    let source = plan_object(plan)?;
    rebuild_plan(
        runtime,
        source,
        task_property(source, "DefaultTasks")?.clone(),
        tasks.value().clone(),
    )
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn normalize_plan_default_tasks(
    runtime: &RuntimeContext,
    proposal: &Value,
) -> BuiltinResult<RootedValue> {
    check_cancellation(runtime)?;
    let source = plan_object(proposal)?;
    let defaults = decode_task_names(task_property(source, "DefaultTasks")?, "DefaultTasks")?;
    let defaults = defaults.iter().map(String::as_str).collect::<Vec<_>>();
    rebuild_plan(
        runtime,
        source,
        string_row(&defaults)?,
        task_property(source, "Tasks")?.clone(),
    )
}

#[cfg(not(target_arch = "wasm32"))]
fn rebuild_plan(
    runtime: &RuntimeContext,
    source: &runmat_value::ObjectInstance,
    defaults: Value,
    tasks: Value,
) -> BuiltinResult<RootedValue> {
    check_cancellation(runtime)?;
    let plan = plan_fields(
        runtime,
        task_property(source, "RootFolder")?.clone(),
        defaults,
        tasks,
        source.property("Project"),
    )?;
    match source.loaded_build_plan_lease() {
        Some(lease) => runtime.attach_loaded_build_plan(plan.value(), lease.clone()),
        None => Ok(plan),
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn validate_detached_build_plan_edit(
    runtime: &RuntimeContext,
    original: &Value,
    proposal: &Value,
) -> BuiltinResult<()> {
    for plan in [original, proposal] {
        if plan_object(plan)?.loaded_build_plan_lease().is_some() {
            return Err(invalid(
                "editing a loaded Plan requires its issuing program service",
            ));
        }
        for leaf in task_group::leaf_tasks(plan)?.0 {
            check_cancellation(runtime)?;
            let actions = task_actions_array(task_property(leaf.task, "Actions")?)?;
            if !actions.data().is_empty() {
                return Err(crate::build_runtime_error(
                    "editing a Plan with executable actions requires its selected BuildFile",
                )
                .with_identifier("RunMat:buildplan:BuildFileRequired")
                .build());
            }
        }
    }
    check_cancellation(runtime)
}

pub(crate) fn decode_task_names(value: &Value, property: &str) -> BuiltinResult<Vec<String>> {
    let error = || {
        invalid(format!("{property} must be a string vector, character vector, or cell vector of character vectors"))
    };
    let vector = |shape: &[usize]| matches!(shape, [1, _] | [_, 1] | [0, 0]);
    let char_row = |value: &Value| match value {
        Value::CharArray(text) => text.row_string().ok_or_else(error),
        _ => Err(error()),
    };
    match value {
        Value::String(text) => text
            .as_str()
            .map(|text| vec![text.to_owned()])
            .ok_or_else(error),
        Value::StringArray(text)
            if vector(text.shape.as_slice()) && text.validate_layout().is_ok() =>
        {
            text.data()
                .iter()
                .map(|name| name.as_str().map(str::to_owned).ok_or_else(error))
                .collect()
        }
        Value::CharArray(_) => Ok(vec![char_row(value)?]),
        Value::Cell(cell) if vector(cell.shape.as_slice()) && cell.validate_layout().is_ok() => {
            cell.data().iter().map(char_row).collect()
        }
        _ => Err(error()),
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

fn plan_fields(
    runtime: &RuntimeContext,
    root: Value,
    defaults: Value,
    tasks: Value,
    project: Option<&Value>,
) -> BuiltinResult<RootedValue> {
    let fields = [
        ("RootFolder", root),
        ("DefaultTasks", defaults),
        ("Tasks", tasks),
    ];
    object::construct_object_from_borrowed_fields(
        Some(runtime),
        PLAN.display_name(),
        fields
            .iter()
            .map(|(name, value)| (*name, value))
            .chain(project.map(|value| ("Project", value))),
    )
}

pub(crate) fn missing_build_plan_project(
    class: &ClassIdentity,
    field: &str,
) -> Option<RuntimeError> {
    (class.is(PLAN)
        && field == "Project"
        && crate::class_registry::is_registered_builtin_class(class))
    .then(|| {
        crate::build_runtime_error("the selected Plan has no available MATLAB Project value")
            .with_identifier("RunMat:buildplan:ProjectUnavailable")
            .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
            .build()
    })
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
    for class in [
        CONTEXT,
        PLAN,
        TASK,
        ACTION,
        incremental::FILES,
        incremental::FILE,
        incremental::GLOB,
        task_group::GROUP,
    ]
    .into_iter()
    .chain(builtin_tasks::CLASSES)
    .map(StaticClassIdentity::owned)
    {
        if get_class(&class).is_some() && issue_builtin_class_in_context(runtime, &class).is_none()
        {
            return Err(invalid(
                "a selected source class conflicts with the build task snapshot",
            ));
        }
    }
    REGISTRATION.ensure(|| {
        for (identity, parent, fields) in [
            (ACTION, None, &["Name", CALLBACK][..]),
            (TASK, None, TASK_FIELDS),
            (
                incremental::FILES,
                None,
                &[incremental::PATTERNS, incremental::ROOT][..],
            ),
            (
                incremental::FILE,
                Some(incremental::FILES.owned()),
                &[incremental::PATTERNS, incremental::ROOT][..],
            ),
            (
                incremental::GLOB,
                Some(incremental::FILES.owned()),
                &[incremental::PATTERNS, incremental::ROOT][..],
            ),
            (
                PLAN,
                None,
                &["RootFolder", "DefaultTasks", "Tasks", "Project"][..],
            ),
            (
                CONTEXT,
                Some(runmat_types::standard::HANDLE.owned()),
                &["Task", "Plan"][..],
            ),
            // R2026a lists a TaskGroup's Name, Description and Dependencies
            // (from PlanElement) before its Tasks.
            (
                task_group::GROUP,
                Some(TASK.owned()),
                &["Name", "Description", "Dependencies", task_group::MEMBERS][..],
            ),
        ]
        .into_iter()
        .map(|(identity, parent, fields)| (identity, parent, fields.to_vec()))
        .chain(builtin_tasks::CLASSES.into_iter().map(|class| {
            // A built-in task class shows the inherited Task properties
            // first, then its own, as MATLAB displays a Task subclass.
            let mut fields = TASK_FIELDS.to_vec();
            fields.extend_from_slice(builtin_tasks::added_properties(class));
            (class, Some(TASK.owned()), fields)
        })) {
            // Native Plan methods must be resolvable before Plan.load can
            // invoke the BuildFile and construct its first authored value.
            #[cfg(not(target_arch = "wasm32"))]
            if identity == PLAN {
                continue;
            }
            let parent_is_task = parent.as_ref().is_some_and(|parent| parent.is(TASK));
            register_builtin_class(
                identity,
                RuntimeClass {
                    name: identity.owned(),
                    display: None,
                    parent,
                    properties: fields
                        .iter()
                        .enumerate()
                        .map(|(declaration_index, name)| {
                            let writable = identity == PLAN && *name == "DefaultTasks"
                                || cfg!(not(target_arch = "wasm32"))
                                    && (identity == TASK || parent_is_task)
                                    && matches!(
                                        *name,
                                        "Description"
                                            | "Dependencies"
                                            | "Actions"
                                            | "Inputs"
                                            | "Outputs"
                                            | "DisableIncremental"
                                    );
                            let visible = *name != CALLBACK
                                && ![incremental::FILES, incremental::FILE, incremental::GLOB]
                                    .contains(&identity);
                            let name = runmat_types::MemberName((*name).to_owned());
                            (
                                name.clone(),
                                RuntimeProperty {
                                    name,
                                    display: Some(runmat_types::PropertyDisplayFacts {
                                        events: Default::default(),
                                        is_transient: false,
                                        declaration_index,
                                        is_hidden: Some(!visible),
                                        is_abstract: Some(false),
                                    }),
                                    is_static: false,
                                    is_constant: false,
                                    is_dependent: false,
                                    get_access: if visible {
                                        MemberAccess::Public
                                    } else {
                                        MemberAccess::Private
                                    },
                                    set_access: if writable {
                                        MemberAccess::Public
                                    } else {
                                        MemberAccess::Private
                                    },
                                    default_value: None,
                                },
                            )
                        })
                        .collect(),
                    events: Default::default(),
                    methods: plan_index_methods(identity),
                },
            );
        }
    });
    for class in [
        CONTEXT,
        PLAN,
        TASK,
        ACTION,
        incremental::FILES,
        incremental::FILE,
        incremental::GLOB,
        task_group::GROUP,
    ]
    .into_iter()
    .chain(builtin_tasks::CLASSES)
    .map(StaticClassIdentity::owned)
    {
        if issue_builtin_class_in_context(runtime, &class).is_none() {
            return Err(invalid("the build task snapshot class is unavailable"));
        }
    }
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn builtin_build_plan_definition() -> RuntimeClass {
    let class = runmat_builtins::standard_class_declaration(&PLAN.owned())
        .expect("native Plan has a class declaration");
    RuntimeClass {
        name: PLAN.owned(),
        display: None,
        parent: None,
        events: Default::default(),
        properties: class
            .properties
            .into_iter()
            .enumerate()
            .map(|(declaration_index, property)| {
                let name = property.name;
                (
                    name.clone(),
                    RuntimeProperty {
                        name,
                        display: Some(runmat_types::PropertyDisplayFacts {
                            events: Default::default(),
                            is_transient: false,
                            declaration_index,
                            is_hidden: Some(property.attributes.is_hidden),
                            is_abstract: Some(false),
                        }),
                        is_static: false,
                        is_constant: false,
                        is_dependent: false,
                        get_access: property.attributes.get_access.clone(),
                        set_access: property.attributes.set_access.clone(),
                        default_value: None,
                    },
                )
            })
            .collect(),
        methods: crate::class_registry::standard_runtime_methods(PLAN),
    }
}

fn plan_index_methods(
    class: StaticClassIdentity,
) -> std::collections::HashMap<runmat_types::MethodName, crate::class_registry::RuntimeMethod> {
    #[cfg(not(target_arch = "wasm32"))]
    if class == TASK || builtin_tasks::CLASSES.contains(&class) {
        let mut methods: std::collections::HashMap<_, _> = [crate::OBJECT_SUBSASGN_METHOD]
            .into_iter()
            .map(|method| {
                let name = method.owned();
                let declaration = crate::class_registry::RuntimeMethod {
                    name: name.clone(),
                    display: None,
                    is_static: false,
                    is_abstract: false,
                    is_sealed: true,
                    access: MemberAccess::Public,
                    // Built-in task classes edit through Task.subsasgn.
                    function_name: format!("{}.{name}", TASK.display_name()),
                    implicit_class_argument: None,
                    role: runmat_types::ClassMethodRole::Ordinary,
                };
                (name, declaration)
            })
            .collect();
        if class == builtin_tasks::TEST {
            let name = runmat_types::MethodName("addCodeCoverage".to_owned());
            methods.insert(
                name.clone(),
                crate::class_registry::RuntimeMethod {
                    name,
                    display: None,
                    is_static: false,
                    is_abstract: false,
                    is_sealed: true,
                    access: MemberAccess::Public,
                    function_name: format!(
                        "{}.addCodeCoverage",
                        builtin_tasks::TEST.display_name()
                    ),
                    implicit_class_argument: None,
                    role: runmat_types::ClassMethodRole::Ordinary,
                },
            );
        }
        return methods;
    }
    if class == incremental::FILES {
        return crate::class_registry::standard_runtime_methods(class);
    }
    let _ = class;
    Default::default()
}

/// The patterns and root folder of a FileCollection value.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn file_collection_parts(value: &Value) -> BuiltinResult<(Vec<String>, String)> {
    incremental::collection_patterns_and_root(value).ok_or_else(|| {
        crate::build_runtime_error("expected a matlab.buildtool.io.FileCollection")
            .with_identifier("RunMat:buildplan:InvalidFileCollection")
            .build()
    })
}

/// Create a FileCollection for `files(plan, paths)`.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn plan_file_collection(
    runtime: &RuntimeContext,
    plan: &Value,
    paths: &Value,
) -> BuiltinResult<RootedValue> {
    let root = match plan_object(plan)?.property("RootFolder") {
        Some(Value::String(text)) => text.as_str().unwrap_or_default().to_owned(),
        _ => return Err(invalid("the Plan has no root folder")),
    };
    let patterns = decode_file_patterns(paths, "paths")?;
    let _guard = runtime.enter();
    ensure_classes(runtime)?;
    incremental::file_collection(runtime, &root, &patterns)
}

/// Create a FileCollection from patterns and the root folder they resolve
/// against: `FileCollection.fromPaths` (no root) and `replace` (the source
/// collection's root).
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn new_file_collection(
    runtime: &RuntimeContext,
    root: &str,
    patterns: &[String],
) -> BuiltinResult<RootedValue> {
    let _guard = runtime.enter();
    ensure_classes(runtime)?;
    incremental::file_collection(runtime, root, patterns)
}

fn invalid(message: impl Into<String>) -> RuntimeError {
    crate::build_runtime_error(message)
        .with_identifier("RunMat:BuildTool:TaskContext")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}

/// `task = addCodeCoverage(task, results, Metrics=metrics)`: the TestTask
/// with `results` added to its CodeCoverageResults.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn add_test_task_code_coverage(
    runtime: &RuntimeContext,
    arguments: &[Value],
) -> BuiltinResult<RootedValue> {
    use crate::builtins::common::validation::value_text_scalar_string;
    let usage = || {
        invalid(
            "addCodeCoverage(task, results) takes a TestTask, result files and the option Metrics",
        )
    };
    let [task, results, options @ ..] = arguments else {
        return Err(usage());
    };
    if options.len() % 2 != 0 {
        return Err(usage());
    }
    for pair in options.chunks(2) {
        let name = value_text_scalar_string(&pair[0]).ok_or_else(usage)?;
        if !name.eq_ignore_ascii_case("Metrics") && !name.eq_ignore_ascii_case("MetricLevel") {
            return Err(usage());
        }
        for metric in decode_task_names(&pair[1], &name)? {
            if !metric.eq_ignore_ascii_case("statement") {
                return Err(invalid(format!(
                    "the coverage metric \"{metric}\" requires MATLAB Test; RunMat measures \"statement\" (statement and function) coverage"
                )));
            }
        }
    }
    let object = task_object(task)?;
    if builtin_tasks::builtin_class(runtime, object)? != Some(builtin_tasks::TEST) {
        return Err(invalid(
            "addCodeCoverage requires a matlab.buildtool.tasks.TestTask",
        ));
    }
    let Some(BuiltInBuildTask::Test(settings)) = builtin_tasks::decode(runtime, object)? else {
        return Err(invalid(
            "addCodeCoverage requires a matlab.buildtool.tasks.TestTask",
        ));
    };
    if settings.source_files.is_empty() {
        return Err(invalid(
            "addCodeCoverage requires the TestTask SourceFiles of the code to measure",
        ));
    }
    let added = decode_file_patterns(results, "results")?;
    builtin_tasks::validate_result_files(
        &added,
        builtin_tasks::COVERAGE_RESULT_FORMATS,
        "CodeCoverageResults",
    )?;
    let (mut files, root) = match task_property(object, "CodeCoverageResults")? {
        value @ Value::Object(_) => file_collection_parts(value)?,
        _ => (Vec::new(), String::new()),
    };
    files.extend(added);
    let collection = incremental::file_collection(runtime, &root, &files)?;
    let mut builder = object
        .clone()
        .into_unbounded_builder()
        .map_err(|_| invalid("Task values require an ordinary value generation"))?;
    *builder
        .property_mut("CodeCoverageResults")
        .ok_or_else(|| invalid("TestTask has no CodeCoverageResults property"))? =
        collection.value().clone();
    let outputs = builder
        .property_mut("Outputs")
        .ok_or_else(|| invalid("TestTask has no Outputs property"))?;
    let (mut declared, outputs_root) = match &*outputs {
        value @ Value::Object(_) => file_collection_parts(value)?,
        _ => (Vec::new(), String::new()),
    };
    for file in &files {
        if !declared.contains(file) {
            declared.push(file.clone());
        }
    }
    let output_collection = incremental::file_collection(runtime, &outputs_root, &declared)?;
    *outputs = output_collection.value().clone();
    RootedValue::in_context(Value::Object(builder.finish()), runtime)
}
