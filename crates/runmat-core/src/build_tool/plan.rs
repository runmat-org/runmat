//! The finalized graph for one exact build-file task catalog.
//!
//! Plan construction resolves names and prerequisites. It never executes
//! a callback or opens the root folder.

use std::{
    collections::{HashMap, HashSet},
    fmt,
    path::Path,
    rc::Rc,
};

use runmat_execution::FunctionBindingOrigin;
use runmat_runtime::{
    call::descriptor::RepeatableCallable,
    context::{BuildPlanProjectProjection, BuildPlanSnapshot, BuildTaskSnapshot, RuntimeContext},
    execution::RootedValue,
    source_context::SelectedProgramSourceOwner,
};
use runmat_value::Value;

use super::{
    AdmittedBuildTaskFunction, AdmittedBuildTaskFunctions, BuildFileAccess,
    BuildProjectAssociation, BuildTaskDeclaration, SelectedBuildFile,
};

/// Edits captured from authoring before the plan is finalized. Empty
/// defaults do not select a task. Task names use their authored spelling.
#[derive(Default)]
pub struct BuildPlanConfiguration<'a> {
    pub default_tasks: &'a [&'a str],
    pub dependencies: &'a [BuildTaskDependencies<'a>],
}

pub struct BuildTaskDependencies<'a> {
    pub task: &'a str,
    pub depends_on: &'a [&'a str],
}

#[derive(Debug, PartialEq, Eq)]
pub enum BuildPlanError {
    RetiredSource,
    InvalidTaskName(String),
    DuplicateTaskName(String),
    UnknownTaskName(String),
    UnknownSkippedTaskName(String),
    DuplicateDependencyEdit(String),
    DependencyCycle,
}

impl fmt::Display for BuildPlanError {
    fn fmt(&self, fmt: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::RetiredSource => write!(fmt, "the selected BuildFile session has ended"),
            Self::InvalidTaskName(name) => write!(fmt, "invalid build task name `{name}`"),
            Self::DuplicateTaskName(name) => write!(fmt, "duplicate build task name `{name}`"),
            Self::UnknownTaskName(name) => write!(fmt, "no build task named `{name}`"),
            Self::UnknownSkippedTaskName(name) => write!(fmt, "cannot skip unknown task {name:?}"),
            Self::DuplicateDependencyEdit(name) => write!(
                fmt,
                "more than one dependency assignment for build task `{name}`"
            ),
            Self::DependencyCycle => write!(fmt, "the build plan contains a dependency cycle"),
        }
    }
}

impl std::error::Error for BuildPlanError {}

#[derive(Clone, Copy)]
struct TaskIndex(usize);

struct TaskNode {
    name: String,
    description: String,
    actions: Vec<AdmittedBuildTaskFunction>,
    dependencies: Vec<TaskIndex>,
    incremental: runmat_runtime::context::BuildTaskIncremental,
    /// The runtime-registered built-in task class, if any. Read from the
    /// class of the authored task value; a callable cannot select it.
    builtin: Option<runmat_runtime::context::BuiltInBuildTask>,
}

impl TaskNode {
    fn name(&self) -> &str {
        &self.name
    }
}

/// A build plan owns its exact selected task callbacks. Its slots and source
/// owner are local to this instance and cannot be rebuilt from names or IDs.
pub struct SelectedBuildPlan {
    tasks: Vec<TaskNode>,
    by_name: HashMap<String, TaskIndex>,
    defaults: Vec<TaskIndex>,
    primary: FunctionBindingOrigin,
    captured: Option<Rc<BuildFileAccess>>,
    source: SelectedProgramSourceOwner,
    /// Task groups in plan order: name, description and member slots.
    groups: Vec<TaskGroupNode>,
}

struct TaskGroupNode {
    name: String,
    description: String,
    members: Vec<TaskIndex>,
}

/// One entry of `buildtool -tasks`: a task, a group, or (for
/// `-tasks all`) a group member.
pub struct ListedBuildTask<'a> {
    pub name: &'a str,
    pub description: &'a str,
    pub group_member: bool,
}

/// Borrow one task and its admitted callback from this plan.
#[derive(Clone, Copy)]
pub struct BuildTaskRef<'a> {
    plan: &'a SelectedBuildPlan,
    node: &'a TaskNode,
}

impl<'a> BuildTaskRef<'a> {
    pub fn name(self) -> &'a str {
        self.node.name()
    }

    pub fn description(self) -> &'a str {
        &self.node.description
    }

    pub fn action_declarations(self) -> impl ExactSizeIterator<Item = &'a BuildTaskDeclaration> {
        self.node
            .actions
            .iter()
            .map(AdmittedBuildTaskFunction::declaration)
    }

    pub fn actions(self) -> impl ExactSizeIterator<Item = &'a RepeatableCallable> {
        self.node
            .actions
            .iter()
            .map(AdmittedBuildTaskFunction::callable)
    }

    /// Whether a task invocation may carry task arguments: a task with one
    /// action, or a `CleanTask`, whose argument names the tasks to clean.
    pub fn accepts_task_arguments(self) -> bool {
        self.node.actions.len() == 1
            || matches!(
                self.node.builtin,
                Some(runmat_runtime::context::BuiltInBuildTask::Clean)
            )
    }

    /// The built-in task class whose action this task runs, if any.
    pub fn builtin(self) -> Option<&'a runmat_runtime::context::BuiltInBuildTask> {
        self.node.builtin.as_ref()
    }

    /// The declared Inputs, Outputs and DisableIncremental of this task.
    pub fn incremental(self) -> &'a runmat_runtime::context::BuildTaskIncremental {
        &self.node.incremental
    }

    /// The dependency list in authored order.
    pub fn dependencies(self) -> impl ExactSizeIterator<Item = &'a str> + 'a {
        self.node
            .dependencies
            .iter()
            .map(move |slot| self.plan.tasks[slot.0].name())
    }
}

/// One live, editable language Plan and the exact BuildFile callbacks from
/// which it was authored. No raw Plan value can grant action authority.
#[doc(hidden)]
pub struct SelectedBuildPlanAuthoring {
    selection: AdmittedBuildTaskFunctions,
    value: RootedValue,
}

impl SelectedBuildPlanAuthoring {
    pub fn value(&self) -> &RootedValue {
        &self.value
    }

    /// Resolve authored keys, properties and dependencies through the same
    /// graph validation used by the runner. TaskAction values select only
    /// exact rooted callbacks already admitted in this BuildFile invocation.
    pub(crate) fn finalize(
        &self,
        runtime: &RuntimeContext,
        authored: &Value,
        drafts: &[Self],
        explicit_actions: &[AdmittedBuildTaskFunction],
    ) -> Result<SelectedBuildPlan, runmat_runtime::RuntimeError> {
        let runtime = self
            .selection
            .source
            .bind_runtime(runtime.clone())
            .map_err(|_| authoring_error("build plan belongs to another or ended session"))?;
        super::check_task_admission(&runtime)?;
        super::require_task_admission_workspace(&runtime)?;
        let authored = runtime.authored_build_plan(self.value.value(), authored)?;
        let mut actions = HashMap::new();
        for action in explicit_actions {
            super::check_task_admission(&runtime)?;
            if let Some(instance) =
                runmat_runtime::context::build_task_callback_key(action.callback.value())
            {
                actions.insert(instance, action);
            }
        }
        for draft in std::iter::once(self).chain(drafts) {
            if !self.selection.source.same_issuance(&draft.selection.source)
                || self.selection.build_file != draft.selection.build_file
                || !matches!((&self.selection.captured, &draft.selection.captured), (Some(a), Some(b)) if Rc::ptr_eq(a,b))
            {
                continue;
            }
            for task in &draft.selection.tasks {
                super::check_task_admission(&runtime)?;
                if let Value::BoundFunctionHandle(callback) = task.callback.value() {
                    actions.insert(callback.instance_id(), task);
                }
            }
        }
        // A dependency or default task that names a group stands for every
        // member of the group.
        let expand = |names: &[String]| -> Vec<String> {
            let mut expanded = Vec::with_capacity(names.len());
            for name in names {
                match authored.groups.iter().find(|group| group.name == *name) {
                    Some(group) => expanded.extend(group.members.iter().cloned()),
                    None => expanded.push(name.clone()),
                }
            }
            expanded
        };
        let expanded_dependencies = authored
            .tasks
            .iter()
            .map(|task| expand(&task.dependencies))
            .collect::<Vec<_>>();
        let expanded_defaults = expand(&authored.defaults);
        let mut tasks = Vec::with_capacity(authored.tasks.len());
        let mut dependencies = Vec::with_capacity(authored.tasks.len());
        for (task, task_dependencies) in authored.tasks.iter().zip(&expanded_dependencies) {
            super::check_task_admission(&runtime)?;
            let callbacks = task.callbacks.iter().map(|callback| {
                super::check_task_admission(&runtime)?;
                let instance = runmat_runtime::context::build_task_callback_key(callback)
                    .ok_or_else(|| authoring_error("Task action has no retained identity"))?;
                actions.get(&instance).copied()
                    .filter(|original| original.callback.value() == *callback)
                    .cloned()
                    .ok_or_else(|| authoring_error("the Plan contains a task action not admitted by this BuildFile invocation"))
            }).collect::<Result<Vec<_>, _>>()?;
            tasks.push(TaskNode {
                name: task.name.to_owned(),
                description: task.description.to_owned(),
                actions: callbacks,
                dependencies: Vec::new(),
                incremental: task.incremental.clone(),
                builtin: task.builtin.clone(),
            });
            dependencies.push(
                task_dependencies
                    .iter()
                    .map(String::as_str)
                    .collect::<Vec<_>>(),
            );
        }
        let defaults = expanded_defaults
            .iter()
            .map(String::as_str)
            .collect::<Vec<_>>();
        let dependencies = authored
            .tasks
            .iter()
            .zip(&dependencies)
            .map(|(task, dependencies)| BuildTaskDependencies {
                task: task.name,
                depends_on: dependencies,
            })
            .collect::<Vec<_>>();
        SelectedBuildPlan::from_tasks(
            tasks,
            self.selection.source.clone(),
            self.selection.build_file,
            self.selection.captured.clone(),
            BuildPlanConfiguration {
                default_tasks: &defaults,
                dependencies: &dependencies,
            },
        )
        .and_then(|plan| plan.with_groups(&authored.groups))
        .map_err(|error| authoring_error(error.to_string()))
        .and_then(|plan| {
            super::check_task_admission(&runtime)?;
            Ok(plan)
        })
    }
}

impl AdmittedBuildTaskFunctions {
    /// Issue a typed Plan for authoring with the original ordered local
    /// tasks. This bridge does not look up arbitrary functions or invoke any
    /// part of the BuildFile. Dispatch must supply an already admitted task set.
    #[doc(hidden)]
    pub fn begin_plan_authoring(
        self,
        runtime: &RuntimeContext,
    ) -> Result<SelectedBuildPlanAuthoring, runmat_runtime::RuntimeError> {
        let runtime = self
            .source
            .bind_runtime(runtime.clone())
            .map_err(|_| authoring_error("build plan belongs to another or ended session"))?;
        super::check_task_admission(&runtime)?;
        super::require_task_admission_workspace(&runtime)?;
        let root = self
            .captured
            .as_ref()
            .and_then(|capture| capture.root.as_deref())
            .and_then(Path::to_str)
            .ok_or_else(|| authoring_error("no captured BuildFile directory"))?;
        let actions = self
            .tasks
            .iter()
            .map(|task| [task.callback.value()])
            .collect::<Vec<_>>();
        let tasks = self
            .tasks
            .iter()
            .zip(&actions)
            .map(|(task, actions)| BuildTaskSnapshot {
                name: task.declaration().name(),
                description: task.declaration().description().unwrap_or_default(),
                dependencies: &[],
                actions,
                incremental: None,
                builtin: None,
            })
            .collect::<Vec<_>>();
        let value = runtime.prepare_build_plan_value(
            &self.source,
            self.build_file,
            BuildPlanSnapshot {
                root_folder: root,
                defaults: &[],
                tasks: &tasks,
                project: project_projection(self.captured.as_deref()),
            },
        )?;
        Ok(SelectedBuildPlanAuthoring {
            selection: self,
            value,
        })
    }

    /// Consume one admitted local task list and resolve its finalized graph.
    /// The selected callback and source owners move into the plan unchanged.
    pub fn into_plan(
        self,
        configuration: BuildPlanConfiguration<'_>,
    ) -> Result<SelectedBuildPlan, BuildPlanError> {
        let tasks = self
            .tasks
            .into_iter()
            .map(|action| TaskNode {
                name: action.declaration().name().to_owned(),
                description: action
                    .declaration()
                    .description()
                    .unwrap_or_default()
                    .to_owned(),
                actions: vec![action],
                dependencies: Vec::new(),
                incremental: Default::default(),
                builtin: None,
            })
            .collect();
        SelectedBuildPlan::from_tasks(
            tasks,
            self.source,
            self.build_file,
            self.captured,
            configuration,
        )
    }
}

impl SelectedBuildPlan {
    fn from_tasks(
        mut tasks: Vec<TaskNode>,
        source: SelectedProgramSourceOwner,
        primary: FunctionBindingOrigin,
        captured: Option<Rc<BuildFileAccess>>,
        configuration: BuildPlanConfiguration<'_>,
    ) -> Result<Self, BuildPlanError> {
        if !source.is_live() {
            return Err(BuildPlanError::RetiredSource);
        }
        let mut by_name = HashMap::with_capacity(tasks.len());
        for (index, task) in tasks.iter().enumerate() {
            let name = task.name();
            validate_name(name)?;
            if by_name.insert(name.to_owned(), TaskIndex(index)).is_some() {
                return Err(BuildPlanError::DuplicateTaskName(name.to_owned()));
            }
        }
        let resolve = |name: &str| {
            validate_name(name)?;
            by_name
                .get(name)
                .copied()
                .ok_or_else(|| BuildPlanError::UnknownTaskName(name.to_owned()))
        };
        let defaults = configuration
            .default_tasks
            .iter()
            .map(|name| resolve(name))
            .collect::<Result<_, _>>()?;
        let mut edited = HashSet::new();
        for edge in configuration.dependencies {
            let task = resolve(edge.task)?;
            if !edited.insert(task.0) {
                return Err(BuildPlanError::DuplicateDependencyEdit(
                    edge.task.to_owned(),
                ));
            }
            tasks[task.0].dependencies = edge
                .depends_on
                .iter()
                .map(|name| resolve(name))
                .collect::<Result<_, _>>()?;
        }
        validate_acyclic(&tasks)?;
        Ok(SelectedBuildPlan {
            tasks,
            by_name,
            defaults,
            primary,
            captured,
            source,
            groups: Vec::new(),
        })
    }

    /// Record the plan's task groups; each member must be a task of the plan
    /// and no group may share a name with a task.
    fn with_groups(
        mut self,
        groups: &[runmat_runtime::context::AuthoredTaskGroup],
    ) -> Result<Self, BuildPlanError> {
        for group in groups {
            validate_name(&group.name)?;
            if self.by_name.contains_key(&group.name)
                || self.groups.iter().any(|other| other.name == group.name)
            {
                return Err(BuildPlanError::DuplicateTaskName(group.name.clone()));
            }
            let members = group
                .members
                .iter()
                .map(|name| {
                    self.by_name
                        .get(name)
                        .copied()
                        .ok_or_else(|| BuildPlanError::UnknownTaskName(name.clone()))
                })
                .collect::<Result<_, _>>()?;
            self.groups.push(TaskGroupNode {
                name: group.name.clone(),
                description: group.description.clone(),
                members,
            });
        }
        Ok(self)
    }

    /// The slots a requested name selects: one task, or every member of a
    /// group.
    fn named_slots(&self, name: &str) -> Option<Vec<TaskIndex>> {
        if let Some(index) = self.by_name.get(name) {
            return Some(vec![*index]);
        }
        self.groups
            .iter()
            .find(|group| group.name == name)
            .map(|group| group.members.clone())
    }

    /// The `buildtool -tasks` listing in plan order: each task, and each group
    /// as one entry; with `all`, each group's members follow the group.
    pub fn listed_tasks(&self, all: bool) -> Vec<ListedBuildTask<'_>> {
        // A task lists after each group that contains it, outermost first; a
        // group lists once, before its first member. Nested groups
        // (`g1:g2`) and group members list only for `-tasks all`, under
        // their full colon-separated names.
        let mut listed = Vec::with_capacity(self.tasks.len() + self.groups.len());
        let mut shown = vec![false; self.groups.len()];
        for (index, task) in self.tasks.iter().enumerate() {
            let mut containing = self
                .groups
                .iter()
                .enumerate()
                .filter(|(_, group)| group.members.iter().any(|member| member.0 == index))
                .collect::<Vec<_>>();
            containing.sort_by_key(|(_, group)| group.name.matches(':').count());
            for (slot, group) in &containing {
                if shown[*slot] {
                    continue;
                }
                shown[*slot] = true;
                let nested = group.name.contains(':');
                if all || !nested {
                    listed.push(ListedBuildTask {
                        name: &group.name,
                        description: &group.description,
                        group_member: nested,
                    });
                }
            }
            if containing.is_empty() {
                listed.push(ListedBuildTask {
                    name: task.name(),
                    description: &task.description,
                    group_member: false,
                });
            } else if all {
                listed.push(ListedBuildTask {
                    name: task.name(),
                    description: &task.description,
                    group_member: true,
                });
            }
        }
        listed
    }

    pub(crate) fn prepare_selected_task(
        &self,
        runtime: RuntimeContext,
        name: &str,
    ) -> Result<(&[AdmittedBuildTaskFunction], RootedValue), runmat_runtime::RuntimeError> {
        self.with_task_snapshot(runtime, name, |runtime, plan, slot| {
            runtime.prepare_build_task_context(&self.source, self.primary, plan, slot)
        })
    }

    /// The portable descriptor a pool worker turns back into the TaskContext
    /// of `name` (`buildtool -parallel`): plain property values and the
    /// task actions as function references into the selected BuildFile.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn prepare_worker_task(
        &self,
        runtime: RuntimeContext,
        name: &str,
    ) -> Result<(&[AdmittedBuildTaskFunction], RootedValue), runmat_runtime::RuntimeError> {
        self.with_task_snapshot(runtime, name, |runtime, plan, slot| {
            runtime.build_task_worker_descriptor(plan, slot)
        })
    }

    fn with_task_snapshot<R>(
        &self,
        runtime: RuntimeContext,
        name: &str,
        make: impl FnOnce(
            &RuntimeContext,
            BuildPlanSnapshot<'_>,
            usize,
        ) -> Result<R, runmat_runtime::RuntimeError>,
    ) -> Result<(&[AdmittedBuildTaskFunction], R), runmat_runtime::RuntimeError> {
        let error = |message: &str| {
            runmat_runtime::build_runtime_error(message)
                .with_identifier("RunMat:BuildTool:SelectedTask")
                .build()
        };
        let runtime = self
            .source
            .bind_runtime(runtime)
            .map_err(|_| error("build plan belongs to another or ended session"))?;
        let slot = *self
            .by_name
            .get(name)
            .ok_or_else(|| error("task is not part of the selected build plan"))?;
        let root = self
            .root_folder()
            .and_then(Path::to_str)
            .ok_or_else(|| error("selected build task has no captured root directory"))?;
        let dependencies = self
            .tasks()
            .map(|task| task.dependencies().collect::<Vec<_>>())
            .collect::<Vec<_>>();
        let actions = self
            .tasks
            .iter()
            .map(|task| {
                task.actions
                    .iter()
                    .map(|action| action.callback.value())
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let tasks = self
            .tasks()
            .zip(&dependencies)
            .zip(&actions)
            .map(|((task, dependencies), actions)| BuildTaskSnapshot {
                name: task.name(),
                description: task.description(),
                dependencies,
                actions,
                incremental: Some(task.incremental()),
                builtin: task.builtin(),
            })
            .collect::<Vec<_>>();
        let defaults = self.default_tasks().collect::<Vec<_>>();
        let context = make(
            &runtime,
            BuildPlanSnapshot {
                root_folder: root,
                defaults: &defaults,
                tasks: &tasks,
                project: project_projection(self.captured.as_deref()),
            },
            slot.0,
        )?;
        Ok((&self.tasks[slot.0].actions, context))
    }

    pub fn build_file(&self) -> FunctionBindingOrigin {
        self.primary
    }

    /// Descriptive folder of the captured BuildFile, if it had a host path.
    /// The path grants no filesystem access and is absent for portable input.
    pub fn root_folder(&self) -> Option<&Path> {
        self.captured
            .as_ref()
            .and_then(|captured| captured.root.as_deref())
    }

    /// The original BuildFile's project probe. The task runner and editable
    /// Plan use the same captured owner; changing tasks cannot reselect it.
    pub fn project_association(&self) -> Option<&BuildProjectAssociation> {
        if !self.source.is_live() {
            return None;
        }
        self.captured.as_ref().map(|capture| &capture.project)
    }

    /// Obtain the exact host-retained lifecycle for the originally captured
    /// project. The language property stays gated until the runtime can issue
    /// a Project handle with its matching lifetime rules.
    pub fn select_captured_project(
        &self,
        runtime: &RuntimeContext,
    ) -> Result<Option<&runmat_runtime::context::SelectedMatlabProject>, runmat_runtime::RuntimeError>
    {
        if !self.is_issued_in(runtime) {
            return Err(authoring_error(
                "build plan belongs to another or ended session",
            ));
        }
        match self.project_association() {
            Some(BuildProjectAssociation::Present(project)) => project.select(runtime),
            Some(BuildProjectAssociation::Absent) => Ok(None),
            Some(BuildProjectAssociation::Unavailable(error)) => Err(authoring_error(format!(
                "cannot select a MATLAB project for this BuildFile: {}",
                error.cause()
            ))),
            None => Err(authoring_error(
                "the BuildFile has no captured project observation",
            )),
        }
    }

    pub(crate) fn matches_captured_file(&self, file: &SelectedBuildFile) -> bool {
        self.primary == file.primary()
            && matches!((&self.captured, &file.captured), (Some(a), Some(b)) if Rc::ptr_eq(a, b))
    }

    pub fn source_is_live(&self) -> bool {
        self.source.is_live()
    }

    pub(crate) fn source_owner(&self) -> &SelectedProgramSourceOwner {
        &self.source
    }

    /// Session lifetime check. Executing a task still requires its original
    /// callback and the selected executable, not just a matching session.
    pub fn is_issued_in(&self, runtime: &RuntimeContext) -> bool {
        self.source.is_issued_in(runtime)
    }

    pub fn tasks(&self) -> impl ExactSizeIterator<Item = BuildTaskRef<'_>> {
        self.tasks
            .iter()
            .map(move |node| BuildTaskRef { plan: self, node })
    }

    pub fn task(&self, name: &str) -> Option<BuildTaskRef<'_>> {
        let index = self.by_name.get(name)?;
        Some(BuildTaskRef {
            plan: self,
            node: &self.tasks[index.0],
        })
    }

    pub fn default_tasks(&self) -> impl ExactSizeIterator<Item = &str> {
        self.defaults
            .iter()
            .map(move |slot| self.tasks[slot.0].name())
    }

    /// Resolve requested names before any task runs. Visit each prerequisite
    /// in declaration order and run shared prerequisites once in this build.
    pub(crate) fn ordered_tasks(&self, requested: &[&str]) -> Result<Vec<&str>, BuildPlanError> {
        let explicit;
        let roots = if requested.is_empty() {
            &self.defaults[..]
        } else {
            explicit = requested
                .iter()
                .map(|name| {
                    self.named_slots(name)
                        .ok_or_else(|| BuildPlanError::UnknownTaskName((*name).into()))
                })
                .collect::<Result<Vec<_>, _>>()?
                .into_iter()
                .flatten()
                .collect::<Vec<_>>();
            &explicit[..]
        };
        let mut ordered = Vec::new();
        let mut included = vec![false; self.tasks.len()];
        let mut stack = Vec::new();
        for root in roots {
            stack.push((root.0, 0));
            while let Some((slot, next)) = stack.last_mut() {
                let index = *slot;
                let node = &self.tasks[index];
                if included[index] {
                    stack.pop();
                } else if let Some(dependency) = node.dependencies.get(*next) {
                    *next += 1;
                    stack.push((dependency.0, 0));
                } else {
                    included[index] = true;
                    ordered.push(node.name());
                    stack.pop();
                }
            }
        }
        Ok(ordered)
    }

    /// Skipping a group skips every member.
    pub(crate) fn validate_skip_names<'a>(
        &'a self,
        skip: &'a [String],
    ) -> Result<HashSet<&'a str>, BuildPlanError> {
        let mut skipped = HashSet::with_capacity(skip.len());
        for name in skip {
            let slots = self
                .named_slots(name)
                .ok_or_else(|| BuildPlanError::UnknownSkippedTaskName(name.clone()))?;
            skipped.extend(slots.into_iter().map(|slot| self.tasks[slot.0].name()));
        }
        Ok(skipped)
    }
}

/// Both the language authoring draft and TaskContext.Plan consume exactly
/// the same BuildFile observation; neither can discover a project later.
fn project_projection(capture: Option<&BuildFileAccess>) -> BuildPlanProjectProjection {
    capture.map_or(BuildPlanProjectProjection::Unavailable, |capture| {
        capture.project.language_projection()
    })
}

fn authoring_error(message: impl Into<String>) -> runmat_runtime::RuntimeError {
    runmat_runtime::build_runtime_error(message)
        .with_identifier("RunMat:BuildTool:PlanAuthoring")
        .build()
}

fn validate_name(name: &str) -> Result<(), BuildPlanError> {
    // A group member is named `group:task`, and a task in a nested group
    // `g1:g2:task`; each colon-separated segment is a task name.
    if name.contains(':') {
        return name.split(':').try_for_each(|segment| {
            validate_name(segment).map_err(|_| BuildPlanError::InvalidTaskName(name.into()))
        });
    }
    if name.is_empty()
        || name.starts_with('-')
        || !name
            .bytes()
            .all(|part| part.is_ascii_alphanumeric() || matches!(part, b'_' | b'-' | b'.'))
    {
        return Err(BuildPlanError::InvalidTaskName(name.into()));
    }
    Ok(())
}

fn validate_acyclic(tasks: &[TaskNode]) -> Result<(), BuildPlanError> {
    // Validate the finalized graph without recursion or choosing execution order.
    let mut remaining: Vec<_> = tasks.iter().map(|task| task.dependencies.len()).collect();
    let mut dependents = vec![Vec::new(); tasks.len()];
    for (index, task) in tasks.iter().enumerate() {
        for prerequisite in &task.dependencies {
            dependents[prerequisite.0].push(index);
        }
    }
    let mut ready: Vec<_> = (0..tasks.len())
        .filter(|index| remaining[*index] == 0)
        .collect();
    let mut visited = 0;
    while let Some(done) = ready.pop() {
        visited += 1;
        for dependent in &dependents[done] {
            remaining[*dependent] -= 1;
            if remaining[*dependent] == 0 {
                ready.push(*dependent);
            }
        }
    }
    if visited != tasks.len() {
        return Err(BuildPlanError::DependencyCycle);
    }
    Ok(())
}
