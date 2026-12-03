//! Task groups (`matlab.buildtool.TaskGroup`, R2026a: a Task subclass with a
//! `Tasks` row). A Plan stores a group as one element of its `Tasks` row; the
//! group's members carry their full names `group:task`. A member can itself
//! be a group (`plan("g1:g2:t2") = task` nests `g1:g2` in `g1`). Everything
//! that runs or orders tasks sees the leaf tasks, with the `Dependencies` of
//! every enclosing group added to each; `buildtool group` runs every task in
//! the group, nested groups included.

#[cfg(not(target_arch = "wasm32"))]
use super::{check_cancellation, fields, new_task_array, string_row, RuntimeContext};
use super::{decode_task_names, invalid, task_array, task_name, task_object, task_property};
#[cfg(not(target_arch = "wasm32"))]
use crate::execution::RootedValue;
use crate::BuiltinResult;
use runmat_types::StaticClassIdentity;
use runmat_value::{ObjectInstance, Value};

pub(crate) const GROUP: StaticClassIdentity = runmat_types::standard::BUILD_TASK_GROUP;
pub(crate) const MEMBERS: &str = "Tasks";

pub(crate) fn is_group(task: &ObjectInstance) -> bool {
    task.class_name().is(GROUP)
}

/// Split `group:task` at its first colon.
pub(crate) fn split_member_name(name: &str) -> Option<(&str, &str)> {
    name.split_once(':')
}

#[cfg(not(target_arch = "wasm32"))]
fn group_member_error(name: &str) -> crate::RuntimeError {
    crate::build_runtime_error(format!(
        "TaskGroup requires matlab.buildtool.Task values, and `{name}` is a task group; nest a group with a colon name such as plan(\"g1:g2:t\") = task"
    ))
    .with_identifier("RunMat:buildplan:NestedTaskGroup")
    .build()
}

#[cfg(not(target_arch = "wasm32"))]
fn not_a_group(name: &str) -> crate::RuntimeError {
    crate::build_runtime_error(format!("task `{name}` is not a task group"))
        .with_identifier("RunMat:buildplan:NotATaskGroup")
        .build()
}

/// The member values of a group, in order.
pub(crate) fn members(group: &ObjectInstance) -> BuiltinResult<Vec<&Value>> {
    match task_property(group, MEMBERS)? {
        Value::ObjectArray(tasks) => Ok(tasks.data().iter().collect()),
        Value::Object(_) => Ok(vec![task_property(group, MEMBERS)?]),
        _ => Err(invalid("a TaskGroup has no typed Tasks row")),
    }
}

#[cfg(not(target_arch = "wasm32"))]
/// The member name after the group prefix: `explore` for `mex:explore`,
/// `t2` for `g1:g2:t2`.
fn short_name(name: &str) -> &str {
    name.rsplit_once(':').map_or(name, |(_, member)| member)
}

#[cfg(not(target_arch = "wasm32"))]
/// Construct a group value named `name` (empty until a Plan names it) whose
/// members are named `name:short` (or `short` while unnamed).
pub(crate) fn materialize(
    runtime: &RuntimeContext,
    name: &str,
    description: &Value,
    dependencies: &Value,
    members: &[(String, &Value)],
) -> BuiltinResult<RootedValue> {
    let mut renamed = Vec::with_capacity(members.len());
    for (short, member) in members {
        check_cancellation(runtime)?;
        super::validate_task_name(short)?;
        let object = task_object(member)?;
        let full = if name.is_empty() {
            short.clone()
        } else {
            format!("{name}:{short}")
        };
        if is_group(object) {
            renamed.push(normalize(runtime, object, &full)?);
        } else {
            renamed.push(super::normalize_member_name(runtime, member, &full)?);
        }
    }
    let values = renamed.iter().map(RootedValue::value).collect::<Vec<_>>();
    let tasks = new_task_array(runtime, &values)?;
    let actions = runtime.materialize_task_actions(&[])?;
    let inputs = super::incremental::file_collection(runtime, "", &[])?;
    let outputs = super::incremental::file_collection(runtime, "", &[])?;
    fields(
        runtime,
        GROUP,
        &[
            ("Name", Value::string(name)),
            ("Description", description.clone()),
            ("Dependencies", dependencies.clone()),
            ("Actions", actions.value().clone()),
            ("Inputs", inputs.value().clone()),
            ("Outputs", outputs.value().clone()),
            ("DisableIncremental", Value::Bool(false)),
            (MEMBERS, tasks.value().clone()),
        ],
    )
}

#[cfg(not(target_arch = "wasm32"))]
/// `matlab.buildtool.TaskGroup(tasks, TaskNames=, Description=, Dependencies=)`.
pub(crate) fn construct(
    runtime: &RuntimeContext,
    tasks: &Value,
    names: Option<Vec<String>>,
    description: &str,
    dependencies: Option<&Value>,
) -> BuiltinResult<RootedValue> {
    let values: Vec<&Value> = match tasks {
        Value::ObjectArray(array) => array.data().iter().collect(),
        value @ Value::Object(_) => vec![value],
        _ => {
            return Err(invalid(
                "TaskGroup requires a row vector of matlab.buildtool.Task values",
            ))
        }
    };
    construct_members(runtime, values, names, description, dependencies)
}

#[cfg(not(target_arch = "wasm32"))]
/// A TaskGroup of the given member Task values (`TaskGroup` and the
/// `forEachFile` factories).
pub(crate) fn construct_members(
    runtime: &RuntimeContext,
    values: Vec<&Value>,
    names: Option<Vec<String>>,
    description: &str,
    dependencies: Option<&Value>,
) -> BuiltinResult<RootedValue> {
    for value in &values {
        let object = task_object(value)?;
        if is_group(object) {
            return Err(group_member_error(task_name(object)?));
        }
    }
    let names = match names {
        Some(names) if names.len() != values.len() => {
            return Err(crate::build_runtime_error(
                "TaskNames must name each task of the group once",
            )
            .with_identifier("RunMat:buildplan:InvalidTaskNames")
            .build())
        }
        Some(names) => names,
        None => (1..=values.len())
            .map(|index| format!("task{index}"))
            .collect(),
    };
    for (index, name) in names.iter().enumerate() {
        if names[..index].contains(name) {
            return Err(crate::build_runtime_error(format!(
                "more than one task of the group is named `{name}`"
            ))
            .with_identifier("RunMat:buildplan:DuplicateTaskName")
            .build());
        }
    }
    let deps = dependencies
        .map(|value| decode_task_names(value, "Dependencies"))
        .transpose()?
        .unwrap_or_default();
    let deps = deps.iter().map(String::as_str).collect::<Vec<_>>();
    let members = names.into_iter().zip(values).collect::<Vec<_>>();
    materialize(
        runtime,
        "",
        &Value::string(description),
        &string_row(&deps)?,
        &members,
    )
}

#[cfg(not(target_arch = "wasm32"))]
/// Re-normalize a group value under `name` (a Plan key or its own name):
/// its members take the names `name:short`.
pub(crate) fn normalize(
    runtime: &RuntimeContext,
    group: &ObjectInstance,
    name: &str,
) -> BuiltinResult<RootedValue> {
    use crate::builtins::common::validation::value_text_scalar_string;
    let description = value_text_scalar_string(task_property(group, "Description")?)
        .ok_or_else(|| invalid("Description must be a string scalar or character row"))?;
    let deps = decode_task_names(task_property(group, "Dependencies")?, "Dependencies")?;
    let deps = deps.iter().map(String::as_str).collect::<Vec<_>>();
    let members = members(group)?
        .into_iter()
        .map(|member| {
            Ok((
                short_name(task_name(task_object(member)?)?).to_owned(),
                member,
            ))
        })
        .collect::<BuiltinResult<Vec<_>>>()?;
    materialize(
        runtime,
        name,
        &Value::string(description),
        &string_row(&deps)?,
        &members,
    )
}

#[cfg(not(target_arch = "wasm32"))]
/// Find `group:member` (or `g1:g2:member`, a nested group or a task in one)
/// in a Plan value.
pub(crate) fn named_member<'a>(plan: &'a Value, name: &str) -> BuiltinResult<&'a Value> {
    let (group_name, _) = split_member_name(name).ok_or_else(|| not_a_group(name))?;
    let mut group = find_group(plan, group_name)?.ok_or_else(|| unknown(name))?;
    let mut prefix_len = group_name.len();
    loop {
        let next = name[prefix_len + 1..]
            .find(':')
            .map_or(name.len(), |offset| prefix_len + 1 + offset);
        let prefix = &name[..next];
        let mut found = None;
        for value in members(group)? {
            if task_name(task_object(value)?)? == prefix {
                found = Some(value);
                break;
            }
        }
        let value = found.ok_or_else(|| unknown(name))?;
        if next == name.len() {
            return Ok(value);
        }
        let object = task_object(value)?;
        if !is_group(object) {
            return Err(not_a_group(prefix));
        }
        group = object;
        prefix_len = next;
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn unknown(name: &str) -> crate::RuntimeError {
    crate::build_runtime_error(format!("no task is named `{name}`"))
        .with_identifier("RunMat:buildplan:UnknownTask")
        .build()
}

#[cfg(not(target_arch = "wasm32"))]
fn find_group<'a>(plan: &'a Value, name: &str) -> BuiltinResult<Option<&'a ObjectInstance>> {
    for value in task_array(plan)?.data() {
        let task = task_object(value)?;
        if task_name(task)? == name {
            return if is_group(task) {
                Ok(Some(task))
            } else {
                Err(not_a_group(name))
            };
        }
    }
    Ok(None)
}

#[cfg(not(target_arch = "wasm32"))]
/// `plan("group:member") = task`: add or replace the member in the group,
/// creating the group when the Plan has none by that name. A longer name
/// (`plan("g1:g2:t2") = task`) edits, or creates, the nested groups on the
/// way. Returns the top group value to store under the group's key.
pub(crate) fn propose_member(
    runtime: &RuntimeContext,
    plan: &Value,
    key: &str,
    rhs: &Value,
) -> BuiltinResult<(String, RootedValue)> {
    let (group_name, rest) = split_member_name(key).ok_or_else(|| not_a_group(key))?;
    super::validate_task_name(group_name)?;
    for segment in rest.split(':') {
        super::validate_task_name(segment)?;
    }
    let group = find_group(plan, group_name)?;
    let value = group_with_member(runtime, group, group_name, rest, rhs)?;
    Ok((group_name.to_owned(), value))
}

#[cfg(not(target_arch = "wasm32"))]
/// The group `name` (from `group`, or new and empty) with `rhs` stored at
/// the member path `rest` (`t` or `g2:t`).
fn group_with_member(
    runtime: &RuntimeContext,
    group: Option<&ObjectInstance>,
    name: &str,
    rest: &str,
    rhs: &Value,
) -> BuiltinResult<RootedValue> {
    let (member, deeper) = match rest.split_once(':') {
        Some((member, deeper)) => (member, Some(deeper)),
        None => (rest, None),
    };
    let full = format!("{name}:{member}");
    let existing = match group {
        Some(group) => self::members(group)?,
        None => Vec::new(),
    };
    // A nested path rebuilds the inner group first; it must outlive the
    // member list that borrows it.
    let inner = match deeper {
        Some(deeper) => {
            let mut inner_group = None;
            for value in &existing {
                let object = task_object(value)?;
                if task_name(object)? == full {
                    if !is_group(object) {
                        return Err(not_a_group(&full));
                    }
                    inner_group = Some(object);
                }
            }
            Some(group_with_member(runtime, inner_group, &full, deeper, rhs)?)
        }
        None => None,
    };
    let new_member = inner.as_ref().map_or(rhs, RootedValue::value);
    let mut members = Vec::with_capacity(existing.len() + 1);
    let mut replaced = false;
    for value in existing {
        let short = short_name(task_name(task_object(value)?)?).to_owned();
        if short == member {
            members.push((short, new_member));
            replaced = true;
        } else {
            members.push((short, value));
        }
    }
    if !replaced {
        members.push((member.to_owned(), new_member));
    }
    let empty = string_row(&[])?;
    let (description, dependencies) = match group {
        Some(group) => (
            task_property(group, "Description")?.clone(),
            task_property(group, "Dependencies")?.clone(),
        ),
        None => (Value::string(""), empty),
    };
    materialize(runtime, name, &description, &dependencies, &members)
}

/// One task that runs, with the dependencies its group adds.
pub(crate) struct LeafTask<'a> {
    pub task: &'a ObjectInstance,
    pub group_dependencies: Vec<String>,
}

/// One group of a Plan: its name, description and member names in order.
#[derive(Clone, Debug, PartialEq)]
#[doc(hidden)]
pub struct AuthoredTaskGroup {
    pub name: String,
    pub description: String,
    pub members: Vec<String>,
}

/// Every task of a Plan that runs: plain tasks, and each group's tasks
/// (nested groups included) in place of the group. Also returns the groups,
/// nested ones under their full names, each listing every task it runs.
pub(crate) fn leaf_tasks(
    plan: &Value,
) -> BuiltinResult<(Vec<LeafTask<'_>>, Vec<AuthoredTaskGroup>)> {
    let mut leaves = Vec::new();
    let mut groups = Vec::new();
    for value in task_array(plan)?.data() {
        collect_leaves(task_object(value)?, &[], &mut leaves, &mut groups)?;
    }
    Ok((leaves, groups))
}

fn collect_leaves<'a>(
    task: &'a ObjectInstance,
    inherited: &[String],
    leaves: &mut Vec<LeafTask<'a>>,
    groups: &mut Vec<AuthoredTaskGroup>,
) -> BuiltinResult<()> {
    if !is_group(task) {
        leaves.push(LeafTask {
            task,
            group_dependencies: inherited.to_vec(),
        });
        return Ok(());
    }
    let mut group_dependencies = inherited.to_vec();
    for name in decode_task_names(task_property(task, "Dependencies")?, "Dependencies")? {
        if !group_dependencies.contains(&name) {
            group_dependencies.push(name);
        }
    }
    let first_leaf = leaves.len();
    let index = groups.len();
    groups.push(AuthoredTaskGroup {
        name: task_name(task)?.to_owned(),
        description: string_scalar_or_empty(task_property(task, "Description")?),
        members: Vec::new(),
    });
    for member in members(task)? {
        collect_leaves(task_object(member)?, &group_dependencies, leaves, groups)?;
    }
    groups[index].members = leaves[first_leaf..]
        .iter()
        .map(|leaf| task_name(leaf.task).map(str::to_owned))
        .collect::<BuiltinResult<_>>()?;
    Ok(())
}

fn string_scalar_or_empty(value: &Value) -> String {
    crate::builtins::common::validation::value_text_scalar_string(value).unwrap_or_default()
}

#[cfg(not(target_arch = "wasm32"))]
/// One node of the `plot(plan)` graph and the tasks whose files it uses.
pub(crate) struct GraphNode<'a> {
    pub name: String,
    pub dependencies: Vec<String>,
    pub tasks: Vec<&'a ObjectInstance>,
}

#[cfg(not(target_arch = "wasm32"))]
/// The tasks `plot(plan)` draws. With `show_all` false a group is one node
/// that depends on whatever its members depend on outside the group; with
/// `show_all` true its members are nodes. Dependency names that name a
/// group expand to its members (`show_all`) or a member name maps to its
/// group (not `show_all`).
pub(crate) fn graph_nodes(plan: &Value, show_all: bool) -> BuiltinResult<Vec<GraphNode<'_>>> {
    let (leaves, groups) = leaf_tasks(plan)?;
    let mut nodes: Vec<GraphNode<'_>> = Vec::new();
    for leaf in &leaves {
        let name = task_name(leaf.task)?.to_owned();
        let mut deps =
            decode_task_names(task_property(leaf.task, "Dependencies")?, "Dependencies")?;
        deps.extend(leaf.group_dependencies.iter().cloned());
        let node = match split_member_name(&name) {
            Some((group, _)) if !show_all => group.to_owned(),
            _ => name,
        };
        if let Some(existing) = nodes.iter_mut().find(|existing| existing.name == node) {
            existing.dependencies.extend(deps);
            existing.tasks.push(leaf.task);
        } else {
            nodes.push(GraphNode {
                name: node,
                dependencies: deps,
                tasks: vec![leaf.task],
            });
        }
    }
    for node in &mut nodes {
        let mut mapped: Vec<String> = Vec::new();
        for dep in node.dependencies.drain(..) {
            let targets = match groups.iter().find(|group| group.name == dep) {
                Some(group) if show_all => group.members.clone(),
                _ => match split_member_name(&dep) {
                    Some((group, _)) if !show_all => vec![group.to_owned()],
                    _ => vec![dep],
                },
            };
            for target in targets {
                if target != node.name && !mapped.contains(&target) {
                    mapped.push(target);
                }
            }
        }
        node.dependencies = mapped;
    }
    Ok(nodes)
}

#[cfg(not(target_arch = "wasm32"))]
/// The Plan with every `group:task` member inside its TaskGroup element (the
/// shape of the Plan a BuildFile returns), from a Plan whose `Tasks` row lists
/// the leaf tasks by full name. `None` when no task belongs to a group.
pub(crate) fn grouped_plan(
    runtime: &RuntimeContext,
    plan: &Value,
) -> BuiltinResult<Option<RootedValue>> {
    let tasks = task_array(plan)?;
    let mut entries = Vec::with_capacity(tasks.len());
    for value in tasks.data() {
        entries.push((task_name(task_object(value)?)?.to_owned(), value));
    }
    if !entries.iter().any(|(name, _)| name.contains(':')) {
        return Ok(None);
    }
    let nested = nest_members(runtime, "", &entries)?;
    let values = nested
        .iter()
        .map(|(_, value)| value.value())
        .collect::<Vec<_>>();
    let tasks = new_task_array(runtime, &values)?;
    let object = super::plan_object(plan)?;
    let property = |name: &str| {
        object
            .property(name)
            .cloned()
            .ok_or_else(|| invalid("a Plan lacks a stored property"))
    };
    super::plan_fields(
        runtime,
        property("RootFolder")?,
        property("DefaultTasks")?,
        tasks.value().clone(),
        object.property("Project"),
    )
    .map(Some)
}

/// One element at a nesting level: its short name, the members of a group
/// (empty for a task), and the task value for a task (`None` for a group).
#[cfg(not(target_arch = "wasm32"))]
type NestedEntry<'a> = (String, Vec<(String, &'a Value)>, Option<&'a Value>);

#[cfg(not(target_arch = "wasm32"))]
/// The elements at one nesting level: a task named without a further colon
/// stays as it is; the members of `g:...` become one TaskGroup `g`, in the
/// order the group first appears.
fn nest_members(
    runtime: &RuntimeContext,
    prefix: &str,
    entries: &[(String, &Value)],
) -> BuiltinResult<Vec<(String, RootedValue)>> {
    let mut order: Vec<NestedEntry<'_>> = Vec::new();
    for (name, value) in entries {
        check_cancellation(runtime)?;
        match split_member_name(name) {
            None => order.push((name.clone(), Vec::new(), Some(*value))),
            Some((group, rest)) => match order
                .iter_mut()
                .find(|(key, _, leaf)| key == group && leaf.is_none())
            {
                Some((_, members, _)) => members.push((rest.to_owned(), *value)),
                None => order.push((group.to_owned(), vec![(rest.to_owned(), *value)], None)),
            },
        }
    }
    let mut out = Vec::with_capacity(order.len());
    for (key, members, leaf) in order {
        if let Some(leaf) = leaf {
            out.push((key, RootedValue::in_context(leaf.clone(), runtime)?));
            continue;
        }
        let full = if prefix.is_empty() {
            key.clone()
        } else {
            format!("{prefix}:{key}")
        };
        let inner = nest_members(runtime, &full, &members)?;
        let inner = inner
            .iter()
            .map(|(short, value)| (short.clone(), value.value()))
            .collect::<Vec<_>>();
        let group = materialize(
            runtime,
            &full,
            &Value::string(""),
            &string_row(&[])?,
            &inner,
        )?;
        out.push((key, group));
    }
    Ok(out)
}
