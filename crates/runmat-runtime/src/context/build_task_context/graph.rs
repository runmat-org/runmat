//! The task dependency graph of an authored Plan, for `plot(plan)`.

use super::{decode_task_names, task_array, task_name, task_object, task_property};
use crate::BuiltinResult;
use runmat_value::Value;

/// One task of a Plan with the names of the tasks it depends on, in the
/// order the Plan lists its tasks.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct PlanGraphTask {
    pub name: String,
    pub dependencies: Vec<String>,
}

/// Read every task name and its declared Dependencies from a Plan value.
pub(crate) fn plan_dependency_graph(plan: &Value) -> BuiltinResult<Vec<PlanGraphTask>> {
    task_array(plan)?
        .data()
        .iter()
        .map(|task| {
            let task = task_object(task)?;
            Ok(PlanGraphTask {
                name: task_name(task)?.to_string(),
                dependencies: decode_task_names(
                    task_property(task, "Dependencies")?,
                    "Dependencies",
                )?,
            })
        })
        .collect()
}

/// Read the `ShowAllTasks` option of `plot(plan)`.
pub(crate) fn decode_show_all_tasks(value: &Value) -> BuiltinResult<bool> {
    super::builtin_tasks::logical(value, "ShowAllTasks")
}
