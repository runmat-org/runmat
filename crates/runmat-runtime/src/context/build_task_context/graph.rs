//! The task dependency graph of an authored Plan, for `plot(plan)`.

#[cfg(not(target_arch = "wasm32"))]
use super::task_property;
#[cfg(not(target_arch = "wasm32"))]
use crate::BuiltinResult;
#[cfg(not(target_arch = "wasm32"))]
use runmat_value::Value;
use std::path::{Component, Path, PathBuf};

/// One task of a Plan with the names of the tasks it depends on, in the
/// order the Plan lists its tasks.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct PlanGraphTask {
    pub name: String,
    pub dependencies: Vec<String>,
}

/// Read every task name and its dependencies from a Plan value. A task
/// depends on the tasks named in its `Dependencies` and, as in MATLAB, on
/// every task whose `Outputs` its `Inputs` use.
///
/// A task group is one node unless `show_all` is true, when its members are
/// the nodes (`plot(plan, ShowAllTasks=true)`).
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn plan_dependency_graph(
    plan: &Value,
    show_all: bool,
) -> BuiltinResult<Vec<PlanGraphTask>> {
    let mut tasks = Vec::new();
    let mut files = Vec::new();
    for node in super::task_group::graph_nodes(plan, show_all)? {
        let mut node_files = TaskFiles::default();
        for task in &node.tasks {
            node_files.inputs.extend(super::decode_file_patterns(
                task_property(task, "Inputs")?,
                "Inputs",
            )?);
            node_files.outputs.extend(super::decode_file_patterns(
                task_property(task, "Outputs")?,
                "Outputs",
            )?);
        }
        tasks.push(PlanGraphTask {
            name: node.name,
            dependencies: node.dependencies,
        });
        files.push(node_files);
    }
    add_output_dependencies(&mut tasks, &files);
    Ok(tasks)
}

/// Give the runner the same edges `plot(plan)` draws: `buildtool` and
/// `Plan.run` order, skip and fail tasks by declared plus inferred
/// dependencies. The Task values keep their declared `Dependencies`.
pub(crate) fn add_authored_output_dependencies(tasks: &mut [super::AuthoredBuildTask<'_>]) {
    let mut graph: Vec<PlanGraphTask> = tasks
        .iter()
        .map(|task| PlanGraphTask {
            name: task.name.to_string(),
            dependencies: task.dependencies.clone(),
        })
        .collect();
    let files: Vec<TaskFiles> = tasks
        .iter()
        .map(|task| TaskFiles {
            inputs: task.incremental.inputs.clone(),
            outputs: task.incremental.outputs.clone(),
        })
        .collect();
    add_output_dependencies(&mut graph, &files);
    for (task, inferred) in tasks.iter_mut().zip(graph) {
        task.dependencies = inferred.dependencies;
    }
}

/// The declared `Inputs` and `Outputs` patterns of one task.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct TaskFiles {
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
}

/// Add an edge from each task to every other task that lists one of its
/// input paths or patterns among its outputs. Paths compare after lexical
/// normalization (`.` segments removed, `..` folded), so `out/a.p` and
/// `./out/a.p` under the same root match. Declared dependencies keep their
/// order; inferred ones follow in plan order without duplicates.
pub(crate) fn add_output_dependencies(tasks: &mut [PlanGraphTask], files: &[TaskFiles]) {
    let outputs: Vec<Vec<PathBuf>> = files
        .iter()
        .map(|task| task.outputs.iter().map(|path| normalize(path)).collect())
        .collect();
    for (dependent, task_files) in files.iter().enumerate() {
        let inputs: Vec<PathBuf> = task_files
            .inputs
            .iter()
            .map(|path| normalize(path))
            .collect();
        for (producer, produced) in outputs.iter().enumerate() {
            if producer == dependent || !produced.iter().any(|path| inputs.contains(path)) {
                continue;
            }
            let name = tasks[producer].name.clone();
            if !tasks[dependent].dependencies.contains(&name) {
                tasks[dependent].dependencies.push(name);
            }
        }
    }
}

fn normalize(path: &str) -> PathBuf {
    let mut normalized = PathBuf::new();
    for component in Path::new(path).components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir if normalized.file_name().is_some() => {
                normalized.pop();
            }
            other => normalized.push(other.as_os_str()),
        }
    }
    normalized
}

/// Read the `ShowAllTasks` option of `plot(plan)`.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn decode_show_all_tasks(value: &Value) -> BuiltinResult<bool> {
    super::builtin_tasks::logical(value, "ShowAllTasks")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn task(name: &str, dependencies: &[&str]) -> PlanGraphTask {
        PlanGraphTask {
            name: name.to_string(),
            dependencies: dependencies.iter().map(|name| name.to_string()).collect(),
        }
    }

    fn files(inputs: &[&str], outputs: &[&str]) -> TaskFiles {
        TaskFiles {
            inputs: inputs.iter().map(|path| path.to_string()).collect(),
            outputs: outputs.iter().map(|path| path.to_string()).collect(),
        }
    }

    #[test]
    fn plan_graph_infers_a_dependency_from_outputs_used_as_inputs() {
        // The R2026a plot(plan) example: archive's Inputs are mex's outputs.
        let mut tasks = vec![task("clean", &[]), task("mex", &[]), task("archive", &[])];
        add_output_dependencies(
            &mut tasks,
            &[
                files(&[], &[]),
                files(&["/p/mex/a.c"], &["/p/toolbox/a.mex"]),
                files(&["/p/./toolbox/a.mex"], &["/p/toolbox.zip"]),
            ],
        );
        assert_eq!(tasks[2].dependencies, vec!["mex".to_string()]);
        assert!(tasks[0].dependencies.is_empty() && tasks[1].dependencies.is_empty());
    }

    #[test]
    fn plan_graph_keeps_declared_dependencies_first_without_duplicates() {
        let mut tasks = vec![task("a", &[]), task("b", &[]), task("c", &["b", "a"])];
        add_output_dependencies(
            &mut tasks,
            &[
                files(&[], &["/p/a.out"]),
                files(&[], &["/p/b.out"]),
                files(&["/p/a.out", "/p/b.out", "/p/c.out"], &["/p/c.out"]),
            ],
        );
        assert_eq!(
            tasks[2].dependencies,
            vec!["b".to_string(), "a".to_string()]
        );
    }
}
