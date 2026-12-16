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
