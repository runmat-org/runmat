use super::*;

fn task(name: &str, dependencies: &[&str]) -> PlanGraphTask {
    PlanGraphTask {
        name: name.into(),
        dependencies: dependencies.iter().map(|name| (*name).into()).collect(),
    }
}

#[test]
fn plan_graph_layers_dependents_above_their_dependencies() {
    // The documented example: archive depends on mex; clean stands alone.
    let layout = layout(&[
        task("archive", &["mex"]),
        task("clean", &[]),
        task("mex", &[]),
    ])
    .unwrap();
    assert_eq!(layout.edges, vec![(0, 2)]);
    assert_eq!(layout.y, vec![0.0, 0.0, -1.0]);
    assert_eq!(layout.x, vec![-0.5, 0.5, 0.0]);
    let (xs, ys) = edge_polyline(&layout);
    // One shaft and two arrowhead strokes, each followed by NaN.
    assert_eq!(xs.len(), 9);
    assert!(ys[1] > -1.0 && ys[1] < -0.9, "the shaft stops short of mex");
    assert!(xs[2].is_nan() && ys[5].is_nan());
}

#[test]
fn plan_graph_places_a_task_below_its_lowest_dependent() {
    let layout = layout(&[task("a", &["b", "c"]), task("b", &["c"]), task("c", &[])]).unwrap();
    assert_eq!(layout.y, vec![0.0, -1.0, -2.0]);
    assert_eq!(layout.edges, vec![(0, 1), (0, 2), (1, 2)]);
}

#[test]
fn plan_graph_rejects_cyclic_dependencies() {
    let err = layout(&[task("a", &["b"]), task("b", &["a"])]).unwrap_err();
    assert_eq!(
        err.identifier(),
        Some("RunMat:buildplan:CyclicDependencies")
    );
}

#[test]
fn plot_options_accept_show_all_tasks_only() {
    assert!(!parse_options(&[]).unwrap());
    assert!(parse_options(&[Value::from("ShowAllTasks"), Value::Bool(true)]).unwrap());
    assert!(parse_options(&[Value::from("showalltasks"), Value::Num(0.0)]).is_ok());
    assert!(parse_options(&[Value::from("ShowAllTasks"), Value::Num(2.0)]).is_err());
    assert!(parse_options(&[Value::from("Layout"), Value::from("force")]).is_err());
}
