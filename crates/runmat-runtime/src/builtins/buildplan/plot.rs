//! `plot(plan)`: draw the tasks of a Plan as a layered dependency graph.
//!
//! Each task is a node labeled with its name. An edge with an arrowhead runs
//! from a task to each task it depends on. Tasks that no task depends on sit
//! in the top layer; every other task sits one layer below the lowest task
//! that depends on it.

use super::error;
use crate::context::PlanGraphTask;
use crate::{call::BuiltinArguments, BuiltinResult};
use runmat_value::Value;

/// Node and edge color of a dependency graph plot.
#[cfg(feature = "plot-core")]
const GRAPH_COLOR: [f64; 3] = [0.0, 0.447, 0.741];
/// Distance an edge stops short of the node it points to.
#[cfg(any(test, feature = "plot-core"))]
const NODE_GAP: f64 = 0.06;
/// Length and half-angle (radians) of an edge arrowhead.
#[cfg(any(test, feature = "plot-core"))]
const ARROW_LENGTH: f64 = 0.12;
#[cfg(any(test, feature = "plot-core"))]
const ARROW_ANGLE: f64 = 0.4;

#[runmat_macros::runtime_builtin(
    name = "matlab.buildtool.Plan.plot",
    binding_variant = "default",
    context = true,
    requested_outputs = true,
    builtin_path = "crate::builtins::buildplan::plot"
)]
async fn plan_plot(
    runtime: Option<crate::context::RuntimeContext>,
    requested_outputs: Option<usize>,
    arguments: BuiltinArguments,
) -> BuiltinResult<Value> {
    let _runtime = super::plan_method_context(runtime)?;
    if requested_outputs.is_some_and(|count| count > 0) {
        return Err(error(
            "RunMat:buildplan:TooManyOutputs",
            "plot(plan) returns no outputs",
        ));
    }
    let Some(plan @ Value::Object(object)) = arguments.first() else {
        return Err(invalid_input());
    };
    if !object.is_class(runmat_types::standard::BUILD_PLAN) {
        return Err(invalid_input());
    }
    let options = arguments.iter().skip(1).cloned().collect::<Vec<_>>();
    let show_all = parse_options(&options)?;
    let layout = layout(&crate::context::plan_dependency_graph(plan, show_all)?)?;
    draw(&layout).await?;
    Ok(Value::output_list(Vec::new()))
}

fn invalid_input() -> crate::RuntimeError {
    error(
        "RunMat:buildplan:InvalidPlotInput",
        "plot requires a scalar Plan, optionally followed by ShowAllTasks=tf",
    )
}

/// Accept `ShowAllTasks=tf`: true draws each task group's members, false
/// (the default) draws one node per group.
fn parse_options(options: &[Value]) -> BuiltinResult<bool> {
    use crate::builtins::common::validation::value_text_scalar_string;
    match options {
        [] => Ok(false),
        [name, value]
            if value_text_scalar_string(name)
                .is_some_and(|name| name.eq_ignore_ascii_case("ShowAllTasks")) =>
        {
            crate::context::decode_show_all_tasks(value)
        }
        _ => Err(invalid_input()),
    }
}

/// Node positions and edges of a dependency graph.
#[derive(Debug, PartialEq)]
pub(super) struct GraphLayout {
    pub names: Vec<String>,
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    /// `(dependent, depended_on)` node indices.
    pub edges: Vec<(usize, usize)>,
}

/// Place every task on a layer: layer 0 holds the tasks nothing depends on,
/// and an edge always points one or more layers down. Within a layer, tasks
/// keep plan order and are centered on x = 0.
pub(super) fn layout(tasks: &[PlanGraphTask]) -> BuiltinResult<GraphLayout> {
    let index = |name: &str| tasks.iter().position(|task| task.name == name);
    let mut edges = Vec::new();
    for (from, task) in tasks.iter().enumerate() {
        for dependency in &task.dependencies {
            if let Some(to) = index(dependency) {
                if !edges.contains(&(from, to)) {
                    edges.push((from, to));
                }
            }
        }
    }
    let n = tasks.len();
    let mut incoming = vec![0usize; n];
    for &(_, to) in &edges {
        incoming[to] += 1;
    }
    let mut layer = vec![0usize; n];
    let mut ready: Vec<usize> = (0..n).filter(|&node| incoming[node] == 0).collect();
    let mut placed = 0;
    while let Some(node) = ready.pop() {
        placed += 1;
        for &(from, to) in &edges {
            if from == node {
                layer[to] = layer[to].max(layer[node] + 1);
                incoming[to] -= 1;
                if incoming[to] == 0 {
                    ready.push(to);
                }
            }
        }
    }
    if placed != n {
        return Err(error(
            "RunMat:buildplan:CyclicDependencies",
            "plot requires a plan whose task dependencies have no cycle",
        ));
    }
    let mut x = vec![0.0; n];
    let depth = layer.iter().copied().max().unwrap_or(0);
    for level in 0..=depth {
        let members: Vec<usize> = (0..n).filter(|&node| layer[node] == level).collect();
        let center = (members.len() as f64 - 1.0) / 2.0;
        for (slot, node) in members.into_iter().enumerate() {
            x[node] = slot as f64 - center;
        }
    }
    Ok(GraphLayout {
        names: tasks.iter().map(|task| task.name.clone()).collect(),
        x,
        y: layer.iter().map(|&level| -(level as f64)).collect(),
        edges,
    })
}

/// Edge line segments and arrowheads as one NaN-separated polyline.
#[cfg(any(test, feature = "plot-core"))]
pub(super) fn edge_polyline(layout: &GraphLayout) -> (Vec<f64>, Vec<f64>) {
    let (mut xs, mut ys) = (Vec::new(), Vec::new());
    for &(from, to) in &layout.edges {
        let (x0, y0, x1, y1) = (layout.x[from], layout.y[from], layout.x[to], layout.y[to]);
        let angle = (y1 - y0).atan2(x1 - x0);
        let tip_x = x1 - NODE_GAP * angle.cos();
        let tip_y = y1 - NODE_GAP * angle.sin();
        xs.extend([x0, tip_x, f64::NAN]);
        ys.extend([y0, tip_y, f64::NAN]);
        for side in [ARROW_ANGLE, -ARROW_ANGLE] {
            xs.extend([tip_x, tip_x - ARROW_LENGTH * (angle + side).cos(), f64::NAN]);
            ys.extend([tip_y, tip_y - ARROW_LENGTH * (angle + side).sin(), f64::NAN]);
        }
    }
    (xs, ys)
}

#[cfg(feature = "plot-core")]
async fn draw(layout: &GraphLayout) -> BuiltinResult<()> {
    use crate::call_builtin_async;
    let row = |data: Vec<f64>| -> BuiltinResult<Value> {
        let columns = data.len();
        runmat_value::Tensor::new(data, vec![1, columns])
            .map(Value::Tensor)
            .map_err(|err| crate::build_runtime_error(format!("plot: {err}")).build())
    };
    let color = || row(GRAPH_COLOR.to_vec());
    let held = crate::builtins::plotting::state::current_hold_enabled();
    let (edge_x, edge_y) = edge_polyline(layout);
    let (node_x, node_y) = if layout.names.is_empty() {
        (vec![f64::NAN], vec![f64::NAN])
    } else {
        (layout.x.clone(), layout.y.clone())
    };
    call_builtin_async(
        "plot",
        &[
            row(node_x)?,
            row(node_y)?,
            Value::from("o"),
            Value::from("MarkerSize"),
            Value::Num(4.0),
            Value::from("MarkerFaceColor"),
            color()?,
            Value::from("Color"),
            color()?,
        ],
    )
    .await?;
    let result = async {
        call_builtin_async("hold", &[Value::from("on")]).await?;
        if !edge_x.is_empty() {
            call_builtin_async(
                "plot",
                &[
                    row(edge_x)?,
                    row(edge_y)?,
                    Value::from("-"),
                    Value::from("Color"),
                    color()?,
                ],
            )
            .await?;
        }
        for (node, name) in layout.names.iter().enumerate() {
            call_builtin_async(
                "text",
                &[
                    Value::Num(layout.x[node] + 0.05),
                    Value::Num(layout.y[node]),
                    Value::from(name.as_str()),
                ],
            )
            .await?;
        }
        if !layout.names.is_empty() {
            let bounds = |values: &[f64]| {
                let low = values.iter().copied().fold(f64::INFINITY, f64::min);
                let high = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                (low - 0.5, high + 0.5)
            };
            let (x_low, x_high) = bounds(&layout.x);
            let (y_low, y_high) = bounds(&layout.y);
            call_builtin_async("xlim", &[row(vec![x_low, x_high + 0.5])?]).await?;
            call_builtin_async("ylim", &[row(vec![y_low, y_high])?]).await?;
        }
        Ok::<(), crate::RuntimeError>(())
    }
    .await;
    if !held {
        call_builtin_async("hold", &[Value::from("off")]).await?;
    }
    result
}

#[cfg(not(feature = "plot-core"))]
async fn draw(_layout: &GraphLayout) -> BuiltinResult<()> {
    Err(crate::plotting_hooks::unavailable_presentation())
}

#[cfg(test)]
mod tests {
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
}
