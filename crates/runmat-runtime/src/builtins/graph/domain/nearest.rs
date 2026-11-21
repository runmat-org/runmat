//! Radius queries over the shared graph path engine.

use super::entrypoints::{select_two_output_request, TwoOutputRequest};
use super::paths::input::{self, GraphInputs, GraphName, SelectedInput};
use super::paths::{PathDirection, PathMethod, PathWorkspace, ShortestPaths};
use super::*;
use crate::execution::RootedValueSequence;

mod output;
const NAME: &str = "nearest";

#[runtime_builtin(
    name = "nearest",
    binding_variant = "default",
    builtin_path = "crate::builtins::graph",
    context = true,
    output_sequence = true
)]
pub(super) async fn nearest_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    graph: Value,
    source: Value,
    radius: Value,
    options: crate::call::BuiltinArguments,
) -> BuiltinResult<RootedValueSequence> {
    let runtime = runtime.as_ref();
    let outputs =
        select_two_output_request(NAME, crate::output_count::current_output_count_in(runtime))?;
    let (direction, method) = nearest_options(&graph, &options)?;
    if matches!(source, Value::Cell(_)) {
        return Err(graph_error(
            NAME,
            "nearest: source must be a node index or scalar name",
        ));
    }
    let workspace = PathWorkspace::capture(runtime, NAME)?;
    let radius = SelectedInput::select(&radius, runtime, &workspace).await?;
    let limit = input::radius(radius.value(), NAME)?;
    let source = SelectedInput::select(&source, runtime, &workspace).await?;
    let fields = GraphInputs::select(&graph, runtime, &workspace).await?;
    let graph = fields.decode(&workspace)?;
    let (start, named) = graph.start(source.value(), &workspace)?;
    let paths = ShortestPaths::prepare(graph.graph(), direction, method, workspace.clone())?;
    let labels = paths.from(start)?;
    if matches!(outputs, TwoOutputRequest::Discarded) {
        return Ok(RootedValueSequence::empty());
    }
    let within = |node, distance: f64| node != start && distance.is_finite() && distance <= limit;
    let mut count = 0;
    for (node, &distance) in labels.distances.iter().enumerate() {
        workspace.check_at(node)?;
        count += usize::from(within(node, distance));
    }
    let mut nodes = workspace.vec(count)?;
    for (node, &distance) in labels.distances.iter().enumerate() {
        workspace.check_at(node)?;
        if within(node, distance) {
            workspace.push(&mut nodes, (node, distance))?;
        }
    }
    drop(labels);
    drop(paths);
    nodes.sort_unstable_by(|(a_node, a_dist), (b_node, b_dist)| {
        a_dist.total_cmp(b_dist).then_with(|| a_node.cmp(b_node))
    });
    output::project(
        runtime,
        &workspace,
        &graph,
        &nodes,
        named,
        matches!(outputs, TwoOutputRequest::Pair),
    )
}

fn nearest_options(
    graph: &Value,
    options: &crate::call::BuiltinArguments,
) -> BuiltinResult<(PathDirection, PathMethod)> {
    let mut direction = None;
    let mut method = None;
    if !options.len().is_multiple_of(2) {
        return Err(graph_error(
            "nearest",
            "nearest: expected complete name-value pairs",
        ));
    }
    for i in (0..options.len()).step_by(2) {
        let invalid = || graph_error(NAME, "nearest: options must be scalar text");
        let key = GraphName::scalar(&options[i], NAME)?.ok_or_else(invalid)?;
        let value = GraphName::scalar(&options[i + 1], NAME)?.ok_or_else(invalid)?;
        if key.matches("direction", false) {
            if direction.is_some() {
                return Err(graph_error("nearest", "nearest: specify Direction once"));
            }
            if !matches!(graph, Value::Object(object) if object.is_class(DIGRAPH_CLASS)) {
                return Err(graph_error(
                    "nearest",
                    "nearest: Direction requires a digraph",
                ));
            }
            direction = Some(if value.matches("outgoing", true) {
                PathDirection::Outgoing
            } else if value.matches("incoming", true) {
                PathDirection::Incoming
            } else {
                return Err(graph_error(
                    "nearest",
                    "nearest: Direction must be 'outgoing' or 'incoming'",
                ));
            });
        } else if key.matches("method", false) {
            if method.is_some() {
                return Err(graph_error("nearest", "nearest: specify Method once"));
            }
            method = Some(if value.matches("auto", true) {
                PathMethod::Auto
            } else if value.matches("unweighted", true) {
                PathMethod::Unweighted
            } else if value.matches("positive", true) {
                PathMethod::Positive
            } else if value.matches("mixed", true) {
                PathMethod::Mixed
            } else {
                return Err(graph_error(
                    "nearest",
                    "nearest: Method must be 'auto', 'unweighted', 'positive', or 'mixed'",
                ));
            });
        } else {
            return Err(graph_error("nearest", "nearest: unknown option"));
        }
    }
    Ok((
        direction.unwrap_or(PathDirection::Outgoing),
        method.unwrap_or(PathMethod::Auto),
    ))
}
