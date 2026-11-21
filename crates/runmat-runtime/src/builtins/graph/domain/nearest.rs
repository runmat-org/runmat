//! Radius queries over the shared graph path engine.

use super::admission::{admit_scalar_selectors, graph_data_async, resolve_scalar_selectors};
use super::algorithms::node_metric_value;
use super::entrypoints::{checked_two_output_request, TwoOutputRequest};
use super::parsing::{numeric_f64_vector, scalar_text};
use super::paths::{PathDirection, PathMethod, PathWorkspace, ShortestPaths};
use super::*;

#[runtime_builtin(
    name = "nearest",
    binding_variant = "default",
    builtin_path = "crate::builtins::graph",
    context = true
)]
pub(super) async fn nearest_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    graph: Value,
    source: Value,
    radius: Value,
    options: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    const NAME: &str = "nearest";
    let outputs = checked_two_output_request(NAME)?;
    let (direction, method) = nearest_options(&graph, &options)?;
    let named = matches!(
        source,
        Value::String(_) | Value::StringArray(_) | Value::CharArray(_)
    );
    if matches!(source, Value::Cell(_)) {
        return Err(graph_error(
            NAME,
            "nearest: source must be a node index or scalar name",
        ));
    }
    crate::context::host_allocation::require_unbounded_workspace(
        runtime.as_ref(),
        NAME,
        "graph path workspace needs unbounded host allocation",
    )?;
    let selectors = admit_scalar_selectors([source], NAME)?;
    let radius = if matches!(radius, Value::GpuTensor(_)) {
        gather_if_needed_async(&radius).await?
    } else {
        radius
    };
    let radii = numeric_f64_vector(&radius, NAME)?;
    let &[limit] = radii.as_slice() else {
        return Err(graph_error(
            NAME,
            "nearest: radius must be a real numeric scalar",
        ));
    };
    if limit.is_nan() {
        return Err(graph_error(NAME, "nearest: radius must not be NaN"));
    }
    let graph = graph_data_async(&graph, NAME).await?;
    let start = resolve_scalar_selectors(&graph, selectors, NAME).await?[0];
    let workspace = PathWorkspace::capture(runtime.as_ref(), NAME)?;
    let paths = ShortestPaths::prepare((&graph).into(), direction, method, workspace)?;
    let labels = paths.from(start)?;
    if matches!(outputs, TwoOutputRequest::Discarded) {
        return Ok(Value::output_list(Vec::new()));
    }
    let mut nodes: Vec<_> = labels
        .distances
        .iter()
        .copied()
        .enumerate()
        .filter(|&(node, distance)| node != start && distance.is_finite() && distance <= limit)
        .collect();
    nodes.sort_unstable_by(|(a_node, a_dist), (b_node, b_dist)| {
        a_dist.total_cmp(b_dist).then_with(|| a_node.cmp(b_node))
    });
    let count = nodes.len();
    let neighbors = if named {
        let names = graph
            .node_names
            .as_ref()
            .ok_or_else(|| graph_error(NAME, "nearest: graph has no named nodes"))?;
        let names = nodes
            .iter()
            .map(|(node, _)| Value::CharArray(runmat_value::CharArray::new_row(&names[*node])))
            .collect();
        Value::Cell(
            runmat_value::CellArray::new(names, count, 1)
                .map_err(|err| internal_error(NAME, err))?,
        )
    } else {
        node_metric_value(
            nodes.iter().map(|(node, _)| (*node + 1) as f64).collect(),
            NAME,
        )?
    };
    match outputs {
        TwoOutputRequest::Single => Ok(Value::output_list(vec![neighbors])),
        TwoOutputRequest::Pair => Ok(Value::output_list(vec![
            neighbors,
            node_metric_value(
                nodes.into_iter().map(|(_, distance)| distance).collect(),
                NAME,
            )?,
        ])),
        TwoOutputRequest::Default => Ok(neighbors),
        TwoOutputRequest::Discarded => unreachable!("discarded output was handled"),
    }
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
    let text = |value: &Value| {
        scalar_text(value)
            .map_err(|err| graph_error("nearest", err))?
            .ok_or_else(|| graph_error("nearest", "nearest: options must be scalar text"))
    };
    for i in (0..options.len()).step_by(2) {
        let key = text(&options[i])?;
        let value = text(&options[i + 1])?;
        if key.eq_ignore_ascii_case("Direction") {
            if direction.is_some() {
                return Err(graph_error("nearest", "nearest: specify Direction once"));
            }
            if !matches!(graph, Value::Object(object) if object.is_class(DIGRAPH_CLASS)) {
                return Err(graph_error(
                    "nearest",
                    "nearest: Direction requires a digraph",
                ));
            }
            direction = Some(match super::parsing::canonical(&value).as_str() {
                "outgoing" => PathDirection::Outgoing,
                "incoming" => PathDirection::Incoming,
                _ => {
                    return Err(graph_error(
                        "nearest",
                        "nearest: Direction must be 'outgoing' or 'incoming'",
                    ))
                }
            });
        } else if key.eq_ignore_ascii_case("Method") {
            if method.is_some() {
                return Err(graph_error("nearest", "nearest: specify Method once"));
            }
            method = Some(match super::parsing::canonical(&value).as_str() {
                "auto" => PathMethod::Auto,
                "unweighted" => PathMethod::Unweighted,
                "positive" => PathMethod::Positive,
                "mixed" => PathMethod::Mixed,
                _ => {
                    return Err(graph_error(
                        "nearest",
                        "nearest: Method must be 'auto', 'unweighted', 'positive', or 'mixed'",
                    ))
                }
            });
        } else {
            return Err(graph_error(
                "nearest",
                format!("nearest: unknown option '{key}'"),
            ));
        }
    }
    Ok((
        direction.unwrap_or(PathDirection::Outgoing),
        method.unwrap_or(PathMethod::Auto),
    ))
}
