//! Graph edits preserve the node table when only the edge set changes.
//! Rebuild endpoint columns after sorting to keep multiedges stable.
use super::super::parsing::{
    is_numeric_weight_arg, parse_string_vector, positive_integer_scalar, weights_from_value,
};
use super::super::{gather_if_needed_async, ObjectInstance};
use super::{edge_lists, object, *};
use crate::builtins::table::{is_table_value, table_height, table_variable_names_from_object};
use crate::call::FunctionArgumentView;

fn tables<'a>(original: &'a Value, name: &'static str) -> BuiltinResult<(&'a Value, &'a Value)> {
    if let Value::Object(obj) = original {
        if let (Some(edges), Some(nodes)) = (obj.property("Edges"), obj.property("Nodes")) {
            return Ok((edges, nodes));
        }
    }
    Err(graph_error(
        name,
        "expected a graph with edge and node tables",
    ))
}

async fn append_rows(a: &Value, b: &Value) -> BuiltinResult<Value> {
    let context = crate::context::legacy::active();
    let pair = [a.clone(), b.clone()];
    crate::builtins::table::builtins::join_rows(
        context.as_ref(),
        FunctionArgumentView::from_slice(&pair),
    )
    .await
}

fn standard_columns(table: &Value, allowed: &[&str], name: &'static str) -> BuiltinResult<()> {
    let Value::Object(table) = table else {
        return Err(graph_error(name, "expected a table"));
    };
    if table_variable_names_from_object(table)?
        .iter()
        .any(|key| !allowed.contains(&key.as_str()))
    {
        return Err(graph_error(
            name,
            "supply a table with the same variables to retain graph attributes",
        ));
    }
    Ok(())
}

pub(in crate::builtins::graph::domain) async fn add_nodes(
    original: &Value,
    mut graph: GraphData,
    input: Value,
) -> BuiltinResult<Value> {
    const NAME: &str = "addnode";
    let (edges, nodes) = tables(original, NAME)?;
    let new_nodes = if is_table_value(&input) {
        if graph.node_count == 0 {
            input
        } else {
            append_rows(nodes, &input).await?
        }
    } else {
        standard_columns(nodes, &["Name", "Index"], NAME)?;
        let input = gather_if_needed_async(&input).await?;
        if is_numeric_weight_arg(&input) {
            let count = positive_integer_scalar(&input, NAME)?;
            graph.node_count = graph
                .node_count
                .checked_add(count)
                .ok_or_else(|| graph_error(NAME, "node count overflow"))?;
            if let Some(names) = &mut graph.node_names {
                names
                    .try_reserve(count)
                    .map_err(|_| graph_error(NAME, "node count too large"))?;
                for i in names.len()..graph.node_count {
                    names.push(format!("Node{}", i + 1));
                }
            }
        } else {
            let added = parse_string_vector(&input).map_err(|e| graph_error(NAME, e))?;
            let names = graph.node_names.get_or_insert_with(|| {
                (1..=graph.node_count).map(|i| format!("Node{i}")).collect()
            });
            names.extend(added);
            graph.node_count = names.len();
        }
        object::nodes_table(&graph)?
    };
    let Value::Object(node_table) = &new_nodes else {
        return Err(graph_error(NAME, "expected node table"));
    };
    let count = table_height(node_table)?;
    let result = object::graph_with_tables(graph.directed, count, edges.clone(), new_nodes)?;
    let checked = object::graph_data(&result, NAME)?;
    let rows = (0..checked.edges.len()).collect();
    object::project_graph(&result, checked, rows, None, NAME)
}

pub(in crate::builtins::graph::domain) async fn add_edges(
    original: &Value,
    mut graph: GraphData,
    source: Value,
    rest: FunctionArgumentView<'_>,
) -> BuiltinResult<Value> {
    const NAME: &str = "addedge";
    let (edges, nodes) = tables(original, NAME)?;
    if rest.is_empty() && is_table_value(&source) {
        let input = if graph.edges.is_empty() {
            source
        } else {
            append_rows(edges, &source).await?
        };
        let pair = [input, nodes.clone()];
        return object::graph_from_tables(
            NAME,
            graph.directed,
            FunctionArgumentView::from_slice(&pair),
        );
    }
    if !(1..=2).contains(&rest.len()) {
        return Err(graph_error(
            NAME,
            "expected source, target and optional weights",
        ));
    }
    standard_columns(edges, &["EndNodes", "Weight"], NAME)?;
    let mut sources = edge_lists::node_tokens(&gather_if_needed_async(&source).await?, NAME)?;
    let mut targets = edge_lists::node_tokens(&gather_if_needed_async(&rest[0]).await?, NAME)?;
    if sources.len() != targets.len() {
        if sources.len() == 1 {
            sources.resize(targets.len(), sources[0].clone());
        } else if targets.len() == 1 {
            targets.resize(sources.len(), targets[0].clone());
        } else {
            return Err(graph_error(NAME, "source and target lengths do not agree"));
        }
    }
    let weights = if let Some(w) = rest.get(1) {
        let value = gather_if_needed_async(w).await?;
        let len = super::super::parsing::numeric_f64_vector(&value, NAME)?.len();
        if len == 1 {
            vec![weights_from_value(&value, 1, NAME)?[0]; sources.len()]
        } else {
            weights_from_value(&value, sources.len(), NAME)?
        }
    } else {
        vec![1.; sources.len()]
    };
    let before = graph.node_count;
    let mut map = std::collections::HashMap::new();
    if let Some(names) = &graph.node_names {
        map.extend(names.iter().cloned().enumerate().map(|(i, s)| (s, i)));
    }
    for ((s, t), weight) in sources.into_iter().zip(targets).zip(weights) {
        let mut resolve = |token| {
            edge_lists::resolve_node_token(
                token,
                &mut graph.node_names,
                &mut map,
                &mut graph.node_count,
                NAME,
            )
        };
        let (source, target) =
            super::super::algorithms::edge_key(resolve(s)?, resolve(t)?, graph.directed);
        graph.edges.push(Edge {
            source,
            target,
            weight,
        });
    }
    if graph
        .node_names
        .as_ref()
        .is_some_and(|names| names.len() != graph.node_count || names.iter().any(String::is_empty))
    {
        return Err(graph_error(
            NAME,
            "expected consistent node names or numeric indices",
        ));
    }
    graph.edges.sort_by_key(|e| (e.source, e.target));
    let new_nodes = if before == graph.node_count {
        nodes.clone()
    } else {
        standard_columns(nodes, &["Name", "Index"], NAME)?;
        object::nodes_table(&graph)?
    };
    object::graph_with_tables(
        graph.directed,
        graph.node_count,
        object::edges_table(&graph)?,
        new_nodes,
    )
}
