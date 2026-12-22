use super::admission::{
    admit_distance_selectors, admit_scalar_selectors, constructor_arguments, count_as_double,
    graph_data_async, graph_edge_count, graph_node_count, resolve_distance_selectors,
    resolve_scalar_selectors,
};
use super::algorithms::{
    adjacency_lists, adjacency_matrix, degree_counts, edge_key, indegree_counts, neighbor_query,
    neighbors_for, node_list_value, node_metric_value, outdegree_counts, reconstruct_path,
    tensor_value, zeroed_f64, NeighborMode,
};
use super::construction::construct_graph;
use super::parsing::numeric_vector;
use super::paths::{PathDirection, PathMethod, ShortestPaths};
use super::tree_layout::tree_coordinates;
use super::*;

#[derive(Clone, Copy)]
pub(super) enum TwoOutputRequest {
    Discarded,
    Single,
    Pair,
    Default,
}

pub(super) fn checked_two_output_request(name: &'static str) -> BuiltinResult<TwoOutputRequest> {
    select_two_output_request(name, crate::output_count::current_output_count())
}

pub(super) fn select_two_output_request(
    name: &'static str,
    requested: Option<usize>,
) -> BuiltinResult<TwoOutputRequest> {
    match requested {
        Some(0) => Ok(TwoOutputRequest::Discarded),
        Some(1) => Ok(TwoOutputRequest::Single),
        Some(2) => Ok(TwoOutputRequest::Pair),
        None => Ok(TwoOutputRequest::Default),
        Some(_) => Err(graph_error(
            name,
            format!("{name}: too many output arguments; maximum is 2"),
        )),
    }
}

#[runtime_builtin(
    name = "graph",
    binding_variant = "default",
    builtin_path = "crate::builtins::graph",
    context = true
)]
pub(super) async fn graph_builtin_context(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    let args = constructor_arguments(args, runtime.as_ref(), false, GRAPH_NAME).await?;
    construct_graph(GRAPH_NAME, false, args.view())
}

#[runtime_builtin(
    name = "digraph",
    binding_variant = "default",
    builtin_path = "crate::builtins::graph",
    context = true
)]
pub(super) async fn digraph_builtin_context(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    let args = constructor_arguments(args, runtime.as_ref(), true, DIGRAPH_NAME).await?;
    construct_graph(DIGRAPH_NAME, true, args.view())
}

#[cfg(test)]
pub(super) async fn graph_builtin(args: crate::call::BuiltinArguments) -> BuiltinResult<Value> {
    graph_builtin_context(None, args).await
}

#[cfg(test)]
pub(super) async fn digraph_builtin(args: crate::call::BuiltinArguments) -> BuiltinResult<Value> {
    digraph_builtin_context(None, args).await
}

#[runtime_builtin(
    name = "numnodes",
    binding_variant = "default",
    builtin_path = "crate::builtins::graph"
)]
pub(super) async fn numnodes_builtin(graph: Value) -> BuiltinResult<Value> {
    Ok(Value::Num(count_as_double(
        graph_node_count(&graph, "numnodes").await?,
        "numnodes",
    )?))
}

#[runtime_builtin(
    name = "numedges",
    binding_variant = "default",
    builtin_path = "crate::builtins::graph"
)]
pub(super) async fn numedges_builtin(graph: Value) -> BuiltinResult<Value> {
    Ok(Value::Num(count_as_double(
        graph_edge_count(&graph, "numedges")?,
        "numedges",
    )?))
}

#[runtime_builtin(
    name = "adjacency",
    binding_variant = "default",
    builtin_path = "crate::builtins::graph"
)]
pub(super) async fn adjacency_builtin(
    graph: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    let mut graph = graph_data_async(&graph, "adjacency").await?;
    if rest.len() > 1 {
        return Err(graph_error(
            "adjacency",
            "expected at most one weight option",
        ));
    }
    if let Some(option) = rest.get(0) {
        if let Some(mode) =
            super::parsing::scalar_text(option).map_err(|cause| graph_error("adjacency", cause))?
        {
            if !mode.eq_ignore_ascii_case("weighted") {
                return Err(graph_error(
                    "adjacency",
                    "expected weighted or one weight per edge",
                ));
            }
        } else {
            let weights = gather_if_needed_async(option).await?;
            let weights = super::parsing::numeric_f64_vector(&weights, "adjacency")?;
            if weights.len() != graph.edges.len() {
                return Err(graph_error("adjacency", "expected one weight per edge"));
            }
            for (edge, weight) in graph.edges.iter_mut().zip(weights) {
                edge.weight = weight;
            }
        }
    }
    adjacency_matrix(&graph, !rest.is_empty())
}

#[runtime_builtin(
    name = "degree",
    binding_variant = "default",
    builtin_path = "crate::builtins::graph"
)]
pub(super) async fn degree_builtin(graph: Value) -> BuiltinResult<Value> {
    let graph = graph_data_async(&graph, "degree").await?;
    node_metric_value(degree_counts(&graph), "degree")
}

#[runtime_builtin(
    name = "indegree",
    binding_variant = "default",
    builtin_path = "crate::builtins::graph"
)]
pub(super) async fn indegree_builtin(graph: Value) -> BuiltinResult<Value> {
    let graph = graph_data_async(&graph, "indegree").await?;
    node_metric_value(indegree_counts(&graph), "indegree")
}

#[runtime_builtin(
    name = "outdegree",
    binding_variant = "default",
    builtin_path = "crate::builtins::graph"
)]
pub(super) async fn outdegree_builtin(graph: Value) -> BuiltinResult<Value> {
    let graph = graph_data_async(&graph, "outdegree").await?;
    node_metric_value(outdegree_counts(&graph), "outdegree")
}

#[runtime_builtin(
    name = "neighbors",
    binding_variant = "default",
    builtin_path = "crate::builtins::graph"
)]
pub(super) async fn neighbors_builtin(graph: Value, node: Value) -> BuiltinResult<Value> {
    neighbor_query(graph, node, NeighborMode::Undirected, "neighbors").await
}

#[runtime_builtin(
    name = "successors",
    binding_variant = "default",
    builtin_path = "crate::builtins::graph"
)]
pub(super) async fn successors_builtin(graph: Value, node: Value) -> BuiltinResult<Value> {
    neighbor_query(graph, node, NeighborMode::Successors, "successors").await
}

#[runtime_builtin(
    name = "predecessors",
    binding_variant = "default",
    builtin_path = "crate::builtins::graph"
)]
pub(super) async fn predecessors_builtin(graph: Value, node: Value) -> BuiltinResult<Value> {
    neighbor_query(graph, node, NeighborMode::Predecessors, "predecessors").await
}

#[runtime_builtin(
    name = "findedge",
    binding_variant = "default",
    builtin_path = "crate::builtins::graph"
)]
pub(super) async fn findedge_builtin(
    graph: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    use super::admission::nodes::{admit_selector, resolve_edge_indices, resolve_selector};
    const NAME: &str = "findedge";
    let outputs = checked_two_output_request(NAME)?;
    if rest.len() > 2 {
        return Err(graph_error(
            NAME,
            "expected a graph, optional edge indices or a pair of node lists",
        ));
    }
    let mut args = rest
        .iter()
        .map(|v| admit_selector(v.clone(), false, NAME))
        .collect::<BuiltinResult<Vec<_>>>()?;
    let graph = graph_data_async(&graph, NAME).await?;
    let mut first = Vec::new();
    let mut second = Vec::new();
    if args.len() == 2 {
        let target = args.pop().unwrap();
        let sources = resolve_selector(&graph, args.pop().unwrap(), false, NAME).await?;
        let targets = resolve_selector(&graph, target, false, NAME).await?;
        if sources.len() != targets.len() && sources.len() != 1 && targets.len() != 1 {
            return Err(graph_error(
                NAME,
                "node lists must have equal length or one scalar endpoint",
            ));
        }
        let mut indices: HashMap<_, Vec<usize>> = HashMap::new();
        for (i, e) in graph.edges.iter().enumerate() {
            indices
                .entry(edge_key(e.source, e.target, graph.directed))
                .or_default()
                .push(i + 1);
        }
        for (i, (&u, &v)) in sources
            .iter()
            .cycle()
            .zip(targets.iter().cycle())
            .take(sources.len().max(targets.len()))
            .enumerate()
        {
            let matches = indices
                .get(&edge_key(u, v, graph.directed))
                .map(Vec::as_slice)
                .unwrap_or(&[0]);
            for &index in matches {
                first.push(index as f64);
                second.push((i + 1) as f64);
            }
        }
    } else {
        let mut append = |e: &Edge| {
            first.push((e.source + 1) as f64);
            second.push((e.target + 1) as f64);
        };
        if let Some(selector) = args.pop() {
            for index in resolve_edge_indices(graph.edges.len(), selector, NAME).await? {
                append(&graph.edges[index]);
            }
        } else {
            graph.edges.iter().for_each(append);
        }
    }
    let col = |v: Vec<f64>| {
        let n = v.len();
        tensor_value(v, vec![n, 1], NAME)
    };
    match outputs {
        TwoOutputRequest::Discarded => Ok(Value::output_list(Vec::new())),
        TwoOutputRequest::Default => col(first),
        TwoOutputRequest::Single => Ok(Value::output_list(vec![col(first)?])),
        TwoOutputRequest::Pair => Ok(Value::output_list(vec![col(first)?, col(second)?])),
    }
}

#[runtime_builtin(
    name = "shortestpath",
    binding_variant = "default",
    builtin_path = "crate::builtins::graph"
)]
pub(super) async fn shortestpath_builtin(
    graph: Value,
    source: Value,
    target: Value,
) -> BuiltinResult<Value> {
    let output_count = checked_two_output_request("shortestpath")?;
    let by_name = matches!(
        &source,
        Value::CharArray(_) | Value::String(_) | Value::StringArray(_) | Value::Cell(_)
    );
    let selectors = admit_scalar_selectors(vec![source, target], "shortestpath")?;
    let graph = graph_data_async(&graph, "shortestpath").await?;
    let nodes = resolve_scalar_selectors(&graph, selectors, "shortestpath").await?;
    let source = nodes[0];
    let target = nodes[1];
    let paths = ShortestPaths::new(
        &graph,
        PathDirection::Outgoing,
        PathMethod::Auto,
        "shortestpath",
    )?;
    let labels = paths.from(source)?;
    let path = reconstruct_path(source, target, &labels.previous);
    let path_value = if let Some(names) = graph.node_names.as_ref().filter(|_| by_name) {
        Value::StringArray(
            StringArray::new(
                path.iter().map(|&i| names[i].clone()).collect(),
                vec![1, path.len()],
            )
            .map_err(|e| internal_error("shortestpath", e))?,
        )
    } else {
        tensor_value(
            path.iter().map(|i| (i + 1) as f64).collect(),
            vec![1, path.len()],
            "shortestpath",
        )?
    };
    let distance = labels.distances[target];
    match output_count {
        TwoOutputRequest::Discarded => Ok(Value::output_list(Vec::new())),
        TwoOutputRequest::Single => Ok(Value::output_list(vec![path_value])),
        TwoOutputRequest::Pair => Ok(Value::output_list(vec![path_value, Value::Num(distance)])),
        TwoOutputRequest::Default => Ok(path_value),
    }
}

#[runtime_builtin(
    name = "distances",
    binding_variant = "default",
    builtin_path = "crate::builtins::graph"
)]
pub(super) async fn distances_builtin(
    graph: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    let selectors = admit_distance_selectors(rest)?;
    let graph = graph_data_async(&graph, "distances").await?;
    let (sources, targets) = resolve_distance_selectors(&graph, selectors).await?;
    let cells = sources
        .len()
        .checked_mul(targets.len())
        .ok_or_else(|| graph_error("distances", "distances: result dimensions overflow"))?;
    let mut data = zeroed_f64(cells, "distances")?;
    let paths = ShortestPaths::new(
        &graph,
        PathDirection::Outgoing,
        PathMethod::Auto,
        "distances",
    )?;
    for (source_row, source) in sources.iter().copied().enumerate() {
        let labels = paths.from(source)?;
        for (target_col, target) in targets.iter().copied().enumerate() {
            data[source_row + target_col * sources.len()] = labels.distances[target];
        }
    }
    tensor_value(data, vec![sources.len(), targets.len()], "distances")
}

#[runtime_builtin(
    name = "conncomp",
    binding_variant = "default",
    builtin_path = "crate::builtins::graph"
)]
pub(super) async fn conncomp_builtin(graph: Value) -> BuiltinResult<Value> {
    let graph = graph_data_async(&graph, "conncomp").await?;
    let mut bins = vec![0.0; graph.node_count];
    let mut component = 0usize;
    for start in 0..graph.node_count {
        if bins[start] != 0.0 {
            continue;
        }
        component += 1;
        let mut queue = VecDeque::from([start]);
        bins[start] = component as f64;
        while let Some(node) = queue.pop_front() {
            for next in neighbors_for(&graph, node, NeighborMode::Undirected) {
                if bins[next] == 0.0 {
                    bins[next] = component as f64;
                    queue.push_back(next);
                }
            }
        }
    }
    tensor_value(bins, vec![1, graph.node_count], "conncomp")
}

#[runtime_builtin(
    name = "toposort",
    binding_variant = "default",
    builtin_path = "crate::builtins::graph"
)]
pub(super) async fn toposort_builtin(graph: Value) -> BuiltinResult<Value> {
    let graph = graph_data_async(&graph, "toposort").await?;
    if !graph.directed {
        return Err(graph_error(
            "toposort",
            "toposort: expected a digraph input",
        ));
    }
    let order = topological_order(&graph)
        .ok_or_else(|| graph_error("toposort", "toposort: graph contains a cycle"))?;
    node_list_value(&graph, &order, "toposort")
}

fn topological_order(graph: &GraphData) -> Option<Vec<usize>> {
    let mut indegree = vec![0usize; graph.node_count];
    let mut adj = vec![Vec::new(); graph.node_count];
    for edge in &graph.edges {
        indegree[edge.target] += 1;
        adj[edge.source].push(edge.target);
    }
    let mut queue = VecDeque::new();
    for (idx, degree) in indegree.iter().copied().enumerate() {
        if degree == 0 {
            queue.push_back(idx);
        }
    }
    let mut order = Vec::with_capacity(graph.node_count);
    while let Some(node) = queue.pop_front() {
        order.push(node);
        for &next in &adj[node] {
            indegree[next] -= 1;
            if indegree[next] == 0 {
                queue.push_back(next);
            }
        }
    }
    (order.len() == graph.node_count).then_some(order)
}

#[runtime_builtin(
    name = "bfsearch",
    binding_variant = "default",
    builtin_path = "crate::builtins::graph"
)]
pub(super) async fn bfsearch_builtin(graph: Value, start: Value) -> BuiltinResult<Value> {
    let selectors = admit_scalar_selectors(vec![start], "bfsearch")?;
    let graph = graph_data_async(&graph, "bfsearch").await?;
    let start = resolve_scalar_selectors(&graph, selectors, "bfsearch").await?[0];
    let mut visited = vec![false; graph.node_count];
    let mut queue = VecDeque::from([start]);
    let mut order = Vec::new();
    visited[start] = true;
    while let Some(node) = queue.pop_front() {
        order.push(node);
        for next in neighbors_for(&graph, node, NeighborMode::Successors) {
            if !visited[next] {
                visited[next] = true;
                queue.push_back(next);
            }
        }
    }
    node_list_value(&graph, &order, "bfsearch")
}

#[runtime_builtin(
    name = "dfsearch",
    binding_variant = "default",
    builtin_path = "crate::builtins::graph"
)]
pub(super) async fn dfsearch_builtin(graph: Value, start: Value) -> BuiltinResult<Value> {
    let selectors = admit_scalar_selectors(vec![start], "dfsearch")?;
    let graph = graph_data_async(&graph, "dfsearch").await?;
    let start = resolve_scalar_selectors(&graph, selectors, "dfsearch").await?[0];
    let adj = adjacency_lists(&graph, NeighborMode::Successors);
    let mut visited = vec![false; graph.node_count];
    let mut stack = vec![start];
    let mut order = Vec::new();
    while let Some(node) = stack.pop() {
        if visited[node] {
            continue;
        }
        visited[node] = true;
        order.push(node);
        for &next in adj[node].iter().rev() {
            if !visited[next] {
                stack.push(next);
            }
        }
    }
    node_list_value(&graph, &order, "dfsearch")
}

#[runtime_builtin(
    name = "treelayout",
    binding_variant = "default",
    builtin_path = "crate::builtins::graph"
)]
pub(super) async fn treelayout_builtin(parents: Value) -> BuiltinResult<Value> {
    let output_count = checked_two_output_request("treelayout")?;
    let parents = gather_if_needed_async(&parents).await?;
    let parents = numeric_vector(&parents, "treelayout")?;
    let n = parents.len();
    let (x, y) = tree_coordinates(&parents)?;
    let x_value = tensor_value(x, vec![1, n], "treelayout")?;
    let y_value = tensor_value(y, vec![1, n], "treelayout")?;
    match output_count {
        TwoOutputRequest::Discarded => Ok(Value::output_list(Vec::new())),
        TwoOutputRequest::Single => Ok(Value::output_list(vec![x_value])),
        TwoOutputRequest::Pair => Ok(Value::output_list(vec![x_value, y_value])),
        TwoOutputRequest::Default => Ok(x_value),
    }
}

#[runtime_builtin(
    name = "isdag",
    binding_variant = "default",
    builtin_path = "crate::builtins::graph"
)]
pub(super) async fn isdag_builtin(graph: Value) -> BuiltinResult<Value> {
    let graph = graph_data_async(&graph, "isdag").await?;
    if !graph.directed {
        return Err(graph_error("isdag", "expected a directed graph"));
    }
    Ok(Value::Bool(topological_order(&graph).is_some()))
}

#[runtime_builtin(
    name = "incidence",
    binding_variant = "default",
    builtin_path = "crate::builtins::graph"
)]
pub(super) async fn incidence_builtin(graph: Value) -> BuiltinResult<Value> {
    let graph = graph_data_async(&graph, "incidence").await?;
    let mut offsets = vec![0];
    let mut indices = Vec::new();
    let mut values = Vec::new();
    for edge in &graph.edges {
        if edge.source == edge.target {
            return Err(graph_error(
                "incidence",
                "self-loops have no signed incidence column",
            ));
        }
        if edge.source < edge.target {
            indices.extend([edge.source, edge.target]);
            values.extend([-1., 1.]);
        } else {
            indices.extend([edge.target, edge.source]);
            values.extend([1., -1.]);
        }
        offsets.push(indices.len());
    }
    runmat_value::SparseTensor::new(
        graph.node_count,
        graph.edges.len(),
        offsets,
        indices,
        values,
    )
    .map(Value::SparseTensor)
    .map_err(|err| internal_error("incidence", err))
}

#[runtime_builtin(
    name = "addnode",
    binding_variant = "default",
    builtin_path = "crate::builtins::graph"
)]
pub(super) async fn addnode_builtin(original: Value, nodes: Value) -> BuiltinResult<Value> {
    let graph = graph_data_async(&original, "addnode").await?;
    super::construction::edits::add_nodes(&original, graph, nodes).await
}

#[runtime_builtin(
    name = "addedge",
    binding_variant = "default",
    builtin_path = "crate::builtins::graph"
)]
pub(super) async fn addedge_builtin(
    original: Value,
    source: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    let graph = graph_data_async(&original, "addedge").await?;
    super::construction::edits::add_edges(&original, graph, source, rest.view()).await
}

#[runtime_builtin(
    name = "rmnode",
    binding_variant = "default",
    builtin_path = "crate::builtins::graph"
)]
pub(super) async fn rmnode_builtin(graph: Value, nodes: Value) -> BuiltinResult<Value> {
    project_nodes(graph, nodes, "rmnode", NodeSelection::Remove)
        .await
        .map(|(value, _)| value)
}

#[runtime_builtin(
    name = "subgraph",
    binding_variant = "default",
    builtin_path = "crate::builtins::graph"
)]
pub(super) async fn subgraph_builtin(graph: Value, nodes: Value) -> BuiltinResult<Value> {
    project_nodes(graph, nodes, "subgraph", NodeSelection::Keep)
        .await
        .map(|(value, _)| value)
}

#[runtime_builtin(
    name = "reordernodes",
    binding_variant = "default",
    builtin_path = "crate::builtins::graph"
)]
pub(super) async fn reordernodes_builtin(graph: Value, order: Value) -> BuiltinResult<Value> {
    const NAME: &str = "reordernodes";
    let outputs = checked_two_output_request(NAME)?;
    let (value, rows) = project_nodes(graph, order, NAME, NodeSelection::Permute).await?;
    match outputs {
        TwoOutputRequest::Discarded => Ok(Value::output_list(Vec::new())),
        TwoOutputRequest::Default => Ok(value),
        TwoOutputRequest::Single => Ok(Value::output_list(vec![value])),
        TwoOutputRequest::Pair => {
            let indices = tensor_value(
                rows.iter().map(|i| (i + 1) as f64).collect(),
                vec![rows.len(), 1],
                NAME,
            )?;
            Ok(Value::output_list(vec![value, indices]))
        }
    }
}

enum NodeSelection {
    Remove,
    Keep,
    Permute,
}

async fn project_nodes(
    original: Value,
    nodes: Value,
    caller: &'static str,
    selection: NodeSelection,
) -> BuiltinResult<(Value, Vec<usize>)> {
    let selected = super::admission::nodes::admit_selector(nodes, false, caller)?;
    let mut graph = graph_data_async(&original, caller).await?;
    let mut keep =
        super::admission::nodes::resolve_selector(&graph, selected, false, caller).await?;
    let mut map = vec![None; graph.node_count];
    if matches!(selection, NodeSelection::Permute) && keep.len() != graph.node_count {
        return Err(graph_error(
            caller,
            "order must contain every node exactly once",
        ));
    }
    if matches!(selection, NodeSelection::Remove) {
        let mut removed = vec![false; graph.node_count];
        for node in keep {
            removed[node] = true;
        }
        keep = (0..graph.node_count).filter(|&i| !removed[i]).collect();
    }
    for (next, &old) in keep.iter().enumerate() {
        if map[old].replace(next).is_some() {
            return Err(graph_error(caller, "node selection contains duplicates"));
        }
    }
    graph.node_names = graph
        .node_names
        .map(|names| keep.iter().map(|&i| names[i].clone()).collect());
    graph.node_count = keep.len();
    let rows = graph
        .edges
        .iter_mut()
        .enumerate()
        .filter_map(|(i, edge)| {
            let (Some(source), Some(target)) = (map[edge.source], map[edge.target]) else {
                return None;
            };
            edge.source = source;
            edge.target = target;
            Some(i)
        })
        .collect();
    super::construction::project_graph_with_order(&original, graph, rows, Some(&keep), caller)
}

#[runtime_builtin(
    name = "rmedge",
    binding_variant = "default",
    builtin_path = "crate::builtins::graph"
)]
pub(super) async fn rmedge_builtin(
    original: Value,
    source: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    use super::admission::nodes::{admit_selector, resolve_selector};
    const NAME: &str = "rmedge";
    if rest.len() > 1 {
        return Err(graph_error(
            NAME,
            "expected edge indices or a pair of node lists",
        ));
    }
    let first = admit_selector(source, false, NAME)?;
    let graph = graph_data_async(&original, NAME).await?;
    let mut rows: Vec<_> = (0..graph.edges.len()).collect();
    if let Some(target) = rest.get(0) {
        let second = admit_selector(target.clone(), false, NAME)?;
        let s = resolve_selector(&graph, first, false, NAME).await?;
        let t = resolve_selector(&graph, second, false, NAME).await?;
        if s.len() != t.len() && s.len() != 1 && t.len() != 1 {
            return Err(graph_error(
                NAME,
                "node lists must have equal length or one scalar endpoint",
            ));
        }
        let directed = graph.directed;
        let key = |u, v| edge_key(u, v, directed);
        let pairs: std::collections::HashSet<_> = s
            .iter()
            .cycle()
            .zip(t.iter().cycle())
            .take(s.len().max(t.len()))
            .map(|(&u, &v)| key(u, v))
            .collect();
        rows.retain(|&i| {
            let e = &graph.edges[i];
            !pairs.contains(&key(e.source, e.target))
        });
    } else {
        let indices =
            super::admission::nodes::resolve_edge_indices(graph.edges.len(), first, NAME).await?;
        let mut remove = vec![false; graph.edges.len()];
        for i in indices {
            remove[i] = true;
        }
        rows.retain(|&i| !remove[i]);
    }
    super::construction::project_graph(&original, graph, rows, None, NAME)
}

fn node_column(indices: impl Iterator<Item = usize>, name: &'static str) -> BuiltinResult<Value> {
    let data: Vec<_> = indices.map(|i| i as f64).collect();
    let n = data.len();
    tensor_value(data, vec![n, 1], name)
}

#[runtime_builtin(
    name = "findnode",
    binding_variant = "default",
    builtin_path = "crate::builtins::graph"
)]
pub(super) async fn findnode_builtin(graph: Value, nodes: Value) -> BuiltinResult<Value> {
    const NAME: &str = "findnode";
    let nodes = gather_if_needed_async(&nodes).await?;
    let graph = graph_data_async(&graph, NAME).await?;
    if matches!(
        &nodes,
        Value::CharArray(_) | Value::String(_) | Value::StringArray(_) | Value::Cell(_)
    ) {
        let keys = parsing::parse_string_vector(&nodes).map_err(|e| graph_error(NAME, e))?;
        let names: HashMap<_, _> = graph
            .node_names
            .iter()
            .flatten()
            .enumerate()
            .map(|(i, label)| (label.as_str(), i + 1))
            .collect();
        node_column(
            keys.iter()
                .map(|key| names.get(key.as_str()).copied().unwrap_or(0)),
            NAME,
        )
    } else {
        node_column(
            numeric_vector(&nodes, NAME)?.into_iter().map(|i| {
                if i <= graph.node_count {
                    i
                } else {
                    0
                }
            }),
            NAME,
        )
    }
}

#[runtime_builtin(
    name = "inedges",
    binding_variant = "default",
    builtin_path = "crate::builtins::graph"
)]
pub(super) async fn inedges_builtin(graph: Value, node: Value) -> BuiltinResult<Value> {
    incident(graph, node, true, "inedges").await
}

#[runtime_builtin(
    name = "outedges",
    binding_variant = "default",
    builtin_path = "crate::builtins::graph"
)]
pub(super) async fn outedges_builtin(graph: Value, node: Value) -> BuiltinResult<Value> {
    incident(graph, node, false, "outedges").await
}

async fn incident(
    value: Value,
    node: Value,
    incoming: bool,
    name: &'static str,
) -> BuiltinResult<Value> {
    let outputs = checked_two_output_request(name)?;
    let by_name = matches!(
        &node,
        Value::String(_) | Value::StringArray(_) | Value::Cell(_) | Value::CharArray(_)
    );
    let args = admit_scalar_selectors([node], name)?;
    let graph = graph_data_async(&value, name).await?;
    if !graph.directed {
        return Err(graph_error(name, "expected a directed graph"));
    }
    let id = resolve_scalar_selectors(&graph, args, name).await?[0];
    let mut edges = Vec::new();
    let mut neighbors = Vec::new();
    for (index, e) in graph.edges.iter().enumerate() {
        let (at, other) = if incoming {
            (e.target, e.source)
        } else {
            (e.source, e.target)
        };
        if at == id {
            edges.push(index + 1);
            neighbors.push(other);
        }
    }
    let ids = node_column(edges.into_iter(), name)?;
    Ok(match outputs {
        TwoOutputRequest::Discarded => Value::output_list(vec![]),
        TwoOutputRequest::Default => ids,
        TwoOutputRequest::Single => Value::output_list(vec![ids]),
        TwoOutputRequest::Pair => {
            let second = if by_name {
                let names = graph
                    .node_names
                    .as_ref()
                    .ok_or_else(|| graph_error(name, "expected named nodes"))?;
                Value::Cell(
                    runmat_value::CellArray::new(
                        neighbors
                            .iter()
                            .map(|&i| Value::CharArray(runmat_value::CharArray::new_row(&names[i])))
                            .collect(),
                        neighbors.len(),
                        1,
                    )
                    .map_err(|e| internal_error(name, e))?,
                )
            } else {
                node_column(neighbors.iter().map(|i| i + 1), name)?
            };
            Value::output_list(vec![ids, second])
        }
    })
}

#[runtime_builtin(
    name = "laplacian",
    binding_variant = "default",
    builtin_path = "crate::builtins::graph"
)]
pub(super) async fn laplacian_builtin(value: Value) -> BuiltinResult<Value> {
    const NAME: &str = "laplacian";
    let graph = graph_data_async(&value, NAME).await?;
    if graph.directed {
        return Err(graph_error(NAME, "expected an undirected graph"));
    }
    // Count parallel edges separately. Graph weights do not enter the combinatorial Laplacian.
    let mut columns = vec![std::collections::BTreeMap::<usize, f64>::new(); graph.node_count];
    for e in &graph.edges {
        if e.source == e.target {
            return Err(graph_error(
                NAME,
                "the graph Laplacian is undefined for self-loops",
            ));
        }
        for (i, j) in [(e.source, e.target), (e.target, e.source)] {
            *columns[i].entry(i).or_default() += 1.;
            *columns[i].entry(j).or_default() -= 1.;
        }
    }
    let mut ptr = vec![0];
    let mut rows = vec![];
    let mut values = vec![];
    for column in columns {
        for (row, v) in column {
            rows.push(row);
            values.push(v);
        }
        ptr.push(rows.len());
    }
    runmat_value::SparseTensor::new(graph.node_count, graph.node_count, ptr, rows, values)
        .map(Value::SparseTensor)
        .map_err(|e| internal_error(NAME, e))
}
