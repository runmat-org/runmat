use super::entrypoints::TwoOutputRequest;
use super::*;
use crate::execution::CpuCooperationBudget;
use runmat_value::CellArray;
use std::collections::BTreeMap;

const NAME: &str = "allcycles";

struct Limits {
    min: usize,
    max: usize,
    count: usize,
}

impl Limits {
    fn parse(args: crate::call::BuiltinArguments) -> BuiltinResult<Self> {
        let mut limits = Self {
            min: 1,
            max: usize::MAX,
            count: usize::MAX,
        };
        let mut args = args.into_iter();
        while let Some(key) = args.next() {
            let key = parsing::scalar_text(&key)
                .map_err(|err| graph_error(NAME, err))?
                .ok_or_else(|| graph_error(NAME, "expected a cycle option name"))?;
            let value = args
                .next()
                .ok_or_else(|| graph_error(NAME, "missing cycle limit"))?;
            let limit = parsing::positive_integer_scalar(&value, NAME)?;
            if limit == 0 {
                return Err(graph_error(NAME, "cycle limits must be positive"));
            }
            match key.to_ascii_lowercase().as_str() {
                "mincyclelength" => limits.min = limit,
                "maxcyclelength" => limits.max = limit,
                "maxnumcycles" => limits.count = limit,
                _ => return Err(graph_error(NAME, format!("unknown cycle option {key}"))),
            }
        }
        Ok(limits)
    }
}

fn cells(values: Vec<Value>, rows: usize, cols: usize) -> BuiltinResult<Value> {
    CellArray::new(values, rows, cols)
        .map(Value::Cell)
        .map_err(|e| internal_error(NAME, e))
}

fn indices(path: &[usize]) -> BuiltinResult<Value> {
    algorithms::tensor_value(
        path.iter().map(|&v| (v + 1) as f64).collect(),
        vec![1, path.len()],
        NAME,
    )
}

#[derive(Clone, Copy)]
enum NodeFormat {
    Indices,
    Characters,
    Strings,
}

struct Results {
    format: NodeFormat,
    nodes: Vec<Value>,
    edges: Option<Vec<Value>>,
}

impl Results {
    fn append(&mut self, graph: &GraphData, path: &[usize], edges: &[usize]) -> BuiltinResult<()> {
        let row = if let Some(names) = graph
            .node_names
            .as_ref()
            .filter(|_| !matches!(self.format, NodeFormat::Indices))
        {
            if matches!(self.format, NodeFormat::Strings) {
                Value::StringArray(
                    StringArray::new(
                        path.iter().map(|&n| names[n].clone()).collect(),
                        vec![1, path.len()],
                    )
                    .map_err(|e| internal_error(NAME, e))?,
                )
            } else {
                cells(
                    path.iter()
                        .map(|&n| Value::CharArray(runmat_value::CharArray::new_row(&names[n])))
                        .collect(),
                    1,
                    path.len(),
                )?
            }
        } else {
            indices(path)?
        };
        self.nodes.push(row);
        if let Some(rows) = self.edges.as_mut() {
            rows.push(indices(edges)?);
        }
        Ok(())
    }
}

#[runtime_builtin(
    name = "allcycles",
    binding_variant = "default",
    builtin_path = "crate::builtins::graph",
    context = true
)]
pub(super) async fn allcycles_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    graph: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    let outputs = entrypoints::checked_two_output_request(NAME)?;
    let limits = Limits::parse(rest)?;
    let graph = admission::graph_data_async(&graph, NAME).await?;
    enumerate(
        runtime,
        graph,
        limits,
        outputs,
        None,
        NodeFormat::Characters,
    )
    .await
}

#[runtime_builtin(
    name = "allpaths",
    binding_variant = "default",
    builtin_path = "crate::builtins::graph",
    context = true
)]
pub(super) async fn allpaths_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    graph: Value,
    source: Value,
    target: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    const NAME: &str = "allpaths";
    let outputs = entrypoints::checked_two_output_request(NAME)?;
    let mut limits = Limits {
        min: 0,
        max: usize::MAX,
        count: usize::MAX,
    };
    let mut args = rest.into_iter();
    while let Some(key) = args.next() {
        let key = parsing::scalar_text(&key)
            .map_err(|e| graph_error(NAME, e))?
            .ok_or_else(|| graph_error(NAME, "expected a path option name"))?;
        let value = args
            .next()
            .ok_or_else(|| graph_error(NAME, "missing path limit"))?;
        let n = parsing::positive_integer_scalar(&value, NAME)?;
        match key.to_ascii_lowercase().as_str() {
            "minpathlength" => limits.min = n,
            "maxpathlength" => limits.max = n,
            "maxnumpaths" => limits.count = n,
            _ => return Err(graph_error(NAME, format!("unknown path option {key}"))),
        }
    }
    let format = match source {
        Value::String(_) | Value::StringArray(_) => NodeFormat::Strings,
        Value::CharArray(_) | Value::Cell(_) => NodeFormat::Characters,
        _ => NodeFormat::Indices,
    };
    let selectors = admission::admit_scalar_selectors([source, target], NAME)?;
    let graph = admission::graph_data_async(&graph, NAME).await?;
    let ids = admission::resolve_scalar_selectors(&graph, selectors, NAME).await?;
    enumerate(
        runtime,
        graph,
        limits,
        outputs,
        Some((ids[0], ids[1])),
        format,
    )
    .await
}

async fn enumerate(
    runtime: Option<crate::context::RuntimeContext>,
    graph: GraphData,
    limits: Limits,
    outputs: TwoOutputRequest,
    endpoints: Option<(usize, usize)>,
    format: NodeFormat,
) -> BuiltinResult<Value> {
    let mut budget = runtime
        .as_ref()
        .map(|r| CpuCooperationBudget::new(r.execution().clone(), r.cancellation()));
    let mut result = Results {
        format,
        nodes: vec![],
        edges: matches!(outputs, TwoOutputRequest::Pair).then(Vec::new),
    };
    // Group parallel edges so node paths, even those with multiple edge choices,
    // remain in lexicographic order before applying the result limit.
    let mut links = vec![BTreeMap::<usize, Vec<usize>>::new(); graph.node_count];
    for (i, e) in graph.edges.iter().enumerate() {
        links[e.source].entry(e.target).or_default().push(i);
        if !graph.directed && e.source != e.target {
            links[e.target].entry(e.source).or_default().push(i);
        }
    }
    let mut reverse = vec![Vec::new(); graph.node_count];
    for (i, group) in links.iter().enumerate() {
        for &target in group.keys() {
            reverse[target].push(i);
        }
    }
    let mut can_close = vec![usize::MAX; graph.node_count];
    let mut visited = vec![false; graph.node_count];
    let roots = endpoints.map_or(0..graph.node_count, |(start, _)| start..start + 1);
    'roots: for start in roots {
        if limits.count == 0 || limits.min > limits.max {
            break;
        }
        let (floor, goal) = if let Some((_, target)) = endpoints {
            if start == target {
                if limits.min == 0 {
                    result.append(&graph, &[start], &[])?;
                }
                break;
            }
            (0, target)
        } else {
            (start, start)
        };
        // Avoid walking every path in acyclic regions. Restrict the reverse search
        // to nodes at or above the canonical start, just like the forward walk.
        if links[start].range(floor..).next().is_none() {
            continue;
        }
        let mut pending = vec![goal];
        can_close[goal] = start;
        while let Some(v) = pending.pop() {
            if let Some(b) = budget.as_mut() {
                b.checkpoint(1)
                    .await
                    .map_err(|e| e.into_runtime_error_in_context(runtime.as_ref()))?;
            }
            for &u in &reverse[v] {
                if u >= floor && can_close[u] != start {
                    can_close[u] = start;
                    pending.push(u);
                }
            }
        }
        let mut stack = vec![links[start].range(floor..)];
        let mut path = vec![start];
        let mut choices: Vec<&[usize]> = Vec::new();
        visited[start] = true;
        while let Some(next) = stack.last_mut() {
            if let Some(b) = budget.as_mut() {
                b.checkpoint(1)
                    .await
                    .map_err(|e| e.into_runtime_error_in_context(runtime.as_ref()))?;
            }
            let Some((&node, edges)) = next.next() else {
                stack.pop();
                visited[path.pop().unwrap()] = false;
                choices.pop();
                continue;
            };
            if node != goal {
                if can_close[node] == start && !visited[node] && path.len() < limits.max {
                    stack.push(links[node].range(floor..));
                    visited[node] = true;
                    path.push(node);
                    choices.push(edges);
                }
                continue;
            }
            let n = path.len();
            if n < limits.min
                || n > limits.max
                || (endpoints.is_none() && !graph.directed && n > 2 && path[1] > path[n - 1])
            {
                continue;
            }
            choices.push(edges);
            // Mixed-radix counter over distinct physical edges for this node cycle.
            let mut positions = vec![0; n];
            let mut selected = vec![0; n];
            loop {
                if let Some(b) = budget.as_mut() {
                    b.checkpoint(n as u64)
                        .await
                        .map_err(|e| e.into_runtime_error_in_context(runtime.as_ref()))?;
                }
                for i in 0..n {
                    selected[i] = choices[i][positions[i]];
                }
                // Traversing an undirected pair twice needs two different edges.
                if endpoints.is_some() || graph.directed || n != 2 || selected[0] < selected[1] {
                    if endpoints.is_some() {
                        path.push(goal);
                    }
                    result.append(&graph, &path, &selected)?;
                    if endpoints.is_some() {
                        path.pop();
                    }
                    if result.nodes.len() == limits.count {
                        break 'roots;
                    }
                }
                let mut i = n;
                while i > 0 && positions[i - 1] + 1 == choices[i - 1].len() {
                    i -= 1;
                    positions[i] = 0;
                }
                if i == 0 {
                    break;
                }
                positions[i - 1] += 1;
            }
            choices.pop();
        }
    }
    let count = result.nodes.len();
    let nodes = cells(result.nodes, count, 1)?;
    Ok(match outputs {
        TwoOutputRequest::Discarded => Value::output_list(vec![]),
        TwoOutputRequest::Single => Value::output_list(vec![nodes]),
        TwoOutputRequest::Default => nodes,
        TwoOutputRequest::Pair => {
            Value::output_list(vec![nodes, cells(result.edges.unwrap(), count, 1)?])
        }
    })
}
