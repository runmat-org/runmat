use super::*;
use crate::builtins::logical::rel::isequal::values_equal;
use crate::builtins::table::{select_rows, table_variables_ref};
use crate::execution::CpuCooperationBudget;

const NAME: &str = "isisomorphic";
type Labels = Vec<Vec<Value>>;

fn labels(graph: &Value, field: &str, names: &[String], count: usize) -> BuiltinResult<Labels> {
    if names.is_empty() {
        return Ok(Vec::new());
    }
    let Value::Object(object) = graph else {
        return Err(graph_error(NAME, "expected graph"));
    };
    let Some(Value::Object(table)) = object.property(field) else {
        return Err(graph_error(NAME, "missing graph table"));
    };
    let variables = table_variables_ref(table)?;
    let columns = names
        .iter()
        .map(|key| {
            variables
                .and_then(|vars| vars.fields.get(key.as_str()))
                .ok_or_else(|| graph_error(NAME, format!("unknown {field} variable '{key}'")))
        })
        .collect::<BuiltinResult<Vec<_>>>()?;
    (0..count)
        .map(|row| columns.iter().map(|col| select_rows(col, &[row])).collect())
        .collect()
}

struct Network {
    degree: Vec<(usize, usize)>,
    adjacent: Vec<Vec<usize>>,
    arcs: HashMap<(usize, usize), Vec<usize>>,
    nodes: Labels,
    edges: Labels,
}

impl Network {
    fn new(
        value: &Value,
        graph: &GraphData,
        nodes: &[String],
        edges: &[String],
    ) -> BuiltinResult<Self> {
        let mut degree = vec![(0, 0); graph.node_count];
        let mut arcs = HashMap::<_, Vec<usize>>::new();
        for (i, e) in graph.edges.iter().enumerate() {
            let mut add = |a: usize, b: usize| {
                degree[a].0 += 1;
                degree[b].1 += 1;
                arcs.entry((a, b)).or_default().push(i);
            };
            add(e.source, e.target);
            if !graph.directed && e.source != e.target {
                add(e.target, e.source);
            }
        }
        let mut adjacent = vec![Vec::new(); graph.node_count];
        for &(u, v) in arcs.keys() {
            if u != v && (u < v || !arcs.contains_key(&(v, u))) {
                adjacent[u].push(v);
                adjacent[v].push(u);
            }
        }
        for neighbors in &mut adjacent {
            neighbors.sort_unstable();
        }
        Ok(Self {
            adjacent,
            degree,
            arcs,
            nodes: labels(value, "Nodes", nodes, graph.node_count)?,
            edges: labels(value, "Edges", edges, graph.edges.len())?,
        })
    }

    // Parallel edges form a multiset. Each match consumes one occurrence.
    fn compatible(&self, other: &Self, a: (usize, usize), b: (usize, usize)) -> bool {
        let left = self.arcs.get(&a);
        let right = other.arcs.get(&b);
        let (Some(l), Some(r)) = (left, right) else {
            return left.is_none() && right.is_none();
        };
        if l.len() != r.len() {
            return false;
        }
        if self.edges.is_empty() {
            return true;
        }
        let mut candidates = r.clone();
        for &i in l {
            let Some(pos) = candidates
                .iter()
                .position(|&j| equal_labels(&self.edges, i, &other.edges, j))
            else {
                return false;
            };
            candidates.swap_remove(pos);
        }
        true
    }
}
fn equal_labels(a: &Labels, i: usize, b: &Labels, j: usize) -> bool {
    a.is_empty()
        || a[i]
            .iter()
            .zip(&b[j])
            .all(|(x, y)| values_equal(x, y, false))
}

#[runtime_builtin(
    name = "isisomorphic",
    binding_variant = "default",
    builtin_path = "crate::builtins::graph",
    context = true
)]
pub(super) async fn isisomorphic_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    first: Value,
    second: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    let g = admission::graph_data_async(&first, NAME).await?;
    let h = admission::graph_data_async(&second, NAME).await?;
    let (mut nodes, mut edges) = (None, None);
    let mut args = rest.into_iter();
    while let Some(key) = args.next() {
        let key = parsing::scalar_text(&key)
            .map_err(|e| graph_error(NAME, e))?
            .ok_or_else(|| graph_error(NAME, "expected option name"))?;
        let slot = match key.to_ascii_lowercase().as_str() {
            "nodevariables" => &mut nodes,
            "edgevariables" => &mut edges,
            _ => return Err(graph_error(NAME, format!("unknown option '{key}'"))),
        };
        if slot.is_some() {
            return Err(graph_error(NAME, "duplicate option"));
        }
        let names = args
            .next()
            .ok_or_else(|| graph_error(NAME, "missing variable names"))?;
        *slot = Some(parsing::parse_string_vector(&names).map_err(|e| graph_error(NAME, e))?);
    }
    let nodes = nodes.unwrap_or_default();
    let edges = edges.unwrap_or_default();
    let a = Network::new(&first, &g, &nodes, &edges)?;
    let b = Network::new(&second, &h, &nodes, &edges)?;
    if g.directed != h.directed || g.node_count != h.node_count || g.edges.len() != h.edges.len() {
        return Ok(Value::Bool(false));
    }
    let n = g.node_count;
    let mut by_degree = HashMap::<_, Vec<usize>>::new();
    for (i, &degree) in b.degree.iter().enumerate() {
        by_degree.entry(degree).or_default().push(i);
    }
    let mut counts = HashMap::new();
    for &degree in &a.degree {
        *counts.entry(degree).or_insert(0usize) += 1;
    }
    if counts
        .iter()
        .any(|(k, v)| by_degree.get(k).map(Vec::len) != Some(*v))
    {
        return Ok(Value::Bool(false));
    }
    // Start components at a rare degree. Expand from mapped neighbors to
    // avoid trying arbitrary permutations of a whole side of a bipartite graph.
    let mut roots: Vec<_> = (0..n).collect();
    roots.sort_by_key(|&i| by_degree.get(&a.degree[i]).map_or(0, Vec::len));
    let mut parent = vec![None; n];
    let mut order = Vec::with_capacity(n);
    let mut seen = vec![false; n];
    for root in roots {
        if seen[root] {
            continue;
        }
        seen[root] = true;
        let mut next = order.len();
        order.push(root);
        while next < order.len() {
            let u = order[next];
            next += 1;
            for &v in &a.adjacent[u] {
                if !seen[v] {
                    seen[v] = true;
                    parent[v] = Some(u);
                    order.push(v);
                }
            }
        }
    }
    let mut used = vec![false; n];
    let mut mapping = vec![usize::MAX; n];
    let mut cursor = vec![0; n];
    let mut depth = 0;
    let mut budget = runtime
        .as_ref()
        .map(|r| CpuCooperationBudget::new(r.execution().clone(), r.cancellation()));
    // Each extension checks the loop and both directions to mapped neighbors.
    // Explicit cursors allow long paths without recursion on the host stack.
    while depth < n {
        if let Some(budget) = budget.as_mut() {
            budget
                .checkpoint(1 + a.adjacent[order[depth]].len() as u64)
                .await
                .map_err(|e| e.into_runtime_error_in_context(runtime.as_ref()))?;
        }
        let i = order[depth];
        let group = if let Some(p) = parent[i] {
            &b.adjacent[mapping[p]]
        } else if let Some(group) = by_degree.get(&a.degree[i]) {
            group
        } else {
            return Ok(Value::Bool(false));
        };
        let Some(&j) = group.get(cursor[depth]) else {
            if depth == 0 {
                return Ok(Value::Bool(false));
            }
            cursor[depth] = 0;
            depth -= 1;
            used[mapping[order[depth]]] = false;
            mapping[order[depth]] = usize::MAX;
            continue;
        };
        cursor[depth] += 1;
        if used[j]
            || a.degree[i] != b.degree[j]
            || a.adjacent[i].len() != b.adjacent[j].len()
            || !equal_labels(&a.nodes, i, &b.nodes, j)
            || !a.compatible(&b, (i, i), (j, j))
        {
            continue;
        }
        // A bijection preserving every arc and multiplicity also preserves
        // nonedges because the edge counts are equal.
        if a.adjacent[i].iter().all(|&p| {
            mapping[p] == usize::MAX
                || a.compatible(&b, (p, i), (mapping[p], j))
                    && a.compatible(&b, (i, p), (j, mapping[p]))
        }) {
            mapping[i] = j;
            used[j] = true;
            depth += 1;
        }
    }
    Ok(Value::Bool(true))
}
