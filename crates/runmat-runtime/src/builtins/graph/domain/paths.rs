//! Shortest-path preparation shared by graph queries.

use super::{graph_error, BuiltinResult, Edge, GraphData};
use crate::context::host_allocation::HostControlVec;
use std::cmp::Ordering;

mod workspace;
pub(super) mod input;
use workspace::PathHeap;
pub(super) use workspace::PathWorkspace;

#[derive(Clone, Copy)]
pub(super) enum PathDirection {
    Outgoing,
    Incoming,
}

impl PathDirection {
    fn endpoints(self, source: usize, target: usize) -> (usize, usize) {
        match self {
            Self::Outgoing => (source, target),
            Self::Incoming => (target, source),
        }
    }
}

#[derive(Clone, Copy)]
pub(super) enum PathMethod {
    Auto,
    Unweighted,
    Positive,
    Mixed,
}

#[derive(Clone, Copy)]
pub(super) struct PathGraph<'a> {
    pub(super) count: usize,
    pub(super) directed: bool,
    pub(super) edges: &'a [Edge],
}

impl<'a> From<&'a GraphData> for PathGraph<'a> {
    fn from(graph: &'a GraphData) -> Self {
        Self {
            count: graph.node_count,
            directed: graph.directed,
            edges: &graph.edges,
        }
    }
}

enum Prepared<'a> {
    Unweighted(Adjacency<usize>),
    Positive(Adjacency<(usize, f64)>),
    Mixed(&'a [Edge], PathDirection),
}

pub(super) struct ShortestPaths<'a> {
    prepared: Prepared<'a>,
    count: usize,
    workspace: PathWorkspace<'a>,
}

pub(super) struct PathLabels {
    pub(super) distances: HostControlVec<f64>,
    pub(super) previous: HostControlVec<Option<usize>>,
}

impl<'a> ShortestPaths<'a> {
    pub(super) fn new(
        graph: &'a GraphData,
        direction: PathDirection,
        method: PathMethod,
        name: &'static str,
    ) -> BuiltinResult<Self> {
        Self::prepare(
            graph.into(),
            direction,
            method,
            PathWorkspace::capture(None, name)?,
        )
    }

    pub(super) fn prepare(
        graph: PathGraph<'a>,
        direction: PathDirection,
        method: PathMethod,
        workspace: PathWorkspace<'a>,
    ) -> BuiltinResult<Self> {
        let count = graph.count;
        let name = workspace.name;
        workspace.check()?;
        let has_negative = graph.edges.iter().any(|edge| edge.weight < 0.0);
        let method = match method {
            PathMethod::Auto if has_negative && graph.directed => PathMethod::Mixed,
            PathMethod::Auto if graph.edges.iter().all(|edge| edge.weight == 1.0) => {
                PathMethod::Unweighted
            }
            PathMethod::Auto => PathMethod::Positive,
            other => other,
        };
        let prepared = match method {
            PathMethod::Unweighted => Prepared::Unweighted(Adjacency::new(
                graph,
                direction,
                &workspace,
                |target, _| target,
            )?),
            PathMethod::Positive => {
                if has_negative {
                    return Err(graph_error(
                        name,
                        format!("{name}: positive paths require nonnegative edge weights"),
                    ));
                }
                Prepared::Positive(Adjacency::new(
                    graph,
                    direction,
                    &workspace,
                    |target, weight| (target, weight),
                )?)
            }
            PathMethod::Mixed => {
                if !graph.directed {
                    return Err(graph_error(
                        name,
                        format!("{name}: mixed weights require a digraph"),
                    ));
                }
                if has_negative {
                    // Zero labels act as a virtual source with an edge to every node.
                    // This detects a cycle even in a disconnected component.
                    let mut labels = workspace.filled(count, 0.0)?;
                    bellman_ford(graph.edges, direction, &mut labels, None, &workspace)?;
                }
                Prepared::Mixed(graph.edges, direction)
            }
            PathMethod::Auto => unreachable!("path method was resolved"),
        };
        Ok(Self {
            prepared,
            count,
            workspace,
        })
    }

    pub(super) fn from(&self, source: usize) -> BuiltinResult<PathLabels> {
        let workspace = &self.workspace;
        if source >= self.count {
            return Err(graph_error(
                workspace.name,
                "path source exceeds the node count",
            ));
        }
        let mut distances = workspace.filled(self.count, f64::INFINITY)?;
        let mut previous = workspace.filled(self.count, None)?;
        distances[source] = 0.0;
        match &self.prepared {
            Prepared::Unweighted(edges) => {
                breadth_first(edges, source, &mut distances, &mut previous, workspace)?
            }
            Prepared::Positive(edges) => {
                dijkstra(edges, source, &mut distances, &mut previous, workspace)?
            }
            Prepared::Mixed(edges, direction) => bellman_ford(
                edges,
                *direction,
                &mut distances,
                Some(&mut previous),
                workspace,
            )?,
        }
        workspace.check()?;
        Ok(PathLabels {
            distances,
            previous,
        })
    }
}

struct Adjacency<T> {
    starts: HostControlVec<usize>,
    entries: HostControlVec<T>,
}

impl<T: Copy + Default> Adjacency<T> {
    fn new(
        graph: PathGraph<'_>,
        direction: PathDirection,
        workspace: &PathWorkspace<'_>,
        entry: impl Fn(usize, f64) -> T,
    ) -> BuiltinResult<Self> {
        let mut starts = workspace.filled(workspace.add(graph.count, 1)?, 0usize)?;
        let visit =
            |add: &mut dyn FnMut(usize, usize, f64) -> BuiltinResult<()>| -> BuiltinResult<()> {
                for (i, edge) in graph.edges.iter().enumerate() {
                    workspace.check_at(i)?;
                    let (source, target) = direction.endpoints(edge.source, edge.target);
                    add(source, target, edge.weight)?;
                    if !graph.directed && source != target {
                        add(target, source, edge.weight)?;
                    }
                }
                Ok(())
            };
        visit(&mut |source, _, _| {
            starts[source + 1] = workspace.add(starts[source + 1], 1)?;
            Ok(())
        })?;
        for node in 0..graph.count {
            workspace.check_at(node)?;
            starts[node + 1] = workspace.add(starts[node], starts[node + 1])?;
        }
        let mut entries = workspace.filled(starts[graph.count], T::default())?;
        let mut cursors = workspace.vec(graph.count)?;
        for (i, &start) in starts[..graph.count].iter().enumerate() {
            workspace.check_at(i)?;
            workspace.push(&mut cursors, start)?;
        }
        visit(&mut |source, target, weight| {
            entries[cursors[source]] = entry(target, weight);
            cursors[source] += 1;
            Ok(())
        })?;
        Ok(Self { starts, entries })
    }

    fn neighbors(&self, node: usize) -> &[T] {
        &self.entries[self.starts[node]..self.starts[node + 1]]
    }
}

fn breadth_first(
    edges: &Adjacency<usize>,
    source: usize,
    distances: &mut [f64],
    previous: &mut [Option<usize>],
    workspace: &PathWorkspace<'_>,
) -> BuiltinResult<()> {
    let mut queue = workspace.vec(distances.len())?;
    workspace.push(&mut queue, source)?;
    let mut cursor = 0;
    while let Some(&node) = queue.get(cursor) {
        workspace.check_at(cursor)?;
        cursor += 1;
        for (i, &next) in edges.neighbors(node).iter().enumerate() {
            workspace.check_at(i)?;
            if distances[next].is_infinite() {
                distances[next] = distances[node] + 1.0;
                previous[next] = Some(node);
                workspace.push(&mut queue, next)?;
            }
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct QueueItem {
    distance: f64,
    node: usize,
}

impl PartialEq for QueueItem {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}
impl Eq for QueueItem {}
impl PartialOrd for QueueItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for QueueItem {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .distance
            .total_cmp(&self.distance)
            .then_with(|| other.node.cmp(&self.node))
    }
}

fn dijkstra(
    edges: &Adjacency<(usize, f64)>,
    source: usize,
    distances: &mut [f64],
    previous: &mut [Option<usize>],
    workspace: &PathWorkspace<'_>,
) -> BuiltinResult<()> {
    let mut heap = PathHeap::new();
    let max_entries = workspace.add(edges.entries.len(), 1)?;
    heap.push(
        workspace,
        max_entries,
        QueueItem {
            distance: 0.0,
            node: source,
        },
    )?;
    let mut popped = 0usize;
    while let Some(QueueItem { distance, node }) = heap.pop() {
        workspace.check_at(popped)?;
        popped += 1;
        if distance > distances[node] {
            continue;
        }
        for (i, &(next, weight)) in edges.neighbors(node).iter().enumerate() {
            workspace.check_at(i)?;
            let candidate = distance + weight;
            if candidate < distances[next] {
                distances[next] = candidate;
                previous[next] = Some(node);
                heap.push(
                    workspace,
                    max_entries,
                    QueueItem {
                        distance: candidate,
                        node: next,
                    },
                )?;
            }
        }
    }
    Ok(())
}

fn bellman_ford(
    edges: &[Edge],
    direction: PathDirection,
    distances: &mut [f64],
    mut previous: Option<&mut [Option<usize>]>,
    workspace: &PathWorkspace<'_>,
) -> BuiltinResult<()> {
    let name = workspace.name;
    for round in 0..distances.len() {
        workspace.check()?;
        let mut changed = false;
        for (i, edge) in edges.iter().enumerate() {
            workspace.check_at(i)?;
            let (source, target) = direction.endpoints(edge.source, edge.target);
            let candidate = distances[source] + edge.weight;
            if candidate == f64::NEG_INFINITY {
                return Err(graph_error(
                    name,
                    format!("{name}: path distance is below the representable range"),
                ));
            }
            if candidate < distances[target] {
                if round + 1 == distances.len() {
                    return Err(graph_error(
                        name,
                        format!("{name}: graph contains a negative-weight cycle"),
                    ));
                }
                distances[target] = candidate;
                if let Some(previous) = previous.as_deref_mut() {
                    previous[target] = Some(source);
                }
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    Ok(())
}
