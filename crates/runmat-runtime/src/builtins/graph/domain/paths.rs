//! Shortest-path preparation shared by graph queries.

use super::{graph_error, BuiltinResult, GraphData};
use std::cmp::Ordering;
use std::collections::{BinaryHeap, VecDeque};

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

enum Prepared<'a> {
    Unweighted(Vec<Vec<usize>>),
    Positive(Vec<Vec<(usize, f64)>>),
    Mixed(&'a GraphData, PathDirection),
}

pub(super) struct ShortestPaths<'a> {
    prepared: Prepared<'a>,
    count: usize,
    name: &'static str,
}

impl<'a> ShortestPaths<'a> {
    pub(super) fn new(
        graph: &'a GraphData,
        direction: PathDirection,
        method: PathMethod,
        name: &'static str,
    ) -> BuiltinResult<Self> {
        let count = graph.node_count;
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
            PathMethod::Unweighted => {
                Prepared::Unweighted(adjacency(graph, direction, |target, _| target))
            }
            PathMethod::Positive => {
                if has_negative {
                    return Err(graph_error(
                        name,
                        format!("{name}: positive paths require nonnegative edge weights"),
                    ));
                }
                Prepared::Positive(adjacency(graph, direction, |target, weight| {
                    (target, weight)
                }))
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
                    bellman_ford(graph, direction, &mut vec![0.0; count], None, name)?;
                }
                Prepared::Mixed(graph, direction)
            }
            PathMethod::Auto => unreachable!("path method was resolved"),
        };
        Ok(Self {
            prepared,
            count,
            name,
        })
    }

    pub(super) fn from(&self, source: usize) -> BuiltinResult<(Vec<f64>, Vec<Option<usize>>)> {
        let mut distances = vec![f64::INFINITY; self.count];
        let mut previous = vec![None; self.count];
        distances[source] = 0.0;
        match &self.prepared {
            Prepared::Unweighted(edges) => {
                breadth_first(edges, source, &mut distances, &mut previous)
            }
            Prepared::Positive(edges) => dijkstra(edges, source, &mut distances, &mut previous),
            Prepared::Mixed(graph, direction) => bellman_ford(
                graph,
                *direction,
                &mut distances,
                Some(previous.as_mut_slice()),
                self.name,
            )?,
        }
        Ok((distances, previous))
    }
}

fn adjacency<T>(
    graph: &GraphData,
    direction: PathDirection,
    entry: impl Fn(usize, f64) -> T,
) -> Vec<Vec<T>> {
    let mut result: Vec<_> = (0..graph.node_count).map(|_| Vec::new()).collect();
    for edge in &graph.edges {
        let (source, target) = direction.endpoints(edge.source, edge.target);
        result[source].push(entry(target, edge.weight));
        if !graph.directed && source != target {
            result[target].push(entry(source, edge.weight));
        }
    }
    result
}

fn breadth_first(
    edges: &[Vec<usize>],
    source: usize,
    distances: &mut [f64],
    previous: &mut [Option<usize>],
) {
    let mut queue = VecDeque::from([source]);
    while let Some(node) = queue.pop_front() {
        for &next in &edges[node] {
            if distances[next].is_infinite() {
                distances[next] = distances[node] + 1.0;
                previous[next] = Some(node);
                queue.push_back(next);
            }
        }
    }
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
    edges: &[Vec<(usize, f64)>],
    source: usize,
    distances: &mut [f64],
    previous: &mut [Option<usize>],
) {
    let mut heap = BinaryHeap::from([QueueItem {
        distance: 0.0,
        node: source,
    }]);
    while let Some(QueueItem { distance, node }) = heap.pop() {
        if distance > distances[node] {
            continue;
        }
        for &(next, weight) in &edges[node] {
            let candidate = distance + weight;
            if candidate < distances[next] {
                distances[next] = candidate;
                previous[next] = Some(node);
                heap.push(QueueItem {
                    distance: candidate,
                    node: next,
                });
            }
        }
    }
}

fn bellman_ford(
    graph: &GraphData,
    direction: PathDirection,
    distances: &mut [f64],
    mut previous: Option<&mut [Option<usize>]>,
    name: &'static str,
) -> BuiltinResult<()> {
    for round in 0..distances.len() {
        let mut changed = false;
        for edge in &graph.edges {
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
