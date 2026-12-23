//! Spatial index over a request's entity-local sources.
//!
//! `evaluate_at` grades every entity-local source of the request at each query point. Most of
//! them are dominated there: their smallest possible graded size at the distance of their support
//! bounds already exceeds the point's coarsest length, and `graded` drops them before sorting.
//! Scanning them all made each query linear in the source count; a model with a few thousand
//! edge and gap sources spent most of its surface meshing in that scan.
//!
//! The tree returns a superset of the sources that pass that same dominance test, so `graded`
//! still applies the exact test to each candidate and the field value does not change. A node is
//! skipped only when no source below it can pass:
//!
//! - every source's graded size is at least its characteristic length, so a node whose smallest
//!   characteristic length exceeds the reach holds no candidate;
//! - a source passes only within `reach / slope + offset` of its bounds, where `offset` depends
//!   only on the source (see [`reach_offset_m`]), so a node farther than that, using its largest
//!   offset, holds no candidate.
use super::local::{bounds_distance, LocalMetricSource, SourceSupport};

const LEAF_SOURCES: usize = 8;

/// Relative slack on the node tests, far above the rounding of the bound arithmetic.
const NODE_SLACK: f64 = 1.0e-9;

#[derive(Debug, Clone, PartialEq)]
pub(super) struct SourceTree {
    /// Source indices, permuted so each leaf owns a contiguous range.
    order: Vec<usize>,
    nodes: Vec<SourceNode>,
    slope: f64,
}

/// What [`SourceTree::expand`] yields: a node at its bound distance, or a source index.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum TreeEntry {
    Node(f64, usize),
    Source(usize),
}

#[derive(Debug, Clone, PartialEq)]
struct SourceNode {
    bounds: ([f64; 3], [f64; 3]),
    minimum_size_m: f64,
    maximum_offset_m: f64,
    kind: NodeKind,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum NodeKind {
    Leaf { start: usize, end: usize },
    Internal { left: usize, right: usize },
}

impl SourceTree {
    /// Indexes `sources` for a positive grading `slope`; `None` when nothing needs an index.
    pub(super) fn new(sources: &[LocalMetricSource], slope: f64) -> Option<Self> {
        if sources.is_empty() || !slope.is_finite() || slope <= 0.0 {
            return None;
        }
        let mut tree = Self {
            order: (0..sources.len()).collect(),
            nodes: Vec::with_capacity(2 * sources.len() / LEAF_SOURCES + 1),
            slope,
        };
        let count = sources.len();
        tree.build(sources, 0, count);
        Some(tree)
    }

    fn build(&mut self, sources: &[LocalMetricSource], start: usize, end: usize) -> usize {
        let mut minimum = [f64::INFINITY; 3];
        let mut maximum = [f64::NEG_INFINITY; 3];
        let mut minimum_size_m = f64::INFINITY;
        let mut maximum_offset_m = f64::NEG_INFINITY;
        for &index in &self.order[start..end] {
            let source = &sources[index];
            for axis in 0..3 {
                minimum[axis] = minimum[axis].min(source.bounds.0[axis]);
                maximum[axis] = maximum[axis].max(source.bounds.1[axis]);
            }
            minimum_size_m = minimum_size_m.min(source.characteristic_length_m);
            maximum_offset_m = maximum_offset_m.max(reach_offset_m(source, self.slope));
        }
        let node = self.nodes.len();
        self.nodes.push(SourceNode {
            bounds: (minimum, maximum),
            minimum_size_m,
            maximum_offset_m,
            kind: NodeKind::Leaf { start, end },
        });
        if end - start > LEAF_SOURCES {
            let extent: [f64; 3] = std::array::from_fn(|axis| maximum[axis] - minimum[axis]);
            let axis = (0..3)
                .max_by(|left, right| extent[*left].total_cmp(&extent[*right]))
                .unwrap_or(0);
            let center =
                |index: usize| sources[index].bounds.0[axis] + sources[index].bounds.1[axis];
            self.order[start..end].sort_by(|left, right| {
                center(*left)
                    .total_cmp(&center(*right))
                    .then(left.cmp(right))
            });
            let middle = start + (end - start) / 2;
            let left = self.build(sources, start, middle);
            let right = self.build(sources, middle, end);
            self.nodes[node].kind = NodeKind::Internal { left, right };
        }
        node
    }

    /// The root, at its bound distance from `point`, when it may hold a candidate for
    /// `reach_length`.
    pub(super) fn root(&self, point: [f64; 3], reach_length: f64) -> Option<TreeEntry> {
        self.node_entry(0, point, reach_length)
    }

    /// Opens node `index`: its children that may hold a candidate for `reach_length`, each at its
    /// bound distance from `point`, or a leaf's sources. A node's bound distance never exceeds
    /// that of a source below it, so drawing entries nearest first visits the sources in bound
    /// order.
    pub(super) fn expand(
        &self,
        index: usize,
        point: [f64; 3],
        reach_length: f64,
        visit: &mut dyn FnMut(TreeEntry),
    ) {
        match self.nodes[index].kind {
            NodeKind::Leaf { start, end } => {
                for &source in &self.order[start..end] {
                    visit(TreeEntry::Source(source));
                }
            }
            NodeKind::Internal { left, right } => {
                for child in [left, right] {
                    if let Some(entry) = self.node_entry(child, point, reach_length) {
                        visit(entry);
                    }
                }
            }
        }
    }

    fn node_entry(&self, index: usize, point: [f64; 3], reach_length: f64) -> Option<TreeEntry> {
        let node = &self.nodes[index];
        self.may_hold_candidate(node, point, reach_length)
            .then(|| TreeEntry::Node(bounds_distance(node.bounds, point), index))
    }

    /// Indices, ascending, of every source that may pass the dominance test at `point` for a
    /// coarsest length `reach_length`, plus possibly some that do not.
    #[cfg(test)]
    pub(super) fn candidates(&self, point: [f64; 3], reach_length: f64) -> Vec<usize> {
        let mut result = Vec::new();
        let mut stack = vec![0usize];
        while let Some(index) = stack.pop() {
            let node = &self.nodes[index];
            if !self.may_hold_candidate(node, point, reach_length) {
                continue;
            }
            match node.kind {
                NodeKind::Leaf { start, end } => result.extend_from_slice(&self.order[start..end]),
                NodeKind::Internal { left, right } => {
                    stack.push(right);
                    stack.push(left);
                }
            }
        }
        result.sort_unstable();
        result
    }

    fn may_hold_candidate(&self, node: &SourceNode, point: [f64; 3], reach_length: f64) -> bool {
        if !reach_length.is_finite() {
            return true;
        }
        if node.minimum_size_m > reach_length * (1.0 + NODE_SLACK) {
            return false;
        }
        let reach_distance = reach_length / self.slope;
        let limit = reach_distance + node.maximum_offset_m;
        let slack = NODE_SLACK * (reach_distance.abs() + node.maximum_offset_m.abs());
        bounds_distance(node.bounds, point) <= limit + slack
    }
}

/// The offset `k` such that a source can pass the dominance test for reach `R` only where the
/// distance to its bounds is at most `R / slope + k`.
///
/// - Entity support of length `c`: the lower size is `c + slope * max(0, d - c)`, at most `R`
///   only if `d <= c + (R - c) / slope`, so `k = c (1 - 1 / slope)`.
/// - Located support with sizes in `[c, C]`: the lower size is
///   `max(c, (1 - slope) c* + slope d)` with `c* = c` when `slope <= 1` and `C` otherwise, at
///   most `R` only if `d <= R / slope - (1 - slope) c* / slope`.
fn reach_offset_m(source: &LocalMetricSource, slope: f64) -> f64 {
    let minimum = source.characteristic_length_m;
    match source.support {
        SourceSupport::Entity(_) => minimum * (1.0 - slope.recip()),
        SourceSupport::Located { maximum_scale, .. } => {
            let size = if slope <= 1.0 {
                minimum
            } else {
                minimum * maximum_scale
            };
            -(1.0 - slope) * size / slope
        }
    }
}
