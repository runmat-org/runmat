//! Interior seeding before quality refinement.
//!
//! After constraint recovery the volume holds only boundary points, so its cells span the
//! domain and every refinement insertion replaces a cavity of thousands of cells. Seeding
//! places a coarse set of interior points first, as octree-based mesh generators do: each
//! region's bounding cube is subdivided until a cell is shorter than twice the local target
//! length, and the centre of every leaf becomes a candidate point. Candidates are inserted in
//! the octree's depth-first (Z-order) sequence through the same Delaunay insertion refinement
//! uses, so every topology and quality invariant holds. Refinement then starts from cells about
//! one target length across, and its cavities stay small.
//!
//! A candidate is inserted only when it lies strictly inside a cell of its own region, at least
//! one local target length from every protected facet and segment, and outside the smallest
//! enclosing ball of every protected facet and segment, so seeds never encroach on recovered
//! constraints. The order, coordinates and identities depend only on the topology and the
//! sizing field; nothing is random.
use super::super::error::{quality_error, refinement_error};
use super::super::{
    error, DelaunayVolumeMeshError, DelaunayVolumeMeshErrorKind, DelaunayVolumeMeshStage,
};
use crate::cdt::insertion::prepare_delaunay_volume_node_insertion_with_prepared_barriers_from_hint;
use crate::cdt::insertion::topology_access::TetrahedralTopology;
use crate::cdt::mutation::TopologyMutation;
use crate::cdt::volume_state::{SearchState, VolumeStateErrorKind, WorkingState};
use crate::cdt::{
    DelaunayInsertionErrorKind, DelaunayVolumeNode, DelaunayVolumeRefinementStepOptions,
};
use runmat_geometry_core::PersistentEntityId;
use runmat_meshing_core::quality::predicate::{orient3d, PredicateSign};
use runmat_meshing_core::{MeshingCancellationSignal, StableDigest};
use runmat_meshing_size::metric::MetricTensor3;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};

/// An octree cell is split while it is at least this many local target lengths across, so a
/// leaf is between one and two target lengths across. Seeds therefore sit at least about one
/// target length apart and never make the mesh finer than requested; refinement adds the
/// remaining points, each into a cavity of a few cells.
const SUBDIVIDE_AT_TARGET_LENGTHS: f64 = 2.0;
/// A seed keeps at least this many local target lengths from every protected facet and
/// segment. The layer next to the boundary is left to refinement, which grades it against the
/// boundary points.
const BOUNDARY_CLEARANCE_TARGET_LENGTHS: f64 = 1.0;
/// Depth bound for the octree. 2^-40 of a model's extent is far below any representable target
/// length, so this only guards against an invalid sizing field.
const MAXIMUM_DEPTH: u32 = 40;
/// Seeds inserted between commits of the shared working state.
const SEEDS_PER_COMMIT: usize = 1024;
const SEED_IDENTITY_DOMAIN: &[u8] = b"runmat.meshing.tetrahedron.interior_seed.v1";

type Bounds = ([f64; 3], [f64; 3]);

pub(super) struct InteriorSeeds {
    candidates: Vec<([f64; 3], usize)>,
    regions: Vec<PersistentEntityId>,
    next: usize,
    hint: Option<u32>,
    inserted: u64,
    skipped: u64,
}

impl InteriorSeeds {
    /// Candidate points for every region, in a fixed order.
    pub(super) fn plan(
        state: &WorkingState<'_>,
        cancellation: &dyn MeshingCancellationSignal,
    ) -> Result<Self, DelaunayVolumeMeshError> {
        let topology = state.topology();
        let prepared = state.preparation();
        let nodes = &topology.nodes;
        let point = |index: u32| nodes[index as usize].coordinates_m.canonical_value();
        let mut region_bounds = BTreeMap::<PersistentEntityId, Bounds>::new();
        let mut hint = None;
        for (slot, cell) in topology.tetrahedra.iter().enumerate() {
            let Some(cell) = cell else { continue };
            let Some(region) = &cell.region_id else {
                continue;
            };
            hint.get_or_insert(slot as u32);
            let bounds = region_bounds
                .entry(region.clone())
                .or_insert(([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]));
            for vertex in cell.vertex_indices {
                include(bounds, point(vertex));
            }
        }
        let mut items = Vec::new();
        for facet in prepared.protected_facets() {
            let corners = facet.map(|identity| topology.node_index(identity));
            if let [Some(a), Some(b), Some(c)] = corners {
                items.push(ClearanceItem::triangle([point(a), point(b), point(c)]));
            }
        }
        for segment in prepared.protected_segments() {
            let ends = segment.map(|identity| topology.node_index(identity));
            if let [Some(a), Some(b)] = ends {
                items.push(ClearanceItem::segment([point(a), point(b)]));
            }
        }
        let clearance = ClearanceTree::new(items);
        let regions = region_bounds.keys().cloned().collect::<Vec<_>>();
        let mut candidates = Vec::new();
        for (region_index, (region, bounds)) in region_bounds.iter().enumerate() {
            let extent = (0..3)
                .map(|axis| bounds.1[axis] - bounds.0[axis])
                .fold(0.0, f64::max);
            if !(extent.is_finite() && extent > 0.0) {
                continue;
            }
            let centre =
                std::array::from_fn::<f64, 3, _>(|axis| 0.5 * (bounds.0[axis] + bounds.1[axis]));
            // Depth-first with children in fixed binary order gives the Z-order sequence, so
            // consecutive seeds are neighbours and point location walks stay short.
            let mut stack = vec![(centre, 0.5 * extent, 0_u32)];
            while let Some((centre, half, depth)) = stack.pop() {
                if cancellation.is_cancelled() {
                    return Err(cancelled());
                }
                if (0..3).any(|axis| {
                    centre[axis] + half < bounds.0[axis] || centre[axis] - half > bounds.1[axis]
                }) {
                    continue;
                }
                let metric = prepared
                    .interior_metric(nodes, centre, region)
                    .map_err(quality_error)?;
                let target = coarsest_length(metric);
                if 2.0 * half >= SUBDIVIDE_AT_TARGET_LENGTHS * target && depth < MAXIMUM_DEPTH {
                    let quarter = 0.5 * half;
                    for child in (0..8_u8).rev() {
                        let offset = std::array::from_fn::<f64, 3, _>(|axis| {
                            if child & (1 << axis) == 0 {
                                -quarter
                            } else {
                                quarter
                            }
                        });
                        let child_centre = std::array::from_fn(|axis| centre[axis] + offset[axis]);
                        stack.push((child_centre, quarter, depth + 1));
                    }
                    continue;
                }
                let inside_bounds = (0..3)
                    .all(|axis| centre[axis] > bounds.0[axis] && centre[axis] < bounds.1[axis]);
                if inside_bounds
                    && clearance.is_clear(centre, BOUNDARY_CLEARANCE_TARGET_LENGTHS * target)
                {
                    candidates.push((centre, region_index));
                }
            }
        }
        tracing::info!(
            regions = regions.len(),
            candidates = candidates.len(),
            protected_items = clearance.items.len(),
            "interior seeding planned"
        );
        Ok(Self {
            candidates,
            regions,
            next: 0,
            hint,
            inserted: 0,
            skipped: 0,
        })
    }

    /// Insert the next batch of seeds, at most `remaining`. `None` when every candidate was
    /// tried or the insertion budget is spent.
    pub(super) fn insert_batch(
        &mut self,
        state: &mut WorkingState<'_>,
        options: DelaunayVolumeRefinementStepOptions,
        remaining: u64,
        cancellation: &dyn MeshingCancellationSignal,
    ) -> Result<Option<Vec<DelaunayVolumeNode>>, DelaunayVolumeMeshError> {
        let limit = usize::try_from(remaining)
            .unwrap_or(usize::MAX)
            .min(SEEDS_PER_COMMIT);
        if self.next >= self.candidates.len() || limit == 0 {
            if self.next < self.candidates.len() || self.inserted > 0 || self.skipped > 0 {
                tracing::info!(
                    inserted = self.inserted,
                    skipped = self.skipped,
                    untried = self.candidates.len() - self.next,
                    "interior seeding finished"
                );
                self.next = self.candidates.len();
                self.inserted = 0;
                self.skipped = 0;
            }
            return Ok(None);
        }
        let mut batch = state.trial();
        let mut inserted = Vec::new();
        let mut exhausted = false;
        while self.next < self.candidates.len() && inserted.len() < limit {
            if cancellation.is_cancelled() {
                return Err(cancelled());
            }
            let (point, region_index) = self.candidates[self.next];
            self.next += 1;
            let region = &self.regions[region_index];
            let topology = batch.topology();
            let start = self
                .hint
                .filter(|cell| topology.tetrahedron(*cell).is_some())
                .or_else(|| first_live_cell(topology));
            let Some(start) = start else { break };
            let Some(cell) = locate(topology, start, point) else {
                self.skipped += 1;
                continue;
            };
            self.hint = Some(cell);
            let in_region = topology
                .tetrahedron(cell)
                .is_some_and(|found| found.region_id.as_ref() == Some(region));
            if !in_region || topology.contains_position(point) {
                self.skipped += 1;
                continue;
            }
            let node = DelaunayVolumeNode::explicit(seed_identity(point), point);
            if topology.node_index(node.identity).is_some() {
                self.skipped += 1;
                continue;
            }
            let insertion =
                match prepare_delaunay_volume_node_insertion_with_prepared_barriers_from_hint(
                    topology,
                    node,
                    batch.preparation().protected_facets(),
                    true,
                    Some(cell),
                    options.insertion,
                    cancellation,
                ) {
                    Ok(insertion) => insertion,
                    Err(failure)
                        if matches!(
                            failure.kind,
                            DelaunayInsertionErrorKind::InvalidNode
                                | DelaunayInsertionErrorKind::InvalidTopology
                                | DelaunayInsertionErrorKind::PointOutsideTopology
                        ) =>
                    {
                        self.skipped += 1;
                        continue;
                    }
                    Err(failure)
                        if matches!(failure.kind, DelaunayInsertionErrorKind::ResourceLimit) =>
                    {
                        exhausted = true;
                        break;
                    }
                    Err(failure)
                        if matches!(failure.kind, DelaunayInsertionErrorKind::Cancelled) =>
                    {
                        return Err(cancelled());
                    }
                    Err(failure) => {
                        return Err(error(
                            DelaunayVolumeMeshStage::Refinement,
                            DelaunayVolumeMeshErrorKind::InvalidTopology,
                            format!("interior seed insertion failed: {}", failure.reason),
                        ))
                    }
                };
            let node = insertion.node;
            let mut trial = batch.trial();
            match trial.insert_prepared(insertion, options, cancellation) {
                Ok(()) => {}
                Err(failure)
                    if matches!(
                        failure.kind,
                        VolumeStateErrorKind::InvalidTopology
                            | VolumeStateErrorKind::InvalidInput
                            | VolumeStateErrorKind::InvalidQuality
                    ) =>
                {
                    self.skipped += 1;
                    continue;
                }
                Err(failure) if matches!(failure.kind, VolumeStateErrorKind::ResourceLimit) => {
                    exhausted = true;
                    break;
                }
                Err(failure) => return Err(refinement_error(failure.into())),
            }
            trial.commit();
            let topology = batch.topology();
            self.hint = topology
                .node_index(node.identity)
                .and_then(|index| topology.vertex_stars[index as usize].first().copied());
            inserted.push(node);
        }
        if exhausted {
            self.next = self.candidates.len();
        }
        if inserted.is_empty() {
            drop(batch);
            return self.insert_batch(state, options, 0, cancellation);
        }
        let change = batch
            .commit_prepared(cancellation)
            .map_err(|failure| refinement_error(failure.into()))?;
        state.rebase_committed(change);
        self.inserted += inserted.len() as u64;
        Ok(Some(inserted))
    }
}

fn cancelled() -> DelaunayVolumeMeshError {
    error(
        DelaunayVolumeMeshStage::Refinement,
        DelaunayVolumeMeshErrorKind::Cancelled,
        "interior seeding was cancelled",
    )
}

fn include(bounds: &mut Bounds, point: [f64; 3]) {
    for (axis, value) in point.into_iter().enumerate() {
        bounds.0[axis] = bounds.0[axis].min(value);
        bounds.1[axis] = bounds.1[axis].max(value);
    }
}

fn first_live_cell(topology: &TopologyMutation) -> Option<u32> {
    topology
        .tetrahedra
        .iter()
        .position(Option::is_some)
        .map(|slot| slot as u32)
}

/// The coarsest directional length of `metric`, bounded from above through the smallest
/// eigenvalue estimate `det / λmax²` (exact for isotropic sizing). Spacing seeds at this
/// length keeps them at or above the target in every direction.
fn coarsest_length(metric: MetricTensor3) -> f64 {
    let rows = [
        metric.xx.abs() + metric.xy.abs() + metric.xz.abs(),
        metric.xy.abs() + metric.yy.abs() + metric.yz.abs(),
        metric.xz.abs() + metric.yz.abs() + metric.zz.abs(),
    ];
    let maximum = rows.into_iter().fold(0.0, f64::max);
    let determinant = metric.xx * metric.yy * metric.zz + 2.0 * metric.xy * metric.xz * metric.yz
        - metric.xx * metric.yz * metric.yz
        - metric.yy * metric.xz * metric.xz
        - metric.zz * metric.xy * metric.xy;
    let length = (determinant / (maximum * maximum)).sqrt().recip();
    if length.is_finite() && length > 0.0 {
        length
    } else {
        f64::INFINITY
    }
}

fn seed_identity(point: [f64; 3]) -> StableDigest {
    let mut hasher = Sha256::new();
    hasher.update(SEED_IDENTITY_DOMAIN);
    for coordinate in point {
        hasher.update(coordinate.to_bits().to_be_bytes());
    }
    StableDigest::from_bytes(hasher.finalize().into())
}

/// The cell strictly containing `point`, found by walking from `start` across the face whose
/// plane separates the cell from the point. `None` when the walk leaves the complex, revisits a
/// cell or meets the point on a face; such a candidate is skipped.
fn locate(topology: &TopologyMutation, start: u32, point: [f64; 3]) -> Option<u32> {
    let mut visited = BTreeSet::new();
    let mut current = start;
    while visited.insert(current) {
        let cell = topology.tetrahedron(current)?;
        let corners = cell.vertex_indices.map(|vertex| {
            topology.nodes[vertex as usize]
                .coordinates_m
                .canonical_value()
        });
        let mut crossing = None;
        for replace in 0..4 {
            let mut simplex = corners;
            simplex[replace] = point;
            match orient3d(simplex).ok()? {
                PredicateSign::Positive => {}
                PredicateSign::Zero => return None,
                PredicateSign::Negative => {
                    crossing = Some(replace);
                    break;
                }
            }
        }
        let Some(opposite) = crossing else {
            return Some(current);
        };
        current = cell.neighbors[opposite]?;
    }
    None
}

/// A protected facet or segment with the smallest ball enclosing it and its edges' diametral
/// balls.
struct ClearanceItem {
    corners: [[f64; 3]; 3],
    segment: bool,
    balls: Vec<([f64; 3], f64)>,
    bounds: Bounds,
}

impl ClearanceItem {
    fn triangle(corners: [[f64; 3]; 3]) -> Self {
        let mut balls = (0..3)
            .map(|edge| diametral(corners[edge], corners[(edge + 1) % 3]))
            .collect::<Vec<_>>();
        balls.push(smallest_enclosing_ball(corners));
        Self::with_balls(corners, false, balls)
    }

    fn segment(ends: [[f64; 3]; 2]) -> Self {
        Self::with_balls(
            [ends[0], ends[1], ends[1]],
            true,
            vec![diametral(ends[0], ends[1])],
        )
    }

    fn with_balls(corners: [[f64; 3]; 3], segment: bool, balls: Vec<([f64; 3], f64)>) -> Self {
        let mut bounds = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        for corner in corners {
            include(&mut bounds, corner);
        }
        for (centre, radius) in &balls {
            include(&mut bounds, centre.map(|value| value - radius));
            include(&mut bounds, centre.map(|value| value + radius));
        }
        Self {
            corners,
            segment,
            balls,
            bounds,
        }
    }

    /// Closer than `clearance` to the item, or inside one of its balls.
    fn conflicts(&self, point: [f64; 3], clearance: f64) -> bool {
        let distance = if self.segment {
            segment_distance(point, self.corners[0], self.corners[1])
        } else {
            triangle_distance(point, self.corners)
        };
        distance < clearance
            || self
                .balls
                .iter()
                .any(|(centre, radius)| norm(sub(point, *centre)) < *radius)
    }
}

/// Bounding-volume hierarchy over the clearance items, split at the median centroid of the
/// longest axis.
struct ClearanceTree {
    items: Vec<ClearanceItem>,
    nodes: Vec<(Bounds, ClearanceNode)>,
}

enum ClearanceNode {
    Leaf(usize, usize),
    Internal(usize, usize),
}

const CLEARANCE_LEAF_ITEMS: usize = 8;

impl ClearanceTree {
    fn new(mut items: Vec<ClearanceItem>) -> Self {
        let mut nodes = Vec::with_capacity(2 * items.len() / CLEARANCE_LEAF_ITEMS + 1);
        let count = items.len();
        if count > 0 {
            Self::build(&mut items, 0, count, &mut nodes);
        }
        Self { items, nodes }
    }

    fn build(
        items: &mut [ClearanceItem],
        start: usize,
        end: usize,
        nodes: &mut Vec<(Bounds, ClearanceNode)>,
    ) -> usize {
        let mut bounds = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        for item in &items[start..end] {
            include(&mut bounds, item.bounds.0);
            include(&mut bounds, item.bounds.1);
        }
        let index = nodes.len();
        nodes.push((bounds, ClearanceNode::Leaf(start, end)));
        if end - start > CLEARANCE_LEAF_ITEMS {
            let axis = (0..3)
                .max_by(|left, right| {
                    (bounds.1[*left] - bounds.0[*left])
                        .total_cmp(&(bounds.1[*right] - bounds.0[*right]))
                })
                .unwrap_or(0);
            let key = |item: &ClearanceItem| item.bounds.0[axis] + item.bounds.1[axis];
            items[start..end].sort_by(|left, right| key(left).total_cmp(&key(right)));
            let middle = start + (end - start) / 2;
            let left = Self::build(items, start, middle, nodes);
            let right = Self::build(items, middle, end, nodes);
            nodes[index].1 = ClearanceNode::Internal(left, right);
        }
        index
    }

    fn is_clear(&self, point: [f64; 3], clearance: f64) -> bool {
        if self.nodes.is_empty() {
            return true;
        }
        let mut stack = vec![0_usize];
        while let Some(index) = stack.pop() {
            let (bounds, node) = &self.nodes[index];
            if bounds_distance(*bounds, point) >= clearance {
                continue;
            }
            match *node {
                ClearanceNode::Leaf(start, end) => {
                    if self.items[start..end]
                        .iter()
                        .any(|item| item.conflicts(point, clearance))
                    {
                        return false;
                    }
                }
                ClearanceNode::Internal(left, right) => {
                    stack.push(right);
                    stack.push(left);
                }
            }
        }
        true
    }
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn norm(a: [f64; 3]) -> f64 {
    dot(a, a).sqrt()
}

fn bounds_distance(bounds: Bounds, point: [f64; 3]) -> f64 {
    let gap = std::array::from_fn::<f64, 3, _>(|axis| {
        (bounds.0[axis] - point[axis])
            .max(point[axis] - bounds.1[axis])
            .max(0.0)
    });
    norm(gap)
}

fn diametral(a: [f64; 3], b: [f64; 3]) -> ([f64; 3], f64) {
    (
        std::array::from_fn(|axis| 0.5 * (a[axis] + b[axis])),
        0.5 * norm(sub(b, a)),
    )
}

/// The smallest ball enclosing a triangle: the longest edge's diametral ball when the triangle
/// is right or obtuse, its circumscribed ball otherwise.
fn smallest_enclosing_ball(corners: [[f64; 3]; 3]) -> ([f64; 3], f64) {
    for vertex in 0..3 {
        let apex = corners[vertex];
        let left = corners[(vertex + 1) % 3];
        let right = corners[(vertex + 2) % 3];
        if dot(sub(left, apex), sub(right, apex)) <= 0.0 {
            return diametral(left, right);
        }
    }
    let [a, b, c] = corners;
    let ab = sub(b, a);
    let ac = sub(c, a);
    let normal = cross(ab, ac);
    let denominator = 2.0 * dot(normal, normal);
    if !(denominator.is_finite() && denominator > 0.0) {
        let longest = (0..3)
            .max_by(|left, right| {
                norm(sub(corners[(*left + 1) % 3], corners[*left]))
                    .total_cmp(&norm(sub(corners[(*right + 1) % 3], corners[*right])))
            })
            .unwrap_or(0);
        return diametral(corners[longest], corners[(longest + 1) % 3]);
    }
    let first = cross(normal, ab).map(|value| value * dot(ac, ac));
    let second = cross(ac, normal).map(|value| value * dot(ab, ab));
    let offset =
        std::array::from_fn::<f64, 3, _>(|axis| (first[axis] + second[axis]) / denominator);
    (
        std::array::from_fn(|axis| a[axis] + offset[axis]),
        norm(offset),
    )
}

fn segment_distance(point: [f64; 3], a: [f64; 3], b: [f64; 3]) -> f64 {
    let ab = sub(b, a);
    let length = dot(ab, ab);
    let t = if length > 0.0 {
        (dot(sub(point, a), ab) / length).clamp(0.0, 1.0)
    } else {
        0.0
    };
    norm(sub(
        point,
        std::array::from_fn(|axis| a[axis] + t * ab[axis]),
    ))
}

/// Distance to a closed triangle: the plane distance when the projection falls inside,
/// otherwise the nearest edge.
fn triangle_distance(point: [f64; 3], [a, b, c]: [[f64; 3]; 3]) -> f64 {
    let normal = cross(sub(b, a), sub(c, a));
    let area = dot(normal, normal);
    if area > 0.0 {
        let inside = [(a, b), (b, c), (c, a)]
            .iter()
            .all(|(from, to)| dot(cross(sub(*to, *from), sub(point, *from)), normal) >= 0.0);
        if inside {
            return (dot(sub(point, a), normal) / area.sqrt()).abs();
        }
    }
    segment_distance(point, a, b)
        .min(segment_distance(point, b, c))
        .min(segment_distance(point, c, a))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clearance_rejects_points_near_or_inside_protected_balls() {
        let tree = ClearanceTree::new(vec![ClearanceItem::triangle([
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ])]);
        assert!(!tree.is_clear([0.2, 0.2, 0.05], 0.1));
        // Outside the clearance distance but inside the facet's enclosing ball.
        assert!(!tree.is_clear([0.5, 0.5, 0.3], 0.1));
        assert!(tree.is_clear([0.25, 0.25, 2.0], 1.0));
        assert!(tree.is_clear([3.0, 3.0, 3.0], 1.0));
    }

    #[test]
    fn coarsest_length_is_the_isotropic_target() {
        let metric = MetricTensor3::isotropic_length_m(0.25).unwrap();
        assert!((coarsest_length(metric) - 0.25).abs() < 1.0e-12);
    }

    #[test]
    fn triangle_distance_matches_plane_and_edge_regions() {
        let triangle = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        assert!((triangle_distance([0.2, 0.2, 0.5], triangle) - 0.5).abs() < 1.0e-12);
        assert!((triangle_distance([-1.0, 0.5, 0.0], triangle) - 1.0).abs() < 1.0e-12);
    }
}
