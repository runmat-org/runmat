use std::collections::{BTreeMap, BTreeSet};

use runmat_geometry_core::{
    GeometryAllocationReservation, GeometryEvaluationControl, PersistentEntityId,
};
use runmat_meshing_core::{
    MetricContribution, MetricContributionScope, MetricSourceKind, MetricTensor3,
};

use super::{SharedCurveError, SharedCurveErrorKind};
use blockers::GapBlockers;
use runmat_meshing_size::metric::{
    DirectionalMetricEnvelope, LocatedMetricSample, LocatedMetricSource,
};

mod blockers;

#[derive(Clone, Debug)]
pub(super) struct EdgeWitness {
    pub edge_id: PersistentEntityId,
    /// The exact edge's geometric tolerance; separations within the pair's combined
    /// tolerance are the same location.
    pub tolerance_m: f64,
    pub endpoint_ids: BTreeSet<PersistentEntityId>,
    pub face_ids: BTreeSet<PersistentEntityId>,
    /// Solids bounded by the edge's faces; empty for sheet geometry.
    pub solid_ids: BTreeSet<PersistentEntityId>,
    pub points_m: Vec<[f64; 3]>,
    /// Per face the edge bounds, the unit surface normal at each of `points_m` (sign as
    /// evaluated). Empty when no normals were sampled.
    pub face_normals: BTreeMap<PersistentEntityId, Vec<[f64; 3]>>,
    /// Per face the edge bounds, the sign that turns that face's sampled normal away from each
    /// solid the face bounds (see `FaceWitness::material_sides`). Empty for sheet geometry.
    pub face_material_sides: BTreeMap<PersistentEntityId, BTreeMap<PersistentEntityId, f64>>,
}

/// Whether the space between features bounding the solids `left` and `right` lies outside
/// every meshed region the features bound. The mesh fills solids only, and a face bounds the
/// solids on both of its sides (a face shared by two regions bounds both). Features of one
/// solid, or of solids that share a bounding region, face each other across material of that
/// region: a thin wall, or a thin layer of a region bonded between them. Features with no
/// bounded solid in common belong to bodies that meet only where an authored contact joins
/// them; elsewhere the space between them is either the exterior of both, which is never
/// meshed, or a third region, whose own bounding features measure its thickness. Sheet
/// geometry bounds no solid, so it keeps every gap.
fn gap_is_unmeshed_void(
    left: &BTreeSet<PersistentEntityId>,
    right: &BTreeSet<PersistentEntityId>,
) -> bool {
    !left.is_empty() && !right.is_empty() && left.is_disjoint(right)
}

#[derive(Clone, Debug, Default)]
pub(super) struct ContactProximityPairs {
    pub faces: BTreeSet<(PersistentEntityId, PersistentEntityId)>,
    pub vertices: BTreeSet<(PersistentEntityId, PersistentEntityId)>,
}

/// Gaps between nonincident edges. Each pair whose closest samples lie within the search radius
/// sizes both edges as a located source (see `runmat_meshing_size::metric::LocatedMetricSource`):
/// full strength at the narrowest sample, and at every other sample the size of that sample's
/// own separation. A gap that narrows at one place therefore refines the mesh there and grades
/// away from it, instead of sizing the whole edge to its narrowest point.
///
/// The size depends on what lies between the two edges:
/// - Edges with no face in common face each other across a gap, which gets `cells_across_gap`
///   cells across the separation when meshed material lies between them (see
///   `edge_gap_holds_material`). Edges across a void slot, an unmeshed cavity or the outside
///   are not a gap.
/// - Edges that bound a common face measure that face's width `w`. When their other faces face
///   each other (normals within `FACING_COSINE`, up to sign), the face spans a material
///   thickness: the side strip of a plate or a box, the end ring of a tube wall. The width is
///   then the thickness, and it gets `cells_across_gap` cells as before.
/// - Otherwise the face is a narrow face on thicker material: a chamfer, a narrow step, a
///   blend strip. Its own two edges already put one triangle across it, so its width needs no
///   cells of its own. What it does bound is the length of its elements along it: a triangle
///   that spans the face with length `h` along it has a circumradius of at least `h / 2` and
///   an edge of at most `w`, and so does every tetrahedron standing on it. Each edge is
///   therefore sized `rho * w` (`rho` the volume's maximum radius-edge ratio,
///   `narrow_face_aspect`), which keeps the face's own triangles at a radius-edge ratio of
///   about `rho / 2` and leaves the tetrahedra on them room inside the bound. A 0.25 mm chamfer
///   along a 35 mm fin edge then takes 3.5 mm elements, where two cells across its 0.35 mm
///   width took 0.18 mm elements and 200 segments per edge.
///
/// A pair whose gap a third edge splits into two narrower gaps is not emitted: those two pairs
/// already size it (see `blockers`). Without this, a field of repeated features pairs nearly
/// every edge with every other.
pub(super) fn derive_proximity_contributions(
    mut witnesses: Vec<EdgeWitness>,
    contact_pairs: &ContactProximityPairs,
    base_metric: MetricTensor3,
    search_radius_m: f64,
    cells_across_gap: u32,
    narrow_face_aspect: f64,
    control: &dyn GeometryEvaluationControl,
) -> Result<Vec<LocatedMetricSource>, SharedCurveError> {
    if !search_radius_m.is_finite() || search_radius_m <= 0.0 {
        return Err(SharedCurveError::invalid_request(
            "curve proximity radius",
            "must be finite and greater than zero",
        ));
    }
    if !narrow_face_aspect.is_finite() || narrow_face_aspect < 1.0 {
        return Err(SharedCurveError::invalid_request(
            "narrow face aspect",
            "the volume's maximum radius-edge ratio must be finite and at least one",
        ));
    }
    let base_length_m = base_metric
        .conservative_minimum_length_m()
        .map_err(|error| {
            SharedCurveError::invalid_request("proximity metric baseline", error.to_string())
        })?;
    for witness in &witnesses {
        if witness.points_m.is_empty()
            || witness
                .points_m
                .iter()
                .flatten()
                .any(|coordinate| !coordinate.is_finite())
        {
            return Err(SharedCurveError::new(
                SharedCurveErrorKind::GeometryEvaluation(
                    runmat_geometry_core::GeometryEvaluationErrorKind::InvalidResult,
                ),
                "curve proximity witnesses",
                "each exact edge must provide finite witness points",
            )
            .for_edge(&witness.edge_id));
        }
    }
    witnesses.sort_by(|left, right| {
        bounds(left).0[0]
            .total_cmp(&bounds(right).0[0])
            .then_with(|| left.edge_id.cmp(&right.edge_id))
    });
    let storage_error = |error: runmat_geometry_core::GeometryEvaluationError| {
        SharedCurveError::new(
            SharedCurveErrorKind::GeometryEvaluation(error.kind),
            "proximity metric inventory",
            error.reason,
        )
    };
    let overflow =
        || SharedCurveError::invalid_request("proximity metric inventory", "storage overflow");
    // The blocker grid holds every witness sample; each emitted source is charged as it is
    // pushed, so the pair count is bounded by the admitted allocation budget.
    let bytes = witnesses
        .iter()
        .map(|witness| witness.points_m.len())
        .sum::<usize>()
        .checked_mul(blockers::SAMPLE_BYTES)
        .and_then(|bytes| u64::try_from(bytes).ok())
        .ok_or_else(overflow)?;
    let mut storage = GeometryAllocationReservation::new(control, bytes).map_err(storage_error)?;
    let base = DirectionalMetricEnvelope::new(base_metric).map_err(|error| {
        SharedCurveError::invalid_request("proximity metric baseline", error.to_string())
    })?;
    let blockers = GapBlockers::new(&witnesses, search_radius_m);
    let mut located = Vec::new();
    for left_index in 0..witnesses.len() {
        let left = &witnesses[left_index];
        let left_bounds = bounds(left);
        for (right_index, right) in witnesses.iter().enumerate().skip(left_index + 1) {
            let right_bounds = bounds(right);
            if right_bounds.0[0] - left_bounds.1[0] > search_radius_m {
                break;
            }
            if !left.endpoint_ids.is_disjoint(&right.endpoint_ids)
                || bounds_distance(left_bounds, right_bounds) > search_radius_m
            {
                continue;
            }
            let source = if witnesses_are_contact(left, right, contact_pairs) {
                MetricSourceKind::Contact
            } else {
                MetricSourceKind::Proximity
            };
            if source == MetricSourceKind::Proximity
                && gap_is_unmeshed_void(&left.solid_ids, &right.solid_ids)
            {
                // Separate bodies across a void (or seated together, coincident): no meshed
                // gap to resolve, so neither body is refined by the other.
                continue;
            }
            let mut minimum = f64::INFINITY;
            let mut separation_direction = [0.0; 3];
            let mut closest = (0, 0);
            // Each sample's own separation from the other edge, to tell a gap that spans the
            // edge from one that closes only at an endpoint.
            let mut left_separations = vec![f64::INFINITY; left.points_m.len()];
            let mut right_separations = vec![f64::INFINITY; right.points_m.len()];
            for (left_sample, left_point) in left.points_m.iter().enumerate() {
                // The pair search is quadratic in the sample counts: probe responsiveness per
                // row so the work between checkpoints is one row, not one whole pair.
                control
                    .checkpoint()
                    .map_err(|error| geometry_error(&left.edge_id, error))?;
                for (right_sample, right_point) in right.points_m.iter().enumerate() {
                    control
                        .consume_search_work(1)
                        .map_err(|error| geometry_error(&left.edge_id, error))?;
                    let separation = distance(*left_point, *right_point);
                    left_separations[left_sample] = left_separations[left_sample].min(separation);
                    right_separations[right_sample] =
                        right_separations[right_sample].min(separation);
                    if separation < minimum {
                        minimum = separation;
                        closest = (left_sample, right_sample);
                        separation_direction =
                            std::array::from_fn(|axis| right_point[axis] - left_point[axis]);
                    }
                }
            }
            if minimum <= coincidence_tolerance_m(left, right) {
                // Authored contact edges that coincide have no gap to resolve. Two separately
                // evaluated coincident edges agree only to their geometric tolerance and
                // coordinate roundoff, so a separation inside that is coincidence, not a gap
                // to size for. Edges of separate bodies never reach here. Within one body (or
                // bodies sharing a region), coincident nonincident edges are a topology defect.
                if source == MetricSourceKind::Contact {
                    continue;
                }
                return Err(SharedCurveError::new(
                    SharedCurveErrorKind::GeometricMismatch,
                    "curve proximity",
                    "nonincident exact edge witnesses coincide",
                )
                .for_edge(&left.edge_id));
            }
            let narrow_face =
                source == MetricSourceKind::Proximity && is_narrow_face(left, right, closest);
            let metric = if narrow_face {
                if minimum * narrow_face_aspect >= base_length_m {
                    continue;
                }
                // Elements along the narrow face, at most `rho` times its width.
                MetricTensor3::isotropic_length_m(minimum * narrow_face_aspect).map_err(
                    |error| {
                        SharedCurveError::invalid_request("narrow face metric", error.to_string())
                            .for_edge(&left.edge_id)
                    },
                )?
            } else {
                if minimum >= search_radius_m {
                    continue;
                }
                if source == MetricSourceKind::Proximity
                    && !edge_gap_holds_material(left, right, closest, separation_direction)
                {
                    // A void slot, an unmeshed cavity or the outside lies between the edges:
                    // no meshed gap to resolve.
                    continue;
                }
                let size_m = minimum / f64::from(cells_across_gap);
                let mut envelope = base;
                envelope
                    .include(separation_direction, size_m)
                    .map_err(|error| {
                        SharedCurveError::invalid_request(
                            "directional proximity metric",
                            error.to_string(),
                        )
                        .for_edge(&left.edge_id)
                    })?;
                envelope.metric().map_err(|error| {
                    SharedCurveError::invalid_request(
                        "proximity metric envelope",
                        format!("{error} on {:?}", left.edge_id),
                    )
                })?
            };
            if source == MetricSourceKind::Proximity
                && blockers
                    .blocks(&witnesses, (left_index, right_index), closest, control)
                    .map_err(|error| geometry_error(&left.edge_id, error))?
            {
                // A third edge splits this gap into two narrower ones, which size it.
                continue;
            }
            for (index, separations) in [
                (left_index, &left_separations),
                (right_index, &right_separations),
            ] {
                let witness = &witnesses[index];
                let bytes = witness
                    .points_m
                    .len()
                    .checked_mul(std::mem::size_of::<LocatedMetricSample>())
                    .and_then(|bytes| bytes.checked_add(std::mem::size_of::<LocatedMetricSource>()))
                    .and_then(|bytes| u64::try_from(bytes).ok())
                    .ok_or_else(overflow)?;
                storage.grow(bytes).map_err(storage_error)?;
                located.push(LocatedMetricSource {
                    source,
                    entity_id: witness.edge_id.clone(),
                    metric,
                    samples: located_samples(&witness.points_m, separations, minimum),
                });
            }
        }
    }
    // The parent request performs the one authoritative canonical ordering.
    Ok(located)
}

/// Whether two edges are the two sides of a narrow face on thicker material: they bound a
/// common face, and none of their other faces face each other across it at the closest samples
/// (see `derive_proximity_contributions`). Edges without sampled normals keep the gap law.
///
/// Facing is judged on the side away from the material. Across a thickness strip the material
/// lies between the other two faces, so their outward normals point apart: the top and bottom
/// of a plate, the inner and outer walls of a tube. Across a step the two faces are parallel
/// but point the same way: the top of a 1 mm land and the plate top beside it. The strip
/// between them is a narrow face on the plate's full thickness, not a 1 mm layer. When the
/// strip's solids are unknown (sheet geometry) the normals are compared up to sign.
fn is_narrow_face(left: &EdgeWitness, right: &EdgeWitness, closest: (usize, usize)) -> bool {
    let shared = left
        .face_ids
        .intersection(&right.face_ids)
        .collect::<BTreeSet<_>>();
    if shared.is_empty() {
        return false;
    }
    let other_normals = |witness: &EdgeWitness, sample: usize| {
        witness
            .face_normals
            .iter()
            .filter(|(face, _)| !shared.contains(face))
            .filter_map(|(face, normals)| normals.get(sample).map(|normal| (face.clone(), *normal)))
            .collect::<Vec<_>>()
    };
    let left_normals = other_normals(left, closest.0);
    let right_normals = other_normals(right, closest.1);
    if left_normals.is_empty() || right_normals.is_empty() {
        return false;
    }
    let strip_solids = shared
        .iter()
        .flat_map(|face| {
            left.face_material_sides
                .get(*face)
                .into_iter()
                .chain(right.face_material_sides.get(*face))
                .flat_map(|sides| sides.keys())
        })
        .collect::<BTreeSet<_>>();
    let dot = |left: [f64; 3], right: [f64; 3]| {
        left[0] * right[0] + left[1] * right[1] + left[2] * right[2]
    };
    if strip_solids.is_empty() {
        return !left_normals.iter().any(|(_, left)| {
            right_normals
                .iter()
                .any(|(_, right)| dot(*left, *right).abs() >= FACING_COSINE)
        });
    }
    let outward = |witness: &EdgeWitness, face: &PersistentEntityId, solid, normal: [f64; 3]| {
        witness
            .face_material_sides
            .get(face)
            .and_then(|sides| sides.get(solid))
            .map(|side| normal.map(|component| side * component))
    };
    !strip_solids.into_iter().any(|solid| {
        left_normals.iter().any(|(left_face, left_normal)| {
            right_normals.iter().any(|(right_face, right_normal)| {
                match (
                    outward(left, left_face, solid, *left_normal),
                    outward(right, right_face, solid, *right_normal),
                ) {
                    (Some(left), Some(right)) => dot(left, right) <= -FACING_COSINE,
                    _ => false,
                }
            })
        })
    })
}

/// Located samples along a polyline with the gap measured at each sample: each sample's size is
/// its own gap as a multiple of the narrowest gap.
fn located_samples(points: &[[f64; 3]], gaps: &[f64], narrowest: f64) -> Vec<LocatedMetricSample> {
    points
        .iter()
        .zip(gaps)
        .map(|(point, gap)| LocatedMetricSample {
            point_m: *point,
            size_scale: (gap / narrowest).max(1.0),
        })
        .collect()
}

/// Boundary samples of one face, for measuring gaps between facing surfaces.
#[derive(Clone, Debug)]
pub(super) struct FaceWitness {
    pub face_id: PersistentEntityId,
    /// The largest geometric tolerance of the face's edges.
    pub tolerance_m: f64,
    pub vertex_ids: BTreeSet<PersistentEntityId>,
    /// Solids the face bounds (both sides of a shared face); empty for sheet geometry.
    pub solid_ids: BTreeSet<PersistentEntityId>,
    /// Per solid the face bounds, the sign that turns each sampled normal away from that solid,
    /// in a convention shared by every shell use. Empty for sheet geometry.
    pub material_sides: BTreeMap<PersistentEntityId, f64>,
    /// One polyline per bounding edge: world-space points where that edge lands on the face, in
    /// edge parameter order, with the unit surface normal there.
    pub boundaries: Vec<FaceBoundary>,
}

/// The samples of one bounding edge on a face.
#[derive(Clone, Debug)]
pub(super) struct FaceBoundary {
    pub edge_id: PersistentEntityId,
    pub samples: Vec<([f64; 3], [f64; 3])>,
}

impl FaceWitness {
    pub fn new(face_id: PersistentEntityId) -> Self {
        Self {
            face_id,
            tolerance_m: 0.0,
            vertex_ids: BTreeSet::new(),
            solid_ids: BTreeSet::new(),
            material_sides: BTreeMap::new(),
            boundaries: Vec::new(),
        }
    }
}

/// Two surfaces face each other across a gap when the separation between their boundaries lies
/// within this angle (about 25 degrees) of both surface normals, up to sign: the two sides of a
/// thin wall, the inner and outer surfaces of a tube, the two walls of a slot filled with a
/// meshed region. Surfaces meeting through a blend or a chamfer separate obliquely and are not
/// a gap.
const FACING_COSINE: f64 = 0.9;

/// Whether the segment from a sample on one face to the facing point on another runs through
/// meshed material, so that the pair bounds a gap the mesh must resolve. The mesh fills solids
/// only. For a solid both faces bound, the outward side of each face (its sampled normal turned
/// away from that solid) tells which way the solid lies: the segment starts inside the solid
/// when it leaves the first face against that face's outward side, and ends inside it when it
/// arrives at the second face along that face's outward side. Across a thin wall, a thin layer
/// or a tube wall the outward sides point apart and the segment crosses material. Across a void
/// slot, an unmeshed cavity or the outside the outward sides point at each other and the
/// segment crosses no material, so the pair is not a gap. Two faces whose sides point the same
/// way (the top of a beam and the top of a pad 73 um above it at a step) have another boundary
/// between them, and are not a gap either. Faces with no solid in common bound no common
/// material. Sheet geometry bounds no solid, so it keeps the facing test alone.
///
/// `direction` is the unit vector from the `left` sample to the `right` point.
fn gap_holds_material(
    left: &BTreeMap<PersistentEntityId, f64>,
    left_normal: &[f64; 3],
    right: &BTreeMap<PersistentEntityId, f64>,
    right_normal: &[f64; 3],
    direction: &[f64; 3],
) -> bool {
    if left.is_empty() || right.is_empty() {
        return true;
    }
    let left_along = dot3(left_normal, direction);
    let right_along = dot3(right_normal, direction);
    left.iter().any(|(solid, left_side)| {
        right.get(solid).is_some_and(|right_side| {
            left_side * left_along < 0.0 && right_side * right_along > 0.0
        })
    })
}

/// Outward directions within this cosine of tangent to a face count as running along it, so
/// sampled normals a few degrees off do not decide which side of an edge a direction leaves.
const TANGENT_COSINE: f64 = 0.05;

/// Whether `direction` leaves `solid` at sample `sample` of an edge: it points out through at
/// least one of the solid's faces at the edge and into none of them. A direction that points
/// into every face, or into some faces and out of others, is treated as entering the solid; the
/// edge witness carries no tangent to tell a convex edge from a reentrant one, so an oblique
/// direction keeps the gap. An edge without sampled normals for the solid never leaves it.
fn edge_direction_leaves(
    witness: &EdgeWitness,
    sample: usize,
    solid: &PersistentEntityId,
    direction: [f64; 3],
) -> bool {
    let mut outward = witness
        .face_normals
        .iter()
        .filter_map(|(face, normals)| {
            let side = witness.face_material_sides.get(face)?.get(solid)?;
            normals
                .get(sample)
                .map(|normal| side * dot3(normal, &direction))
        })
        .peekable();
    if outward.peek().is_none() {
        return false;
    }
    let (lowest, highest) = outward
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), along| {
            (low.min(along), high.max(along))
        });
    highest > TANGENT_COSINE && lowest >= -TANGENT_COSINE
}

/// Whether the segment between two edges' closest samples runs through meshed material, by the
/// rule of `gap_holds_material`: for some solid both edges bound, the segment leaves neither
/// edge out of that solid (see `edge_direction_leaves`). Edges of sheet geometry keep the gap.
fn edge_gap_holds_material(
    left: &EdgeWitness,
    right: &EdgeWitness,
    closest: (usize, usize),
    direction: [f64; 3],
) -> bool {
    if left.solid_ids.is_empty() || right.solid_ids.is_empty() {
        return true;
    }
    let length = dot3(&direction, &direction).sqrt();
    if length == 0.0 {
        return true;
    }
    let direction = direction.map(|component| component / length);
    let reverse = direction.map(|component| -component);
    left.solid_ids.intersection(&right.solid_ids).any(|solid| {
        !edge_direction_leaves(left, closest.0, solid, direction)
            && !edge_direction_leaves(right, closest.1, solid, reverse)
    })
}

fn dot3(left: &[f64; 3], right: &[f64; 3]) -> f64 {
    left[0] * right[0] + left[1] * right[1] + left[2] * right[2]
}

/// The size that resolves a gap `g` with `layers` layers of cells: `sqrt(2) * g / layers`.
///
/// The volume refines every cell with an edge longer than its size. A cell of a layer
/// `t = g / layers` thick spans the layer from a corner on one side to corners on the other,
/// and those corners lie up to one cell width apart along the faces. For cells about as wide as
/// the layer is thick, the longest such edge is `sqrt(2) * t`, so that is the size. Sized `t`,
/// every edge across the layer with any offset along the faces is too long, and the volume
/// splits the layer again: a 2 mm plate at one layer was meshed with 1.25 mm cells in about
/// two layers.
fn layer_edge_length(gap: f64, layers: u32) -> f64 {
    std::f64::consts::SQRT_2 * gap / f64::from(layers)
}

/// Gaps between facing surfaces: each pair of faces that share no vertex, with meshed material
/// between them (see `gap_holds_material`), and whose boundaries face each other across a separation `g` below the
/// search radius is resolved with `cells_across_gap` layers of cells across `g`, at the size
/// `layer_edge_length(g, cells_across_gap)`. The separation runs from
/// each boundary sample of one face to the closest point of the other face's boundary
/// polylines, so the two faces' edges need not be sampled at matching points: the top and
/// bottom faces of a thin layer meet its side faces along the same outline, and each sample on
/// one outline finds the point straight across on the other.
///
/// Where the gap is measured decides where it is sized. When every bounding edge of a face
/// faces another face across a gap (the two sides of a thin wall or layer, the inner and outer
/// surfaces of a tube, the walls of a meshed slot), the face lies across the gap everywhere, and
/// it receives that isotropic size over its whole area; the volume grades from there. When only some of its edges do (a beam whose underside passes 0.3 mm above a
/// hinge lug along one trim edge), the gap exists only along those edges, and each of them
/// receives the size of its own gap as an edge-local source: consumers grade it by distance from
/// the edge, as for any other edge-local sizing. Sizing the whole face there would refine an
/// 80 mm beam to the 0.3 mm of one corner.
///
/// Contact pairs, coincident faces, faces of separate bodies with no region in common, and faces
/// of one solid across a void slot or cavity (the space between them is unmeshed) have no gap to
/// resolve.
pub(super) fn derive_face_proximity_contributions(
    mut witnesses: Vec<FaceWitness>,
    contact_pairs: &ContactProximityPairs,
    search_radius_m: f64,
    cells_across_gap: u32,
    control: &dyn GeometryEvaluationControl,
) -> Result<(Vec<MetricContribution>, Vec<LocatedMetricSource>), SharedCurveError> {
    if !search_radius_m.is_finite() || search_radius_m <= 0.0 {
        return Err(SharedCurveError::invalid_request(
            "surface proximity radius",
            "must be finite and greater than zero",
        ));
    }
    witnesses.retain(|witness| {
        witness
            .boundaries
            .iter()
            .any(|boundary| !boundary.samples.is_empty())
    });
    let face_bounds = |witness: &FaceWitness| {
        let mut minimum = [f64::INFINITY; 3];
        let mut maximum = [f64::NEG_INFINITY; 3];
        for (point, _) in witness
            .boundaries
            .iter()
            .flat_map(|boundary| &boundary.samples)
        {
            for axis in 0..3 {
                minimum[axis] = minimum[axis].min(point[axis]);
                maximum[axis] = maximum[axis].max(point[axis]);
            }
        }
        (minimum, maximum)
    };
    witnesses.sort_by(|left, right| {
        face_bounds(left).0[0]
            .total_cmp(&face_bounds(right).0[0])
            .then_with(|| left.face_id.cmp(&right.face_id))
    });
    // Per face, per bounding edge, per sample: the narrowest gap that sample faces, or that a
    // sample of the other face finds on a segment the sample bounds.
    let mut gaps = witnesses
        .iter()
        .map(|witness| {
            witness
                .boundaries
                .iter()
                .map(|boundary| vec![f64::INFINITY; boundary.samples.len()])
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    for left_index in 0..witnesses.len() {
        let left = &witnesses[left_index];
        let left_bounds = face_bounds(left);
        for (right_index, right) in witnesses.iter().enumerate().skip(left_index + 1) {
            let right_bounds = face_bounds(right);
            if right_bounds.0[0] - left_bounds.1[0] > search_radius_m {
                break;
            }
            if !left.vertex_ids.is_disjoint(&right.vertex_ids)
                || gap_is_unmeshed_void(&left.solid_ids, &right.solid_ids)
                || bounds_distance(left_bounds, right_bounds) > search_radius_m
                || contact_pairs
                    .faces
                    .contains(&ordered_pair(left.face_id.clone(), right.face_id.clone()))
            {
                continue;
            }
            let tolerance = (left.tolerance_m + right.tolerance_m).max(
                64.0 * f64::EPSILON
                    * left_bounds
                        .0
                        .iter()
                        .chain(&left_bounds.1)
                        .chain(&right_bounds.0)
                        .chain(&right_bounds.1)
                        .fold(0.0_f64, |largest, value| largest.max(value.abs())),
            );
            let mut found = Vec::new();
            for (points, polylines, points_index, polylines_index) in [
                (left, right, left_index, right_index),
                (right, left, right_index, left_index),
            ] {
                for (point_boundary, boundary) in points.boundaries.iter().enumerate() {
                    for (point_sample, (point, point_normal)) in boundary.samples.iter().enumerate()
                    {
                        control.checkpoint().map_err(search_error)?;
                        let mut nearest = f64::INFINITY;
                        let mut nearest_boundary = 0;
                        let mut nearest_segment = 0;
                        for (other_boundary, other) in polylines.boundaries.iter().enumerate() {
                            let samples = &other.samples;
                            // A one-sample boundary is a point; otherwise consecutive samples.
                            for (segment, (start, end)) in samples
                                .iter()
                                .zip(samples.iter().skip(1))
                                .chain((samples.len() == 1).then(|| (&samples[0], &samples[0])))
                                .enumerate()
                            {
                                control.consume_search_work(1).map_err(search_error)?;
                                let (closest, closest_normal) =
                                    closest_boundary_point(*point, start, end);
                                let separation = distance(*point, closest);
                                if separation >= nearest || separation >= search_radius_m {
                                    continue;
                                }
                                if separation <= tolerance {
                                    // Touching faces (separate bodies seated together) have no
                                    // gap here; edge proximity reports coincidence defects within
                                    // one body.
                                    continue;
                                }
                                let direction: [f64; 3] = std::array::from_fn(|axis| {
                                    (closest[axis] - point[axis]) / separation
                                });
                                let facing = |normal: &[f64; 3]| {
                                    (0..3)
                                        .map(|axis| normal[axis] * direction[axis])
                                        .sum::<f64>()
                                        .abs()
                                        >= FACING_COSINE
                                };
                                if facing(point_normal)
                                    && facing(&closest_normal)
                                    && gap_holds_material(
                                        &points.material_sides,
                                        point_normal,
                                        &polylines.material_sides,
                                        &closest_normal,
                                        &direction,
                                    )
                                {
                                    nearest = separation;
                                    nearest_boundary = other_boundary;
                                    nearest_segment = segment;
                                }
                            }
                        }
                        if nearest.is_finite() {
                            found.push((points_index, point_boundary, point_sample, nearest));
                            // Both ends of the segment the closest point lies on.
                            let last = polylines.boundaries[nearest_boundary].samples.len() - 1;
                            for sample in [nearest_segment, (nearest_segment + 1).min(last)] {
                                found.push((polylines_index, nearest_boundary, sample, nearest));
                            }
                        }
                    }
                }
            }
            for (face, boundary, sample, gap) in found {
                let slot = &mut gaps[face][boundary][sample];
                *slot = slot.min(gap);
            }
        }
    }
    let mut contributions = Vec::new();
    let mut located = Vec::new();
    let size = |gap: f64| {
        MetricTensor3::isotropic_length_m(layer_edge_length(gap, cells_across_gap)).map_err(
            |error| {
                SharedCurveError::invalid_request("surface proximity metric", error.to_string())
            },
        )
    };
    for (witness, gaps) in witnesses.into_iter().zip(gaps) {
        let boundary_gaps = gaps
            .iter()
            .map(|samples| samples.iter().copied().fold(f64::INFINITY, f64::min))
            .collect::<Vec<_>>();
        let narrowest = boundary_gaps.iter().copied().fold(f64::INFINITY, f64::min);
        if !narrowest.is_finite() {
            continue;
        }
        let across_whole_face = witness
            .boundaries
            .iter()
            .zip(&boundary_gaps)
            .all(|(boundary, gap)| boundary.samples.is_empty() || gap.is_finite());
        if across_whole_face {
            contributions.push(MetricContribution {
                source: MetricSourceKind::Proximity,
                scope: MetricContributionScope::Entity {
                    entity_id: witness.face_id,
                },
                metric: size(narrowest)?,
            });
            continue;
        }
        for ((boundary, gap), sample_gaps) in
            witness.boundaries.into_iter().zip(boundary_gaps).zip(gaps)
        {
            if gap.is_finite() {
                // A sample that faces no gap within the search radius needs no more than the
                // radius resolves.
                let sample_gaps = sample_gaps
                    .into_iter()
                    .map(|gap| gap.min(search_radius_m.max(narrowest)))
                    .collect::<Vec<_>>();
                let points = boundary
                    .samples
                    .iter()
                    .map(|(point, _)| *point)
                    .collect::<Vec<_>>();
                located.push(LocatedMetricSource {
                    source: MetricSourceKind::Proximity,
                    entity_id: boundary.edge_id,
                    metric: size(gap)?,
                    samples: located_samples(&points, &sample_gaps, gap),
                });
            }
        }
    }
    Ok((contributions, located))
}

fn search_error(error: runmat_geometry_core::GeometryEvaluationError) -> SharedCurveError {
    SharedCurveError::new(
        SharedCurveErrorKind::GeometryEvaluation(error.kind),
        "surface proximity search",
        error.reason,
    )
}

/// The point of the boundary piece `start`-`end` closest to `point`, with the surface normal of
/// the nearer sample.
fn closest_boundary_point(
    point: [f64; 3],
    start: &([f64; 3], [f64; 3]),
    end: &([f64; 3], [f64; 3]),
) -> ([f64; 3], [f64; 3]) {
    let along: [f64; 3] = std::array::from_fn(|axis| end.0[axis] - start.0[axis]);
    let length_squared = (0..3).map(|axis| along[axis] * along[axis]).sum::<f64>();
    let fraction = if length_squared > 0.0 {
        ((0..3)
            .map(|axis| (point[axis] - start.0[axis]) * along[axis])
            .sum::<f64>()
            / length_squared)
            .clamp(0.0, 1.0)
    } else {
        0.0
    };
    (
        std::array::from_fn(|axis| start.0[axis] + fraction * along[axis]),
        if fraction <= 0.5 { start.1 } else { end.1 },
    )
}

/// Separations at or below this are one location: the edges' combined geometric tolerance,
/// and never less than the roundoff of their coordinates.
fn coincidence_tolerance_m(left: &EdgeWitness, right: &EdgeWitness) -> f64 {
    let magnitude = left
        .points_m
        .iter()
        .chain(&right.points_m)
        .flatten()
        .fold(0.0_f64, |largest, coordinate| largest.max(coordinate.abs()));
    (left.tolerance_m + right.tolerance_m).max(64.0 * f64::EPSILON * magnitude)
}

fn bounds(witness: &EdgeWitness) -> ([f64; 3], [f64; 3]) {
    let mut minimum = [f64::INFINITY; 3];
    let mut maximum = [f64::NEG_INFINITY; 3];
    for point in &witness.points_m {
        for axis in 0..3 {
            minimum[axis] = minimum[axis].min(point[axis]);
            maximum[axis] = maximum[axis].max(point[axis]);
        }
    }
    (minimum, maximum)
}

fn bounds_distance(left: ([f64; 3], [f64; 3]), right: ([f64; 3], [f64; 3])) -> f64 {
    (0..3)
        .map(|axis| {
            if left.1[axis] < right.0[axis] {
                right.0[axis] - left.1[axis]
            } else if right.1[axis] < left.0[axis] {
                left.0[axis] - right.1[axis]
            } else {
                0.0
            }
        })
        .map(|distance| distance * distance)
        .sum::<f64>()
        .sqrt()
}

fn witnesses_are_contact(
    left: &EdgeWitness,
    right: &EdgeWitness,
    contact_pairs: &ContactProximityPairs,
) -> bool {
    sets_have_pair(&left.face_ids, &right.face_ids, &contact_pairs.faces)
        || sets_have_pair(
            &left.endpoint_ids,
            &right.endpoint_ids,
            &contact_pairs.vertices,
        )
}

fn sets_have_pair(
    left: &BTreeSet<PersistentEntityId>,
    right: &BTreeSet<PersistentEntityId>,
    pairs: &BTreeSet<(PersistentEntityId, PersistentEntityId)>,
) -> bool {
    left.iter().any(|left| {
        right
            .iter()
            .any(|right| pairs.contains(&ordered_pair(left.clone(), right.clone())))
    })
}

pub(super) fn ordered_pair(
    left: PersistentEntityId,
    right: PersistentEntityId,
) -> (PersistentEntityId, PersistentEntityId) {
    if left <= right {
        (left, right)
    } else {
        (right, left)
    }
}

fn geometry_error(
    edge_id: &PersistentEntityId,
    error: runmat_geometry_core::GeometryEvaluationError,
) -> SharedCurveError {
    SharedCurveError::new(
        SharedCurveErrorKind::GeometryEvaluation(error.kind),
        "curve proximity search",
        error.reason,
    )
    .for_edge(edge_id)
}

fn distance(left: [f64; 3], right: [f64; 3]) -> f64 {
    left.into_iter()
        .zip(right)
        .map(|(left, right)| (left - right).powi(2))
        .sum::<f64>()
        .sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;
    use runmat_geometry_core::{GeometryEvaluationError, PersistentEntityKind};

    /// The default volume quality target's maximum radius-edge ratio.
    const TEN_RADIUS_EDGE: f64 = 10.0;

    /// The two long edges of a 0.25 mm chamfer (0.354 mm wide) along a 35 mm fin edge, at a
    /// 10 mm target. They bound the chamfer face, and their other faces (the fin's top and side)
    /// meet at a right angle, so the separation is the width of a narrow face on thick material:
    /// each edge is sized rho * w = 3.54 mm along its length, not w / 2 = 0.18 mm. When the
    /// other faces are parallel the strip spans a material thickness (the side of a plate) and
    /// keeps two cells across.
    #[test]
    fn a_narrow_face_sizes_its_edges_along_it_from_its_width() {
        let width = 0.25e-3 * std::f64::consts::SQRT_2;
        let chamfer = id(PersistentEntityKind::Face, 30);
        let top = id(PersistentEntityKind::Face, 32);
        let side = id(PersistentEntityKind::Face, 33);
        let mut left = witness(1, 0.0);
        let mut right = witness(2, width);
        for (edge, x, other, normal) in [
            (&mut left, 0.0, &top, [0.0, 0.0, 1.0]),
            (&mut right, width, &side, [1.0, 0.0, 0.0]),
        ] {
            edge.points_m = (0..9).map(|i| [x, i as f64 * 35.0e-3 / 8.0, 0.0]).collect();
            edge.face_ids.insert(chamfer.clone());
            edge.face_ids.insert(other.clone());
            edge.face_normals
                .insert(chamfer.clone(), vec![[-0.7, 0.0, 0.7]; 9]);
            edge.face_normals.insert(other.clone(), vec![normal; 9]);
        }
        let size = |left: EdgeWitness, right: EdgeWitness| {
            derive_proximity_contributions(
                vec![left, right],
                &ContactProximityPairs::default(),
                MetricTensor3::isotropic_length_m(10.0e-3).unwrap(),
                20.0e-3,
                2,
                TEN_RADIUS_EDGE,
                &Control,
            )
            .unwrap()
        };
        let located = size(left.clone(), right.clone());
        assert_eq!(located.len(), 2);
        let expected = MetricTensor3::isotropic_length_m(width * TEN_RADIUS_EDGE).unwrap();
        assert!(located.iter().all(|source| source.metric == expected));
        assert!(located
            .iter()
            .flat_map(|source| &source.samples)
            .all(|sample| (sample.size_scale - 1.0).abs() < 1.0e-12));

        // The side strip of a plate as thick as the chamfer is wide: the strip's edges bound the
        // plate's two faces, which face each other, so the width is a thickness with
        // cells_across_gap cells across it.
        let mut strip = right.clone();
        strip
            .face_normals
            .insert(side.clone(), vec![[0.0, 0.0, -1.0]; 9]);
        let thickness = size(left.clone(), strip);
        assert_eq!(thickness.len(), 2);
        let across = thickness[0].metric.xx;
        assert!((across - 1.0 / (0.5 * width).powi(2)).abs() < 1.0e-9 * across);

        // The same separation between edges of different faces is a gap across which the mesh
        // puts cells_across_gap cells.
        let mut apart = right.clone();
        apart.face_ids = BTreeSet::from([id(PersistentEntityKind::Face, 31)]);
        let gap = size(left.clone(), apart);
        assert_eq!(gap.len(), 2);
        let across = gap[0].metric.xx;
        assert!((across - 1.0 / (0.5 * width).powi(2)).abs() < 1.0e-9 * across);

        // A face at least base / rho wide needs nothing finer than the base size along it.
        let mut wide = right;
        wide.points_m.iter_mut().for_each(|point| point[0] = 1.2e-3);
        assert!(size(left, wide).is_empty());
    }

    /// A 1 mm land standing on an 8 mm plate, and a 1 mm plate. Both side strips are 1 mm
    /// wide and both strips' other faces are horizontal. On the land, the land top and the
    /// plate top beside it point the same way, away from the plate: the strip is a step on the
    /// plate's full thickness, a narrow face sized rho * w along it. On the thin plate, the top
    /// and bottom point apart across the material: the strip is a thickness with
    /// cells_across_gap cells across. The sampled normals are evaluator normals, so a reversed
    /// face use carries the opposite sign; the material side, not the raw sign, decides.
    #[test]
    fn a_step_is_a_narrow_face_and_a_thin_plate_side_is_a_thickness() {
        let width = 1.0e-3;
        let plate = id(PersistentEntityKind::Solid, 40);
        let strip = id(PersistentEntityKind::Face, 41);
        let upper = id(PersistentEntityKind::Face, 42);
        let lower = id(PersistentEntityKind::Face, 43);
        let edge = |seed: u8, z: f64, other: &PersistentEntityId, raw: [f64; 3], side: f64| {
            let mut edge = witness(seed, 0.0);
            edge.points_m = (0..9).map(|i| [0.0, i as f64 * 0.5 / 8.0, z]).collect();
            edge.face_ids = BTreeSet::from([strip.clone(), other.clone()]);
            edge.solid_ids = BTreeSet::from([plate.clone()]);
            edge.face_normals
                .insert(strip.clone(), vec![[1.0, 0.0, 0.0]; 9]);
            edge.face_normals.insert(other.clone(), vec![raw; 9]);
            edge.face_material_sides
                .insert(strip.clone(), BTreeMap::from([(plate.clone(), 1.0)]));
            edge.face_material_sides
                .insert(other.clone(), BTreeMap::from([(plate.clone(), side)]));
            edge
        };
        let size = |left: EdgeWitness, right: EdgeWitness| {
            derive_proximity_contributions(
                vec![left, right],
                &ContactProximityPairs::default(),
                MetricTensor3::isotropic_length_m(12.0e-3).unwrap(),
                24.0e-3,
                2,
                TEN_RADIUS_EDGE,
                &Control,
            )
            .unwrap()
        };
        // Land top evaluated with its normal reversed (use reversed): outward is still +z.
        let step = size(
            edge(1, -3.0e-3, &upper, [0.0, 0.0, -1.0], -1.0),
            edge(2, -4.0e-3, &lower, [0.0, 0.0, 1.0], 1.0),
        );
        let along = MetricTensor3::isotropic_length_m(width * TEN_RADIUS_EDGE).unwrap();
        assert_eq!(step.len(), 2);
        assert!(step.iter().all(|source| source.metric == along));

        // Plate bottom evaluated as +z on a reversed use: outward is -z, opposite the top.
        let thickness = size(
            edge(1, -3.0e-3, &upper, [0.0, 0.0, 1.0], 1.0),
            edge(2, -4.0e-3, &lower, [0.0, 0.0, 1.0], -1.0),
        );
        assert_eq!(thickness.len(), 2);
        // Two cells across the thickness, along the separation (z).
        let across = thickness[0].metric.zz;
        assert!((across - 1.0 / (0.5 * width).powi(2)).abs() < 1.0e-9 * across);
    }

    fn face(seed: u8, vertices: &[u8], samples: Vec<([f64; 3], [f64; 3])>) -> FaceWitness {
        let mut witness = FaceWitness::new(id(PersistentEntityKind::Face, seed));
        witness.vertex_ids = vertices
            .iter()
            .map(|vertex| id(PersistentEntityKind::Vertex, *vertex))
            .collect();
        // Each sample its own boundary: the original pointwise witnesses.
        witness.boundaries = samples
            .into_iter()
            .enumerate()
            .map(|(index, sample)| FaceBoundary {
                edge_id: edge_id(seed, index),
                samples: vec![sample],
            })
            .collect();
        witness
    }

    #[test]
    fn facing_surfaces_of_a_thin_wall_get_cells_across_the_gap() {
        let grid = |z: f64, normal: [f64; 3]| {
            (0..5)
                .flat_map(|i| (0..5).map(move |j| ([i as f64 * 0.25, j as f64 * 0.25, z], normal)))
                .collect::<Vec<_>>()
        };
        let top = face(1, &[1, 2, 3, 4], grid(0.02, [0.0, 0.0, 1.0]));
        let bottom = face(2, &[5, 6, 7, 8], grid(0.0, [0.0, 0.0, -1.0]));
        // A side face meets the top through a 45 degree blend: oblique, so no gap.
        let blended = face(
            3,
            &[9, 10],
            (0..5)
                .map(|j| ([1.03, j as f64 * 0.25, -0.01], [1.0, 0.0, 0.0]))
                .collect(),
        );
        // A face sharing a vertex with the bottom is adjacent, never a gap.
        let adjacent = face(4, &[5, 11], grid(-0.01, [0.0, 0.0, 1.0]));
        let contributions = derive_face_proximity_contributions(
            vec![top, bottom, blended, adjacent],
            &ContactProximityPairs::default(),
            0.3,
            4,
            &Control,
        )
        .unwrap()
        .0;
        let sized = contributions
            .iter()
            .map(|contribution| match &contribution.scope {
                MetricContributionScope::Entity { entity_id } => {
                    (entity_id.clone(), contribution.metric)
                }
                other => panic!("unexpected scope {other:?}"),
            })
            .collect::<std::collections::BTreeMap<_, _>>();
        let expected = MetricTensor3::isotropic_length_m(layer_edge_length(0.02, 4)).unwrap();
        assert_eq!(
            sized.get(&id(PersistentEntityKind::Face, 1)),
            Some(&expected)
        );
        assert_eq!(
            sized.get(&id(PersistentEntityKind::Face, 2)),
            Some(&expected)
        );
        // The adjacent face faces the top across 0.03 (no shared vertex), so it is a gap.
        let adjacent_size = MetricTensor3::isotropic_length_m(layer_edge_length(0.03, 4)).unwrap();
        assert_eq!(
            sized.get(&id(PersistentEntityKind::Face, 4)),
            Some(&adjacent_size)
        );
        assert!(!sized.contains_key(&id(PersistentEntityKind::Face, 3)));
        assert!(contributions
            .iter()
            .all(|contribution| contribution.source == MetricSourceKind::Proximity));
    }

    /// A 3 mm layer (a thermal interface pad): its top face's outline is sampled at other
    /// points than its bottom face's, and no sample pair lies within the facing cone. Each top
    /// sample finds the bottom outline straight below it, so both faces get the layer thickness
    /// as their size; a face beside the layer and inclined to it does not.
    #[test]
    fn thin_layer_faces_with_unmatched_outline_samples_face_each_other() {
        let outline = |face: u8, z: f64, xs: &[f64], normal: [f64; 3]| {
            vec![FaceBoundary {
                edge_id: edge_id(face, 0),
                samples: xs.iter().map(|x| ([*x, 0.0, z], normal)).collect(),
            }]
        };
        let mut top = face(1, &[1, 2], Vec::new());
        top.boundaries = outline(1, 0.003, &[0.03, 0.04, 0.05], [0.0, 0.0, 1.0]);
        let mut bottom = face(2, &[3, 4], Vec::new());
        bottom.boundaries = outline(2, 0.0, &[-0.1, 0.0, 0.1, 0.2], [0.0, 0.0, -1.0]);
        let mut inclined = face(3, &[5, 6], Vec::new());
        inclined.boundaries = outline(3, 0.006, &[0.3, 0.31], [0.0, 0.6, 0.8]);
        let layer = BTreeSet::from([id(PersistentEntityKind::Solid, 30)]);
        for witness in [&mut top, &mut bottom, &mut inclined] {
            witness.solid_ids = layer.clone();
        }
        let contributions = derive_face_proximity_contributions(
            vec![top, bottom, inclined],
            &ContactProximityPairs::default(),
            0.016,
            1,
            &Control,
        )
        .unwrap()
        .0;
        let expected = MetricTensor3::isotropic_length_m(layer_edge_length(0.003, 1)).unwrap();
        let sized = contributions
            .iter()
            .map(|contribution| match &contribution.scope {
                MetricContributionScope::Entity { entity_id } => {
                    (entity_id.clone(), contribution.metric)
                }
                other => panic!("unexpected scope {other:?}"),
            })
            .collect::<std::collections::BTreeMap<_, _>>();
        assert_eq!(sized.len(), 2);
        for seed in [1, 2] {
            let metric = sized[&id(PersistentEntityKind::Face, seed)];
            for (left, right) in [
                (metric.xx, expected.xx),
                (metric.yy, expected.yy),
                (metric.zz, expected.zz),
            ] {
                assert!((left / right - 1.0).abs() < 1e-9);
            }
        }
    }

    /// The drone arm's beam top meets its pad 73 um below the pad's top face. Both faces' solid
    /// lies below them, so their sides point the same way: the 73 um is a step, not a layer, and
    /// neither face is sized from it. A thin layer whose bottom face is parameterized with its
    /// normal up (the side sign turns it down) still gets one layer across.
    #[test]
    fn faces_whose_sides_point_the_same_way_across_a_step_are_not_a_gap() {
        let outline = |face: u8, z: f64, xs: &[f64], normal: [f64; 3]| {
            vec![FaceBoundary {
                edge_id: edge_id(face, 0),
                samples: xs.iter().map(|x| ([*x, 0.0, z], normal)).collect(),
            }]
        };
        let solid = BTreeSet::from([id(PersistentEntityKind::Solid, 30)]);
        let arm = id(PersistentEntityKind::Solid, 30);
        let pod = id(PersistentEntityKind::Solid, 31);
        let sized_with = |upper_sides: BTreeMap<PersistentEntityId, f64>,
                          lower_normal: [f64; 3],
                          lower_side: f64| {
            let mut upper = face(1, &[1, 2], Vec::new());
            upper.boundaries = outline(1, 73.0e-6, &[0.0, 0.004, 0.008], [0.0, 0.0, 1.0]);
            upper.solid_ids = upper_sides.keys().cloned().collect();
            upper.material_sides = upper_sides;
            let mut lower = face(2, &[3, 4], Vec::new());
            lower.boundaries = outline(2, 0.0, &[-0.08, 0.0, 0.008], lower_normal);
            lower.material_sides = BTreeMap::from([(arm.clone(), lower_side)]);
            lower.solid_ids = solid.clone();
            let (whole, located) = derive_face_proximity_contributions(
                vec![upper, lower],
                &ContactProximityPairs::default(),
                0.016,
                1,
                &Control,
            )
            .unwrap();
            assert!(located.is_empty());
            whole
        };
        let sized = |lower_normal: [f64; 3], lower_side: f64| {
            sized_with(
                BTreeMap::from([(arm.clone(), 1.0)]),
                lower_normal,
                lower_side,
            )
        };
        // Step: both sides up.
        assert!(sized([0.0, 0.0, 1.0], 1.0).is_empty());
        // The pad's top is the interface the motor pod sits on: away from the arm it points up,
        // away from the pod down. Against the beam (an arm face) only the arm's side counts.
        let interface = BTreeMap::from([(arm.clone(), 1.0), (pod.clone(), -1.0)]);
        assert!(sized_with(interface, [0.0, 0.0, 1.0], 1.0).is_empty());
        assert!(sized([0.0, 0.0, -1.0], -1.0).is_empty());
        // Layer: the lower face's side points down, whichever way its parameterization runs.
        let layer = MetricTensor3::isotropic_length_m(layer_edge_length(73.0e-6, 1)).unwrap();
        for (normal, side) in [([0.0, 0.0, -1.0], 1.0), ([0.0, 0.0, 1.0], -1.0)] {
            let contributions = sized(normal, side);
            assert_eq!(contributions.len(), 2);
            assert!(contributions
                .iter()
                .all(|contribution| contribution.metric == layer));
        }
    }

    /// A face lies 0.3 mm from another along one trim edge only, with a 0.3 mm layer of the
    /// solid between them there, and its other edges face nothing. The second face's only edge
    /// faces the first, so that face lies across the gap and is sized as a whole; the first is
    /// sized only from the trim edge that faces it, graded from there by its consumers. The same
    /// faces across 0.3 mm of void (a beam's underside above a hinge lug of the same body) bound
    /// no material and are not sized.
    #[test]
    fn a_gap_along_some_edges_of_a_face_sizes_those_edges() {
        let derive = |side: f64| {
            let arm = BTreeMap::from([(id(PersistentEntityKind::Solid, 30), side)]);
            let line =
                |face: u8, index: usize, z: f64, xs: &[f64], normal: [f64; 3]| FaceBoundary {
                    edge_id: edge_id(face, index),
                    samples: xs.iter().map(|x| ([*x, 0.0, z], normal)).collect(),
                };
            let mut beam = face(1, &[1, 2, 3], Vec::new());
            beam.boundaries = vec![
                line(1, 0, 0.0003, &[0.0, 0.002, 0.004], [0.0, 0.0, -1.0]),
                line(1, 1, 0.0003, &[0.05, 0.06], [0.0, 0.0, -1.0]),
            ];
            beam.material_sides = arm.clone();
            let mut lug = face(2, &[4, 5], Vec::new());
            lug.boundaries = vec![line(2, 0, 0.0, &[0.0, 0.002, 0.004], [0.0, 0.0, 1.0])];
            lug.material_sides = arm;
            for witness in [&mut beam, &mut lug] {
                witness.solid_ids = BTreeSet::from([id(PersistentEntityKind::Solid, 30)]);
            }
            derive_face_proximity_contributions(
                vec![beam, lug],
                &ContactProximityPairs::default(),
                0.016,
                1,
                &Control,
            )
            .unwrap()
        };
        let (void_whole, void_located) = derive(1.0);
        assert!(void_whole.is_empty() && void_located.is_empty());
        let (whole, located) = derive(-1.0);
        let size = MetricTensor3::isotropic_length_m(layer_edge_length(0.0003, 1)).unwrap();
        assert_eq!(whole.len(), 1);
        assert_eq!(whole[0].metric, size);
        assert_eq!(
            whole[0].scope,
            MetricContributionScope::Entity {
                entity_id: id(PersistentEntityKind::Face, 2)
            }
        );
        // The trim edge carries the gap where it is, sample by sample.
        assert_eq!(located.len(), 1);
        assert_eq!(located[0].entity_id, edge_id(1, 0));
        assert_eq!(located[0].metric, size);
        assert!(located[0]
            .samples
            .iter()
            .all(|sample| sample.size_scale == 1.0));
    }

    #[test]
    fn unrequested_cells_across_a_face_gap_are_one_layer() {
        let request = runmat_meshing_core::MetricFieldRequest {
            wall_layers: Vec::new(),
            combination: runmat_meshing_core::MetricCombinationRule::MostRestrictiveIntersection,
            global_metric: MetricTensor3::isotropic_length_m(0.008).unwrap(),
            maximum_grading_ratio: 1.3,
            contributions: Vec::new(),
            entity_supports: Vec::new(),
            located_sources: Vec::new(),
            cells_across_gap: None,
        };
        assert_eq!(request.resolved_cells_across_face_gap(), 1);
        assert_eq!(request.resolved_cells_across_gap(), 2);
        let requested = runmat_meshing_core::MetricFieldRequest {
            cells_across_gap: Some(3),
            ..request
        };
        assert_eq!(requested.resolved_cells_across_face_gap(), 3);
    }

    /// One layer across a 2 mm plate: the plate's faces take 2.83 mm, the diagonal of a cell
    /// 2 mm thick and 2 mm wide, so a single layer of cells about as wide as the plate is thick
    /// meets the size. Sized 2 mm, the volume split the plate into about two layers of 1.25 mm
    /// cells.
    #[test]
    fn one_layer_across_a_face_gap_admits_cells_as_wide_as_the_gap() {
        let size = layer_edge_length(0.002, 1);
        assert!((size - (0.002_f64.powi(2) * 2.0).sqrt()).abs() < 1e-15);
        // n layers: the same cell on a layer of gap / n.
        assert!((layer_edge_length(0.003, 3) - 0.001 * std::f64::consts::SQRT_2).abs() < 1e-15);
    }

    #[test]
    fn requested_cells_across_gap_divide_the_gap_into_that_many_layers() {
        let densest = |cells| {
            let contributions = derive_proximity_contributions(
                vec![witness(1, 0.0), witness(2, 0.2)],
                &ContactProximityPairs::default(),
                MetricTensor3::isotropic_length_m(1.0).unwrap(),
                1.0,
                cells,
                TEN_RADIUS_EDGE,
                &Control,
            )
            .unwrap();
            let metric = contributions[0].metric;
            metric.xx.max(metric.yy).max(metric.zz)
        };
        // The directional size across the gap is gap / cells: density scales with cells squared.
        let two = densest(2);
        let five = densest(5);
        assert!((two - 1.0 / (0.1 * 0.1)).abs() < 1.0e-9 * two);
        assert!((five - 1.0 / (0.04 * 0.04)).abs() < 1.0e-9 * five);
    }

    #[test]
    fn sweep_emits_canonical_nearby_constraints_and_skips_far_edges() {
        let mut witnesses = vec![witness(3, 5.0), witness(1, 0.0), witness(2, 0.2)];
        witnesses[0].points_m.push([6.0, 0.0, 0.0]);
        let contributions = derive_proximity_contributions(
            witnesses,
            &ContactProximityPairs::default(),
            MetricTensor3::isotropic_length_m(1.0).unwrap(),
            1.0,
            2,
            TEN_RADIUS_EDGE,
            &Control,
        )
        .unwrap();
        assert_eq!(contributions.len(), 2);
        assert!(contributions
            .iter()
            .all(|contribution| contribution.source == MetricSourceKind::Proximity));
        assert!(contributions[0].entity_id != contributions[1].entity_id);
    }

    #[test]
    fn sweep_preserves_typed_search_budget_failure() {
        let error = derive_proximity_contributions(
            vec![witness(1, 0.0), witness(2, 0.2)],
            &ContactProximityPairs::default(),
            MetricTensor3::isotropic_length_m(1.0).unwrap(),
            1.0,
            2,
            TEN_RADIUS_EDGE,
            &ExhaustedControl,
        )
        .unwrap_err();
        assert_eq!(
            error.kind,
            SharedCurveErrorKind::GeometryEvaluation(
                runmat_geometry_core::GeometryEvaluationErrorKind::SearchWorkBudgetExceeded
            )
        );
    }

    /// Densely sampled curves (rolling-ball fillets) make one edge pair's search quadratic in
    /// its samples. The sweep probes responsiveness per row, so the work between checkpoints is
    /// bounded by one row, not by a whole pair.
    #[test]
    fn dense_pair_search_checkpoints_every_row() {
        let mut left = witness(1, 0.0);
        let mut right = witness(2, 0.2);
        left.points_m = (0..400).map(|i| [0.0, i as f64 * 1.0e-3, 0.0]).collect();
        right.points_m = (0..400).map(|i| [0.2, i as f64 * 1.0e-3, 0.0]).collect();
        let control = RowControl::default();
        derive_proximity_contributions(
            vec![left, right],
            &ContactProximityPairs::default(),
            MetricTensor3::isotropic_length_m(1.0).unwrap(),
            1.0,
            2,
            TEN_RADIUS_EDGE,
            &control,
        )
        .unwrap();
        let load = |value: &AtomicU64| value.load(Ordering::Relaxed);
        assert_eq!(load(&control.total), 400 * 400);
        assert!(
            load(&control.worst) <= 400,
            "work between checkpoints {}",
            load(&control.worst)
        );
    }

    use std::sync::atomic::{AtomicU64, Ordering};

    #[derive(Default)]
    struct RowControl {
        since: AtomicU64,
        worst: AtomicU64,
        total: AtomicU64,
    }

    impl GeometryEvaluationControl for RowControl {
        fn checkpoint(&self) -> Result<(), GeometryEvaluationError> {
            self.since.store(0, Ordering::Relaxed);
            Ok(())
        }
        fn consume_iterations(&self, _count: u64) -> Result<(), GeometryEvaluationError> {
            Ok(())
        }
        fn consume_search_work(&self, count: u64) -> Result<(), GeometryEvaluationError> {
            let since = self.since.fetch_add(count, Ordering::Relaxed) + count;
            self.total.fetch_add(count, Ordering::Relaxed);
            self.worst.fetch_max(since, Ordering::Relaxed);
            Ok(())
        }
        fn consume_allocation_bytes(&self, _count: u64) -> Result<(), GeometryEvaluationError> {
            Ok(())
        }
    }

    #[test]
    fn coincident_edges_of_separate_bodies_are_contact_and_of_one_body_a_defect() {
        let mut left = witness(1, 0.0);
        let mut right = witness(2, 0.0);
        left.solid_ids.insert(id(PersistentEntityKind::Solid, 21));
        right.solid_ids.insert(id(PersistentEntityKind::Solid, 22));
        let derive = |left: EdgeWitness, right: EdgeWitness| {
            derive_proximity_contributions(
                vec![left, right],
                &ContactProximityPairs::default(),
                MetricTensor3::isotropic_length_m(1.0).unwrap(),
                1.0,
                2,
                TEN_RADIUS_EDGE,
                &Control,
            )
        };
        // A part seated against another (the speaker cone in the air's recess): no gap.
        assert!(derive(left.clone(), right.clone()).unwrap().is_empty());
        // Separately evaluated coincident edges differ by coordinate roundoff, or by up to
        // their geometric tolerance; neither is a gap that sizes the mesh.
        let mut offset = right.clone();
        offset.points_m = vec![[0.08, 0.0, 9.0e-18]];
        let mut seated = left.clone();
        seated.points_m = vec![[0.08, 0.0, 0.0]];
        assert!(derive(seated.clone(), offset.clone()).unwrap().is_empty());
        offset.points_m = vec![[0.08, 0.0, 1.5e-7]];
        seated.tolerance_m = 1.0e-7;
        offset.tolerance_m = 1.0e-7;
        assert!(derive(seated.clone(), offset.clone()).unwrap().is_empty());
        // A gap beyond the tolerance between separate bodies is unmeshed void: no sizing.
        offset.points_m = vec![[0.08, 0.0, 1.0e-3]];
        assert!(derive(seated, offset).unwrap().is_empty());
        right.solid_ids = left.solid_ids.clone();
        assert!(derive(left, right).is_err());
    }

    #[test]
    fn authored_face_pair_emits_contact_constraints() {
        let mut left = witness(1, 0.0);
        let mut right = witness(2, 0.2);
        let left_face = id(PersistentEntityKind::Face, 11);
        let right_face = id(PersistentEntityKind::Face, 12);
        left.face_ids.insert(left_face.clone());
        right.face_ids.insert(right_face.clone());

        let contributions = derive_proximity_contributions(
            vec![left, right],
            &ContactProximityPairs {
                faces: BTreeSet::from([ordered_pair(left_face, right_face)]),
                vertices: BTreeSet::new(),
            },
            MetricTensor3::isotropic_length_m(1.0).unwrap(),
            1.0,
            2,
            TEN_RADIUS_EDGE,
            &Control,
        )
        .unwrap();

        assert_eq!(contributions.len(), 2);
        assert!(contributions
            .iter()
            .all(|contribution| contribution.source == MetricSourceKind::Contact));
    }

    #[test]
    fn authored_contact_boundary_vertices_allow_edges_that_only_meet_at_a_corner() {
        let mut left = witness(1, 0.0);
        let mut right = witness(2, 0.0);
        let left_vertex = left.endpoint_ids.iter().next().unwrap().clone();
        let right_vertex = right.endpoint_ids.iter().next().unwrap().clone();
        left.face_ids.insert(id(PersistentEntityKind::Face, 21));
        right.face_ids.insert(id(PersistentEntityKind::Face, 22));

        let contributions = derive_proximity_contributions(
            vec![left, right],
            &ContactProximityPairs {
                faces: BTreeSet::new(),
                vertices: BTreeSet::from([ordered_pair(left_vertex, right_vertex)]),
            },
            MetricTensor3::isotropic_length_m(1.0).unwrap(),
            1.0,
            2,
            TEN_RADIUS_EDGE,
            &Control,
        )
        .unwrap();

        assert!(contributions.is_empty());
    }

    // witness: FEA-SHARED-RESOURCES-001/bounded_local_search @
    //   shared_infrastructure/canonical_mixed_topology/numerical_kernel;
    //   boundary: Three translated/rotated long-edge pairs retain half-separation resolution across a
    //   thin gap while preserving the long direction at the global baseline. Original contact and
    //   search-control cases remain separate. Sampled witnesses are not a closest-distance certificate
    //   or general local spatial-support qualification.
    #[test]
    fn thin_extrusion_gap_resolution_preserves_long_direction_under_rotation_and_translation() {
        for (long, gap) in [
            ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
            ([0.6, 0.8, 0.0], [-0.8, 0.6, 0.0]),
            ([0.0, 0.0, 1.0], [0.6, 0.8, 0.0]),
        ] {
            let separation = 0.0003535533905932738;
            let base = MetricTensor3::isotropic_length_m(0.01).unwrap();
            let mut left = witness(1, 0.0);
            let mut right = witness(2, 0.0);
            left.points_m = [0.0, 0.0175, 0.035]
                .map(|distance| {
                    std::array::from_fn(|axis| [2.0, -3.0, 4.0][axis] + distance * long[axis])
                })
                .to_vec();
            right.points_m = left
                .points_m
                .iter()
                .map(|point| std::array::from_fn(|axis| point[axis] + separation * gap[axis]))
                .collect();
            let contributions = derive_proximity_contributions(
                vec![left, right],
                &ContactProximityPairs::default(),
                base,
                0.02,
                2,
                TEN_RADIUS_EDGE,
                &Control,
            )
            .unwrap();
            assert_eq!(contributions.len(), 2);
            let density = |metric: MetricTensor3, v: [f64; 3]| {
                let [x, y, z] = v;
                metric.xx * x * x
                    + metric.yy * y * y
                    + metric.zz * z * z
                    + 2.0 * (metric.xy * x * y + metric.xz * x * z + metric.yz * y * z)
            };
            for contribution in contributions {
                assert!((density(contribution.metric, long) / base.xx - 1.0).abs() < 1e-10);
                assert!(
                    (density(contribution.metric, gap) * (separation * 0.5).powi(2) - 1.0).abs()
                        < 1e-8
                );
            }
        }
    }

    fn solids(seeds: &[u8]) -> BTreeSet<PersistentEntityId> {
        seeds
            .iter()
            .map(|seed| id(PersistentEntityKind::Solid, *seed))
            .collect()
    }

    /// A box's facing edge and face witnesses across `gap` in z: an edge and a face on the
    /// bottom of the upper box (z = gap, outward normal -z) and on the top of the lower box
    /// (z = 0, outward normal +z), each bounding the given solids.
    fn facing_pair(gap: f64, lower: &[u8], upper: &[u8]) -> (Vec<EdgeWitness>, Vec<FaceWitness>) {
        let line = |z: f64| {
            (0..5)
                .map(|i| [i as f64 * 0.025, 0.0, z])
                .collect::<Vec<_>>()
        };
        let grid = |z: f64, normal: [f64; 3]| {
            (0..5)
                .flat_map(|i| {
                    (0..5).map(move |j| ([i as f64 * 0.025, j as f64 * 0.025, z], normal))
                })
                .collect::<Vec<_>>()
        };
        let mut low_edge = witness(1, 0.0);
        low_edge.points_m = line(0.0);
        low_edge.solid_ids = solids(lower);
        let mut high_edge = witness(2, 0.0);
        high_edge.points_m = line(gap);
        high_edge.solid_ids = solids(upper);
        let mut low_face = face(1, &[1, 3], grid(0.0, [0.0, 0.0, 1.0]));
        low_face.solid_ids = solids(lower);
        let mut high_face = face(2, &[2, 4], grid(gap, [0.0, 0.0, -1.0]));
        high_face.solid_ids = solids(upper);
        (vec![low_edge, high_edge], vec![low_face, high_face])
    }

    /// Every proximity tensor of the pair: edge gaps (located) and face gaps (whole or located).
    fn proximity_sizing(
        (edges, faces): (Vec<EdgeWitness>, Vec<FaceWitness>),
    ) -> Vec<MetricTensor3> {
        let mut metrics = derive_proximity_contributions(
            edges,
            &ContactProximityPairs::default(),
            MetricTensor3::isotropic_length_m(0.012).unwrap(),
            0.024,
            2,
            TEN_RADIUS_EDGE,
            &Control,
        )
        .unwrap()
        .into_iter()
        .map(|located| located.metric)
        .collect::<Vec<_>>();
        let (whole, located) = derive_face_proximity_contributions(
            faces,
            &ContactProximityPairs::default(),
            0.024,
            2,
            &Control,
        )
        .unwrap();
        metrics.extend(whole.into_iter().map(|contribution| contribution.metric));
        metrics.extend(located.into_iter().map(|located| located.metric));
        metrics
    }

    /// Two cells 2 mm apart (battery cells with the barrier left out): the void between
    /// them is never meshed, so neither body is refined to gap / cells_across_gap.
    #[test]
    fn disjoint_boxes_a_small_gap_apart_do_not_refine_each_other() {
        assert!(proximity_sizing(facing_pair(0.002, &[21], &[22])).is_empty());
    }

    /// A 2 mm wall of one body: both sides bound the same solid, so the material between
    /// them is resolved with cells_across_gap cells.
    #[test]
    fn one_thin_walled_body_still_refines_across_its_wall() {
        let contributions = proximity_sizing(facing_pair(0.002, &[21], &[21]));
        assert_eq!(contributions.len(), 4);
        // The faces take the size of a cell in each of two layers across the wall; the edges
        // take the wall over two cells across it.
        let face_size = MetricTensor3::isotropic_length_m(layer_edge_length(0.002, 2)).unwrap();
        assert_eq!(
            contributions
                .iter()
                .filter(|metric| **metric == face_size)
                .count(),
            2
        );
        let across: [f64; 3] = [0.0, 0.0, 1.0];
        for metric in contributions.iter().filter(|metric| **metric != face_size) {
            let density = metric.xx * across[0].powi(2)
                + metric.yy * across[1].powi(2)
                + metric.zz * across[2].powi(2);
            assert!((density * 0.001_f64.powi(2) - 1.0).abs() < 1e-9);
        }
    }

    /// Two bodies bonded through a 2 mm layer of a meshed region (a shared interface on each
    /// side of the layer): the features bound the layer's region, so its thickness refines.
    /// Without the shared region the same pair is void and stays coarse.
    #[test]
    fn bodies_bonded_through_a_shared_meshed_region_still_refine() {
        assert_eq!(
            proximity_sizing(facing_pair(0.002, &[21, 23], &[22, 23])).len(),
            4
        );
        // Sheet geometry bounds no solid and keeps its gaps.
        assert_eq!(proximity_sizing(facing_pair(0.002, &[], &[22])).len(), 4);
    }

    /// `facing_pair` within one solid (seed 21), with the faces' and edges' outward sides set:
    /// across a wall the material lies between z = 0 and z = gap, so the lower face points out
    /// down and the upper face up; across a void slot both point into the slot. Each edge also
    /// bounds a side face (normal +y) that runs along the gap, as at the rim of a baffle slot.
    fn sided_pair(gap: f64, wall: bool) -> (Vec<EdgeWitness>, Vec<FaceWitness>) {
        let (mut edges, mut faces) = facing_pair(gap, &[21], &[21]);
        let solid = id(PersistentEntityKind::Solid, 21);
        // The sampled normals are +z on the lower face and -z on the upper face; the side sign
        // turns each away from the solid.
        let side = if wall { -1.0 } else { 1.0 };
        for (face, normal) in faces.iter_mut().zip([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]]) {
            face.material_sides = BTreeMap::from([(solid.clone(), side)]);
            for boundary in &mut face.boundaries {
                for sample in &mut boundary.samples {
                    sample.1 = normal;
                }
            }
        }
        for (index, (edge, normal)) in edges
            .iter_mut()
            .zip([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]])
            .enumerate()
        {
            let count = edge.points_m.len();
            let seed = 40 + index as u8;
            let cap = id(PersistentEntityKind::Face, seed);
            let rim = id(PersistentEntityKind::Face, seed + 10);
            edge.face_ids = BTreeSet::from([cap.clone(), rim.clone()]);
            edge.face_normals = BTreeMap::from([
                (cap.clone(), vec![normal; count]),
                (rim.clone(), vec![[0.0, 1.0, 0.0]; count]),
            ]);
            edge.face_material_sides = BTreeMap::from([
                (cap, BTreeMap::from([(solid.clone(), side)])),
                (rim, BTreeMap::from([(solid.clone(), 1.0)])),
            ]);
        }
        (edges, faces)
    }

    /// A 1.5 mm void slot inside one solid (the baffle slot of a muffler's air volume): both
    /// faces and both rim edges bound the solid, but the segment between them crosses the
    /// unmeshed slot, so nothing is refined across it.
    #[test]
    fn a_thin_void_slot_in_one_solid_is_not_refined() {
        assert!(proximity_sizing(sided_pair(0.0015, false)).is_empty());
    }

    /// The same faces with the material between them: a 1.5 mm wall keeps its layers.
    #[test]
    fn a_thin_wall_with_sides_keeps_its_layers() {
        let contributions = proximity_sizing(sided_pair(0.0015, true));
        assert_eq!(contributions.len(), 4);
        let face_size = MetricTensor3::isotropic_length_m(layer_edge_length(0.0015, 2)).unwrap();
        assert_eq!(
            contributions
                .iter()
                .filter(|metric| **metric == face_size)
                .count(),
            2
        );
    }

    /// The study's `cells_across_gap` sets how many cells go across a material gap: one layer
    /// takes the faces to sqrt(2) times the wall, three layers to a third of that.
    #[test]
    fn cells_across_gap_sets_the_count_across_a_material_gap() {
        let face_sizes = |cells| {
            let (_, faces) = sided_pair(0.003, true);
            derive_face_proximity_contributions(
                faces,
                &ContactProximityPairs::default(),
                0.024,
                cells,
                &Control,
            )
            .unwrap()
            .0
            .into_iter()
            .map(|contribution| contribution.metric)
            .collect::<Vec<_>>()
        };
        for cells in [1, 3] {
            let expected =
                MetricTensor3::isotropic_length_m(layer_edge_length(0.003, cells)).unwrap();
            let sizes = face_sizes(cells);
            assert_eq!(sizes.len(), 2);
            assert!(sizes.iter().all(|metric| *metric == expected));
        }
        let (_, slot) = sided_pair(0.003, false);
        assert!(derive_face_proximity_contributions(
            slot,
            &ContactProximityPairs::default(),
            0.024,
            3,
            &Control,
        )
        .unwrap()
        .0
        .is_empty());
    }

    /// A long edge that approaches another only at its end is sized there and graded away from
    /// it: each sample carries its own separation. Parallel edges keep the gap along their whole
    /// length.
    #[test]
    fn a_gap_closing_at_an_endpoint_is_sized_where_it_closes() {
        let polyline = |seed: u8, points: Vec<[f64; 3]>| EdgeWitness {
            edge_id: id(PersistentEntityKind::Edge, seed),
            endpoint_ids: BTreeSet::from([
                id(PersistentEntityKind::Vertex, 2 * seed),
                id(PersistentEntityKind::Vertex, 2 * seed + 1),
            ]),
            points_m: points,
            ..witness(seed, 0.0)
        };
        let gap = 7.0e-5;
        // A 75 mm edge running away from a short edge that sits `gap` above its start.
        let long = polyline(
            10,
            (0..9)
                .map(|i| [0.075 * f64::from(i) / 8.0, 0.0, 0.0])
                .collect(),
        );
        let short = polyline(
            20,
            (0..9)
                .map(|i| [0.0, -0.009 + 0.018 * f64::from(i) / 8.0, gap])
                .collect(),
        );
        let derive = |witnesses: Vec<EdgeWitness>| {
            derive_proximity_contributions(
                witnesses,
                &ContactProximityPairs::default(),
                MetricTensor3::isotropic_length_m(3.0e-3).unwrap(),
                6.0e-3,
                2,
                TEN_RADIUS_EDGE,
                &Control,
            )
            .unwrap()
        };
        let closing = derive(vec![long.clone(), short.clone()]);
        assert_eq!(closing.len(), 2);
        let on_long = closing
            .iter()
            .find(|located| located.entity_id == id(PersistentEntityKind::Edge, 10))
            .unwrap();
        // Full strength at the closing end only; the next sample, 9.4 mm along, is 134 times
        // the gap away from the short edge.
        assert_eq!(on_long.samples[0].size_scale, 1.0);
        assert!(on_long.samples[1].size_scale > 100.0);
        // Shifted parallel to the long edge, the short edge's gap spans the long edge.
        let parallel = polyline(
            20,
            (0..9)
                .map(|i| [0.075 * f64::from(i) / 8.0, 0.0, gap])
                .collect(),
        );
        for located in derive(vec![long, parallel]) {
            assert!(located
                .samples
                .iter()
                .all(|sample| (sample.size_scale - 1.0).abs() < 1e-9));
        }
    }

    /// Three parallel 10 mm edges of one solid, 1 mm apart in a row, with no face in common.
    /// The middle edge splits the 2 mm gap between the outer two into two 1 mm gaps, so only
    /// those two pairs are sized. Moved off the line between them, the third edge leaves the
    /// outer pair's diametral ball empty, and all three pairs are sized.
    #[test]
    fn an_edge_between_two_others_splits_their_gap() {
        let line = |seed: u8, y: f64, z: f64| {
            let mut witness = witness(seed, 0.0);
            witness.points_m = (0..9).map(|i| [0.01 * f64::from(i) / 8.0, y, z]).collect();
            witness.solid_ids = BTreeSet::from([id(PersistentEntityKind::Solid, 30)]);
            witness
        };
        let derive = |witnesses: Vec<EdgeWitness>| {
            derive_proximity_contributions(
                witnesses,
                &ContactProximityPairs::default(),
                MetricTensor3::isotropic_length_m(0.004).unwrap(),
                0.008,
                2,
                TEN_RADIUS_EDGE,
                &Control,
            )
            .unwrap()
        };
        let split = derive(vec![
            line(1, 0.0, 0.0),
            line(2, 0.001, 0.0),
            line(3, 0.002, 0.0),
        ]);
        assert_eq!(split.len(), 4);
        assert!(split.iter().all(|located| located
            .metric
            .conservative_minimum_length_m()
            .unwrap()
            < 0.0006));
        let beside = derive(vec![
            line(1, 0.0, 0.0),
            line(2, 0.001, 0.0015),
            line(3, 0.002, 0.0),
        ]);
        assert_eq!(beside.len(), 6);
        // A third edge that shares a face with one of the pair would size its own pair by the
        // narrow-face law, so it does not split the gap.
        let mut shared = line(2, 0.001, 0.0);
        let mut outer = line(1, 0.0, 0.0);
        shared.face_ids.insert(id(PersistentEntityKind::Face, 40));
        outer.face_ids.insert(id(PersistentEntityKind::Face, 40));
        assert_eq!(derive(vec![outer, shared, line(3, 0.002, 0.0)]).len(), 6);
    }

    fn witness(seed: u8, x: f64) -> EdgeWitness {
        EdgeWitness {
            edge_id: id(PersistentEntityKind::Edge, seed),
            tolerance_m: 0.0,
            endpoint_ids: BTreeSet::from([id(PersistentEntityKind::Vertex, seed)]),
            face_ids: BTreeSet::new(),
            solid_ids: BTreeSet::new(),
            points_m: vec![[x, 0.0, 0.0]],
            face_normals: BTreeMap::new(),
            face_material_sides: BTreeMap::new(),
        }
    }

    fn edge_id(face: u8, index: usize) -> PersistentEntityId {
        PersistentEntityId::new(
            PersistentEntityKind::Edge,
            format!("face-{face}-edge-{index}"),
            Vec::new(),
        )
    }

    fn id(kind: PersistentEntityKind, seed: u8) -> PersistentEntityId {
        PersistentEntityId::new(kind, format!("entity-{seed}"), Vec::new())
    }

    struct Control;

    impl GeometryEvaluationControl for Control {
        fn checkpoint(&self) -> Result<(), GeometryEvaluationError> {
            Ok(())
        }
        fn consume_iterations(&self, _count: u64) -> Result<(), GeometryEvaluationError> {
            Ok(())
        }
        fn consume_search_work(&self, _count: u64) -> Result<(), GeometryEvaluationError> {
            Ok(())
        }
        fn consume_allocation_bytes(&self, _count: u64) -> Result<(), GeometryEvaluationError> {
            Ok(())
        }
    }

    struct ExhaustedControl;

    impl GeometryEvaluationControl for ExhaustedControl {
        fn checkpoint(&self) -> Result<(), GeometryEvaluationError> {
            Ok(())
        }
        fn consume_iterations(&self, _count: u64) -> Result<(), GeometryEvaluationError> {
            Ok(())
        }
        fn consume_search_work(&self, _count: u64) -> Result<(), GeometryEvaluationError> {
            Err(GeometryEvaluationError::new(
                runmat_geometry_core::GeometryEvaluationErrorKind::SearchWorkBudgetExceeded,
                "test search budget exhausted",
            ))
        }
        fn consume_allocation_bytes(&self, _count: u64) -> Result<(), GeometryEvaluationError> {
            Ok(())
        }
    }
}
