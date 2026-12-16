//! The link-face test of the inserted node's legalization, shared by the applied legalization
//! and the planned one. A planned insertion follows the same 2-3 flips on a planned topology, so
//! a caller can decide an insertion that needs legalization flips without applying it.
use super::super::cavity::circumsphere_relation;
use super::super::topology_access::TetrahedralTopology;
use super::{
    created_tetrahedra_are_exactly_nondegenerate, error, stable_face,
    two_to_three_geometry_is_admissible, two_to_three_topology_is_admissible,
    DelaunayInsertionError, DelaunayInsertionErrorKind, DelaunayInsertionOptions,
    DelaunayVolumeNode, InsertionWork, PreparedInsertion, TopologyMutation, TwoToThreeFlip,
};
use runmat_meshing_core::{
    quality::predicate::PredicateSign, MeshingCancellationSignal, StableDigest,
};
use std::collections::BTreeSet;

/// The state of the link face opposite the inserted node in one cell of its star.
pub(super) enum LinkFace {
    /// No neighbor, protected, a region boundary, or not strictly inside the circumsphere.
    Legal,
    /// Illegal, and the 2-3 flip that removes it is admissible.
    TwoToThree(TwoToThreeFlip),
    /// Illegal, and no 2-3 flip removes it.
    Illegal {
        right: u32,
        right_apex: u32,
        face: [u32; 3],
    },
}

/// Classifies the link face opposite `inserted` in star cell `left_index`, with the work
/// checkpoint and predicates of the applied legalization.
pub(super) fn link_face(
    topology: &impl TetrahedralTopology,
    left_index: u32,
    inserted: u32,
    protected: impl Fn(&[StableDigest; 3]) -> bool,
    protect_region_boundaries: bool,
    work: &mut InsertionWork<'_>,
) -> Result<LinkFace, DelaunayInsertionError> {
    let left = topology
        .tetrahedron(left_index)
        .expect("inserted-node star references an active tetrahedron");
    let opposite = left
        .vertex_indices
        .iter()
        .position(|vertex| *vertex == inserted)
        .expect("inserted-node star tetrahedron contains the inserted node");
    let Some(right_index) = left.neighbors[opposite] else {
        return Ok(LinkFace::Legal);
    };
    work.checkpoint()?;
    let right = topology.tetrahedron(right_index).ok_or_else(|| {
        error(
            DelaunayInsertionErrorKind::InvalidTopology,
            "mutable legalization neighbor is inactive",
        )
    })?;
    let stable = stable_face(topology, left.vertex_indices, opposite);
    if protected(&stable) || protect_region_boundaries && left.region_id != right.region_id {
        return Ok(LinkFace::Legal);
    }
    let right_apex = right
        .vertex_indices
        .iter()
        .copied()
        .find(|vertex| !left.vertex_indices.contains(vertex))
        .ok_or_else(|| {
            error(
                DelaunayInsertionErrorKind::InvalidTopology,
                "mutable legalization neighbors do not share one face",
            )
        })?;
    let mut face = [0; 3];
    let mut cursor = 0;
    for vertex in left.vertex_indices {
        if right.vertex_indices.contains(&vertex) {
            face[cursor] = vertex;
            cursor += 1;
        }
    }
    face.sort_unstable();
    if circumsphere_relation(
        topology,
        left.vertex_indices,
        topology.nodes()[right_apex as usize],
        work,
    )? != PredicateSign::Positive
    {
        return Ok(LinkFace::Legal);
    }
    let nodes = topology.nodes();
    if two_to_three_topology_is_admissible(topology, left_index, right_index, inserted, right_apex)
        && two_to_three_geometry_is_admissible(left.vertex_indices, right.vertex_indices, |node| {
            let node = nodes[node as usize];
            DelaunayVolumeNode::explicit(node.identity, node.coordinates_m.canonical_value())
                .predicate_point()
        })
        .map_err(super::super::predicate_error)?
        && created_tetrahedra_are_exactly_nondegenerate(topology, inserted, right_apex, face)?
    {
        return Ok(LinkFace::TwoToThree(TwoToThreeFlip {
            left: left_index,
            right: right_index,
            face,
        }));
    }
    Ok(LinkFace::Illegal {
        right: right_index,
        right_apex,
        face,
    })
}

/// The cavity replacement and 2-3 link flips that [`super::apply_prepared_delaunay_volume_node_insertion`]
/// commits for `prepared`, planned on `topology` after the caller appended the node as `inserted`
/// (and before any cell changed). The plan follows the applied legalization flip by flip, with
/// the same link order, tests and slot assignment, so it holds the exact net replacement.
/// Returns `None` when the application would do more or fail: the admitted-repair step runs (no
/// protected faces) or a flip limit would be reached.
pub(in crate::cdt) fn plan_prepared_delaunay_volume_node_insertion(
    topology: &TopologyMutation,
    prepared: &PreparedInsertion,
    inserted: u32,
    protected_faces: &BTreeSet<[StableDigest; 3]>,
    protect_region_boundaries: bool,
    options: DelaunayInsertionOptions,
    cancellation: &dyn MeshingCancellationSignal,
) -> Result<Option<crate::cdt::mutation::PlannedCavity>, DelaunayInsertionError> {
    if protected_faces.is_empty() {
        return Ok(None);
    }
    let created = prepared
        .boundary
        .iter()
        .map(|face| {
            (
                [face[0], face[1], face[2], inserted],
                prepared.region_id.clone(),
            )
        })
        .collect();
    let mut planned = topology
        .plan_cavity_replacement(&prepared.removed, created)
        .map_err(super::mutation_topology_error)?;
    let mut work = InsertionWork::new(options, cancellation);
    let mut flip_count = 0_u64;
    loop {
        let view = crate::cdt::mutation::PlannedTopology::new(topology, &planned);
        let mut flip = None;
        for left_index in view.vertex_star(inserted) {
            if let LinkFace::TwoToThree(found) = link_face(
                &view,
                left_index,
                inserted,
                |face| protected_faces.contains(face),
                protect_region_boundaries,
                &mut work,
            )? {
                flip = Some(found);
                break;
            }
        }
        let Some(flip) = flip else {
            #[cfg(test)]
            planned_flips::record(flip_count);
            return Ok(Some(planned));
        };
        flip_count += 1;
        if flip_count > options.maximum_cavity_tetrahedra
            || planned.active_tetrahedron_count(topology) as u64
                >= options.topology.maximum_tetrahedra
        {
            return Ok(None);
        }
        let left = view.tetrahedron(flip.left).expect("planned link cell");
        let right = view.tetrahedron(flip.right).expect("planned link neighbor");
        if left.region_id != right.region_id {
            return Ok(None);
        }
        let apex = |cell: [u32; 4]| {
            cell.into_iter()
                .find(|vertex| !flip.face.contains(vertex))
                .expect("legalization face leaves one apex")
        };
        let (left_apex, right_apex) = (apex(left.vertex_indices), apex(right.vertex_indices));
        let region = left.region_id.clone();
        drop(view);
        let removed = [flip.left, flip.right].into_iter().collect();
        let created = [
            [left_apex, right_apex, flip.face[0], flip.face[1]],
            [left_apex, right_apex, flip.face[1], flip.face[2]],
            [left_apex, right_apex, flip.face[2], flip.face[0]],
        ]
        .into_iter()
        .map(|cell| (cell, region.clone()))
        .collect();
        if planned.replace(topology, &removed, created).is_err() {
            return Ok(None);
        }
    }
}

/// Test-build count of link flips in exact plans, so tests can tell that they planned flips.
#[cfg(test)]
pub(in crate::cdt) mod planned_flips {
    use std::cell::Cell;
    thread_local! {
        static FLIPS: Cell<u64> = const { Cell::new(0) };
    }
    pub(super) fn record(flips: u64) {
        FLIPS.with(|count| count.set(count.get() + flips));
    }
    pub(in crate::cdt) fn take() -> u64 {
        FLIPS.with(|count| count.replace(0))
    }
}
