use runmat_meshing_core::quality::predicate::{orient3d, PredicateSign};

use super::super::support_refinement::{
    ensure_support_triangle_edges_in_place, PendingSupportTriangle, SupportRefinementContext,
};
use super::super::working::FacetRecoveryWorking;
use super::*;
use crate::cdt::insertion::topology_access::TetrahedralTopology;

// The segment and witness coordinates come from a captured facet recovery failure. The witness
// lies about 5e-12 m off a 0.6 mm support edge. No binary64 split point on the edge keeps it
// outside both child diametral spheres, so the temporary support segment has no admissible split.
const FIRST: [f64; 3] = [0.12, -0.021325076990425615, -0.015259239365767598];
const LAST: [f64; 3] = [
    0.1199999999974778,
    -0.021689729279471368,
    -0.014767562671250073,
];
const WITNESS: [f64; 3] = [
    0.11999999999341363,
    -0.021591353404933834,
    -0.014900207182846289,
];

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|axis| a[axis] - b[axis])
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    (0..3).map(|axis| a[axis] * b[axis]).sum()
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn unit(a: [f64; 3]) -> [f64; 3] {
    let length = dot(a, a).sqrt();
    a.map(|value| value / length)
}

fn node(identity: u8, coordinates: [f64; 3]) -> DelaunayVolumeNode {
    DelaunayVolumeNode::explicit(StableDigest::from_bytes([identity; 32]), coordinates)
}

fn oriented(nodes: &[DelaunayVolumeNode], mut cell: [u32; 4]) -> [u32; 4] {
    let points = cell.map(|index| nodes[index as usize].coordinates_m.canonical_value());
    if orient3d(points).unwrap() == PredicateSign::Negative {
        cell.swap(2, 3);
    }
    cell
}

/// Support edge FIRST-LAST is missing: it crosses the protected triangle WITNESS-Q-R, so no flip
/// can recover it, and WITNESS is the only point in its diametral sphere.
fn working_topology() -> (
    DelaunaySegmentRecovery,
    [StableDigest; 3],
    [StableDigest; 3],
) {
    let direction = sub(LAST, FIRST);
    let length = dot(direction, direction).sqrt();
    let axis = unit(direction);
    let foot_parameter = dot(sub(WITNESS, FIRST), axis);
    let foot: [f64; 3] = std::array::from_fn(|i| FIRST[i] + foot_parameter * axis[i]);
    let normal = unit(sub(WITNESS, foot));
    let binormal = unit(cross(axis, normal));
    let across = |side: f64| -> [f64; 3] {
        std::array::from_fn(|i| foot[i] - 0.5 * length * normal[i] + side * length * binormal[i])
    };
    let nodes = vec![
        node(1, FIRST),
        node(2, LAST),
        node(3, WITNESS),
        node(4, across(1.0)),
        node(5, across(-1.0)),
    ];
    let cells = vec![
        oriented(&nodes, [0, 2, 3, 4]),
        oriented(&nodes, [2, 1, 3, 4]),
    ];
    let identities = nodes.iter().map(|node| node.identity).collect::<Vec<_>>();
    let topology = build_delaunay_volume_topology(
        nodes,
        cells,
        DelaunayTopologyOptions::default(),
        &NeverCancelled,
    )
    .unwrap();
    let mut protected_face = [identities[2], identities[3], identities[4]];
    protected_face.sort_unstable();
    (
        DelaunaySegmentRecovery {
            topology,
            segments: Vec::new(),
            steiner_node_identities: Vec::new(),
            recovery_passes: 0,
        },
        [identities[0], identities[1], identities[3]],
        protected_face,
    )
}

#[test]
fn an_unrepresentable_temporary_support_split_declines_to_the_complete_repair() {
    let (source, triangle, protected_face) = working_topology();
    let edge = [triangle[0], triangle[1]];
    let mut working = FacetRecoveryWorking::new(&source);
    assert!(!support_edge_exists(working.topology(), edge));
    let nodes_before = working.topology().nodes().len();
    let options = DelaunayFacetRecoveryOptions::default();
    let mut work = FacetRecoveryWork::new(options, &NeverCancelled);
    let pending = PendingSupportTriangle {
        triangle: DelaunayRecoveredFacetTriangle {
            node_identities: triangle,
        },
        lineage_support: triangle,
    };
    let protected_faces = [protected_face];
    let protected_face_set = protected_faces
        .iter()
        .map(|face| {
            let mut face = *face;
            face.sort_unstable();
            face
        })
        .collect::<std::collections::BTreeSet<_>>();
    let state = ensure_support_triangle_edges_in_place(
        &mut working,
        &pending,
        SupportRefinementContext {
            protected_triangles: ProtectedTriangles::from(&[][..]),
            protected_faces: &protected_faces,
            protected_face_set: &protected_face_set,
            protected_edges: &[],
            constraint_index: 0,
            refinement_rank: 0,
        },
        &mut work,
    );
    // The canonical support path declines the same failure, so the in-place trial must hand the
    // edge to it instead of ending facet recovery.
    let state = match state {
        Ok(state) => state,
        Err(failure) => panic!("in-place support recovery ended facet recovery: {failure}"),
    };
    assert!(state.is_none(), "the in-place trial must decline");
    let rejection = work.last_rejection().unwrap();
    assert!(
        rejection.contains("no representable off-centre split"),
        "{rejection}"
    );
    // The declined trial leaves the working topology as it was.
    assert_eq!(working.topology().nodes().len(), nodes_before);
    assert!(!support_edge_exists(working.topology(), edge));
}
