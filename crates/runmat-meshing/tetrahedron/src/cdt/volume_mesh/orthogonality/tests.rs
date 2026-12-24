use super::search::RepairMesh;
use super::{valid_relocation, DelaunayVolumeMeshErrorKind};
use crate::cdt::topology::{build_delaunay_volume_topology, DelaunayTopologyOptions};
use crate::cdt::{DelaunayVolumeNode, DelaunayVolumeTopology};
use runmat_meshing_core::{MeshingCancellationSignal, NeverCancelled, StableDigest};
use std::collections::HashMap;

/// A unit cube fanned from one interior vertex (index 8) over its twelve surface triangles.
fn fanned_cube(center: [f64; 3]) -> RepairMesh {
    let mut points = (0..8)
        .map(|corner| {
            [
                (corner & 1) as f64,
                ((corner >> 1) & 1) as f64,
                ((corner >> 2) & 1) as f64,
            ]
        })
        .collect::<Vec<_>>();
    points.push(center);
    let quads = [
        [0, 1, 3, 2],
        [4, 6, 7, 5],
        [0, 4, 5, 1],
        [2, 3, 7, 6],
        [0, 2, 6, 4],
        [1, 5, 7, 3],
    ];
    let cells = quads
        .iter()
        .flat_map(|[a, b, c, d]| [[*a, *b, *c, 8], [*a, *c, *d, 8]])
        .collect::<Vec<[u32; 4]>>();
    let mut faces = HashMap::<[u32; 3], (usize, usize)>::new();
    let mut neighbors = vec![[None; 4]; cells.len()];
    for (index, cell) in cells.iter().enumerate() {
        for opposite in 0..4 {
            let mut key = [0; 3];
            let mut slot = 0;
            for (corner, vertex) in cell.iter().enumerate() {
                if corner != opposite {
                    key[slot] = *vertex;
                    slot += 1;
                }
            }
            key.sort_unstable();
            if let Some((other, other_opposite)) = faces.remove(&key) {
                neighbors[index][opposite] = Some(other as u32);
                let other_neighbors: &mut [Option<u32>; 4] = &mut neighbors[other];
                other_neighbors[other_opposite] = Some(index as u32);
            } else {
                faces.insert(key, (index, opposite));
            }
        }
    }
    RepairMesh::new(cells, neighbors, points)
}

fn worst(mesh: &RepairMesh) -> f64 {
    mesh.faces_over(0.0)
        .into_iter()
        .map(|(angle, _)| angle)
        .fold(0.0, f64::max)
}

#[test]
fn relaxing_an_off_centre_vertex_lowers_the_worst_face() {
    let mut mesh = fanned_cube([0.85, 0.8, 0.82]);
    let before = worst(&mesh);
    assert!(before > 60.0, "{before}");
    assert!(mesh.relax_vertex(8, 45.0, 5.0));
    let after = worst(&mesh);
    assert!(after < before - 5.0, "{before} -> {after}");
}

#[test]
fn a_vertex_under_the_cap_does_not_move() {
    let mut mesh = fanned_cube([0.5, 0.5, 0.5]);
    let before = mesh.points[8];
    assert!(!mesh.relax_vertex(8, 89.0, 5.0));
    assert_eq!(mesh.points[8], before);
}

#[test]
fn relaxation_is_deterministic() {
    let mut first = fanned_cube([0.8, 0.3, 0.7]);
    let mut second = fanned_cube([0.8, 0.3, 0.7]);
    first.relax_vertex(8, 45.0, 5.0);
    second.relax_vertex(8, 45.0, 5.0);
    assert_eq!(first.points, second.points);
}

/// Six cells around the edge between two interior vertices, `5` below and `6` above, inside a
/// ring of three. Only the cells of the pair matter here, so no cell has neighbours.
fn stacked_pair(lower: f64, upper: f64) -> RepairMesh {
    let points = vec![
        [1.0, 0.0, 0.0],
        [-0.5, 0.8, 0.0],
        [-0.5, -0.8, 0.0],
        [0.0, 0.0, -2.0],
        [0.0, 0.0, 2.0],
        [0.0, 0.0, lower],
        [0.0, 0.0, upper],
    ];
    let cells = vec![[0, 1, 5, 6], [1, 2, 5, 6], [2, 0, 5, 6]];
    let neighbors = vec![[None; 4]; cells.len()];
    RepairMesh::new(cells, neighbors, points)
}

#[test]
fn reverting_a_vertex_also_reverts_a_neighbour_it_would_turn_inside_out() {
    let original = stacked_pair(-0.1, 0.1).points;
    // Both vertices moved up, past the old position of the upper one: valid together, inside out
    // when only the upper one goes back.
    let mut mesh = stacked_pair(0.3, 0.6);
    assert_eq!(mesh.revert(&original, vec![6]), 2);
    assert_eq!(mesh.points, original);
}

#[test]
fn reverting_a_vertex_keeps_a_neighbour_that_stays_valid() {
    let original = stacked_pair(-0.1, 0.1).points;
    let mut mesh = stacked_pair(-0.3, 0.6);
    assert_eq!(mesh.revert(&original, vec![6]), 1);
    assert_eq!(mesh.points[5], [0.0, 0.0, -0.3]);
    assert_eq!(mesh.points[6], original[6]);
}

struct Cancelled;

impl MeshingCancellationSignal for Cancelled {
    fn is_cancelled(&self) -> bool {
        true
    }
}

fn topology_of(mesh: &RepairMesh) -> DelaunayVolumeTopology {
    let nodes = mesh
        .points
        .iter()
        .enumerate()
        .map(|(index, point)| {
            DelaunayVolumeNode::explicit(StableDigest::from_bytes([index as u8 + 1; 32]), *point)
        })
        .collect();
    build_delaunay_volume_topology(
        nodes,
        mesh.cells.clone(),
        DelaunayTopologyOptions::default(),
        &NeverCancelled,
    )
    .unwrap()
}

#[test]
fn relocated_cells_that_overlap_are_not_a_mesh() {
    let topology = topology_of(&fanned_cube([0.5, 0.5, 0.5]));
    let relocate = |center| {
        valid_relocation(
            &topology,
            &fanned_cube(center),
            &[8],
            DelaunayTopologyOptions::default(),
            &NeverCancelled,
        )
        .unwrap()
    };
    let (moved, mutations) = relocate([0.6, 0.5, 0.4]).unwrap();
    assert_eq!(moved.tetrahedra.len(), topology.tetrahedra.len());
    assert_eq!(mutations.len(), 1);
    // Outside the cube, the cells of the far faces cover those of the near face.
    assert!(relocate([1.5, 0.5, 0.4]).is_none());
}

#[test]
fn a_cancelled_relocation_stays_cancelled() {
    let mesh = fanned_cube([0.5, 0.5, 0.5]);
    let failure = valid_relocation(
        &topology_of(&mesh),
        &fanned_cube([0.6, 0.5, 0.4]),
        &[8],
        DelaunayTopologyOptions::default(),
        &Cancelled,
    )
    .unwrap_err();
    assert_eq!(failure.kind, DelaunayVolumeMeshErrorKind::Cancelled);
}
