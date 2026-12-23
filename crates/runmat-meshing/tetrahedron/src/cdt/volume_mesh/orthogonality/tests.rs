use super::search::RepairMesh;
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
