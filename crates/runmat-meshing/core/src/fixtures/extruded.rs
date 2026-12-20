//! Tet4 meshes of a planar section extruded along z: graded pipes and channels for flow
//! validation, where the wall-normal spacing must be controlled exactly.
//!
//! Each triangle of the section sweeps a prism per axial layer, split into three tetrahedra
//! whose quadrilateral diagonals run from the lower copy of the smaller section index to the
//! upper copy of the larger one. Two triangles sharing an edge choose the same diagonal, so the
//! tetrahedra are conformal without any global search.
use super::cube::{entity, field, node_digest, signed_six_volume};
use crate::{
    solver_boundary_face_identity, solver_volume_element_identity, BoundaryFaceRole,
    BoundaryTriangleOrder, ElementOrder, FieldTopologyLocation, MeshNeighbor, MeshRegion,
    PersistentEntityKind, SolverBoundaryFace, SolverMeshArtifact, SolverMeshNode,
    SolverVolumeElement,
};
use std::collections::BTreeMap;

const TETRAHEDRON_FACES: [[usize; 3]; 4] = [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]];

/// A triangulated planar section. Every boundary edge carries the name of the source face its
/// extrusion becomes; edges are keyed with the smaller point index first.
#[derive(Clone, Debug, Default)]
pub struct PlanarSection {
    pub points: Vec<[f64; 2]>,
    pub triangles: Vec<[usize; 3]>,
    pub boundary_edges: BTreeMap<(usize, usize), String>,
}

impl PlanarSection {
    fn label(&mut self, a: usize, b: usize, name: &str) {
        self.boundary_edges
            .insert((a.min(b), a.max(b)), name.to_string());
    }

    /// Adds the quadrilateral `a b c d` (counter-clockwise) as two triangles.
    fn quad(&mut self, a: usize, b: usize, c: usize, d: usize) {
        self.triangles.push([a, b, c]);
        self.triangles.push([a, c, d]);
    }
}

/// Positions in `[0, 1]` of `count + 1` nodes whose spacing grows geometrically from the
/// `0` end, the first interval being `first` (as a fraction of the whole). `first >= 1/count`
/// gives uniform spacing.
pub fn geometric_spacing(count: usize, first: f64) -> Vec<f64> {
    assert!(count > 0 && first > 0.0 && first <= 1.0);
    let uniform = 1.0 / count as f64;
    let ratio = if first >= uniform {
        1.0
    } else {
        // Sum of first * q^k over k < count equals 1; the sum grows monotonically in q.
        let total = |q: f64| (0..count).map(|k| first * q.powi(k as i32)).sum::<f64>();
        let (mut low, mut high) = (1.0, 2.0);
        while total(high) < 1.0 {
            high *= 2.0;
        }
        for _ in 0..200 {
            let mid = 0.5 * (low + high);
            if total(mid) < 1.0 {
                low = mid;
            } else {
                high = mid;
            }
        }
        0.5 * (low + high)
    };
    let mut positions = vec![0.0];
    let mut step = if ratio == 1.0 { uniform } else { first };
    for _ in 0..count {
        let next = positions.last().copied().unwrap_or_default() + step;
        positions.push(next);
        step *= ratio;
    }
    let last = positions[count];
    positions.iter().map(|x| x / last).collect()
}

/// Circular section of `radius` as an O-grid: a core of `core x core` quadrilaterals inside a
/// ring of `rings` layers whose radial spacing grows from the wall, the wall layer being
/// `wall_fraction` of the ring depth. The ring's lines are exactly radial, so wall cells are
/// orthogonal to the wall. Boundary edges are named `wall`.
pub fn pipe_section(radius: f64, core: usize, rings: usize, wall_fraction: f64) -> PlanarSection {
    assert!(core > 0 && rings > 0 && radius > 0.0);
    let half = 0.45 * radius;
    let around = 4 * core;
    let angle =
        |m: usize| -std::f64::consts::FRAC_PI_4 + std::f64::consts::TAU * m as f64 / around as f64;
    // Point of the core square's boundary on the ray at `theta`.
    let on_square = |theta: f64| {
        let (s, c) = theta.sin_cos();
        let scale = half / c.abs().max(s.abs());
        [scale * c, scale * s]
    };
    let mut section = PlanarSection::default();
    // Core grid by transfinite interpolation of its four angle-matched sides.
    // Perimeter index of grid boundary node (i, j), i to the right, j upward, corners shared.
    let perimeter_index = |i: usize, j: usize| -> Option<usize> {
        if i == core {
            Some(j) // right side, upward from (h, -h)
        } else if j == core {
            Some(core + (core - i)) // top side, leftward
        } else if i == 0 {
            Some(2 * core + (core - j)) // left side, downward
        } else if j == 0 {
            Some(3 * core + i) // bottom side, rightward
        } else {
            None
        }
    };
    let boundary =
        |i: usize, j: usize| on_square(angle(perimeter_index(i, j).unwrap_or(0) % around));
    let core_index = |i: usize, j: usize| i * (core + 1) + j;
    for i in 0..=core {
        for j in 0..=core {
            let (u, v) = (i as f64 / core as f64, j as f64 / core as f64);
            let point = if perimeter_index(i, j).is_some() {
                boundary(i, j)
            } else {
                let (l, r, b, t) = (
                    boundary(0, j),
                    boundary(core, j),
                    boundary(i, 0),
                    boundary(i, core),
                );
                let (c00, c10, c01, c11) = (
                    boundary(0, 0),
                    boundary(core, 0),
                    boundary(0, core),
                    boundary(core, core),
                );
                std::array::from_fn(|k| {
                    (1.0 - u) * l[k] + u * r[k] + (1.0 - v) * b[k] + v * t[k]
                        - ((1.0 - u) * (1.0 - v) * c00[k]
                            + u * (1.0 - v) * c10[k]
                            + (1.0 - u) * v * c01[k]
                            + u * v * c11[k])
                })
            };
            section.points.push(point);
        }
    }
    for i in 0..core {
        for j in 0..core {
            section.quad(
                core_index(i, j),
                core_index(i + 1, j),
                core_index(i + 1, j + 1),
                core_index(i, j + 1),
            );
        }
    }
    // Ring: level 0 is the core perimeter, level `rings` the wall.
    let mut perimeter_node = vec![0; around];
    for i in 0..=core {
        for j in 0..=core {
            if let Some(m) = perimeter_index(i, j) {
                perimeter_node[m % around] = core_index(i, j);
            }
        }
    }
    let spacing = geometric_spacing(rings, wall_fraction);
    let mut ring_node = vec![perimeter_node.clone()];
    for level in 1..=rings {
        // Distance from the wall falls geometrically: the wall interval is the first.
        let t = 1.0 - spacing[rings - level];
        let row = (0..around)
            .map(|m| {
                let inner = on_square(angle(m));
                let (s, c) = angle(m).sin_cos();
                let outer = [radius * c, radius * s];
                section.points.push(std::array::from_fn(|k| {
                    inner[k] + t * (outer[k] - inner[k])
                }));
                section.points.len() - 1
            })
            .collect::<Vec<_>>();
        ring_node.push(row);
    }
    for level in 0..rings {
        for m in 0..around {
            let next = (m + 1) % around;
            section.quad(
                ring_node[level][m],
                ring_node[level + 1][m],
                ring_node[level + 1][next],
                ring_node[level][next],
            );
        }
    }
    for m in 0..around {
        section.label(
            ring_node[rings][m],
            ring_node[rings][(m + 1) % around],
            "wall",
        );
    }
    section
}

/// Section of the tensor grid `xs` × `ys` (each ascending) keeping the grid cells whose
/// centre `inside` accepts, such as an L-shaped step channel. Each exterior edge is named by
/// `label` at its midpoint.
pub fn grid_section(
    xs: &[f64],
    ys: &[f64],
    inside: impl Fn([f64; 2]) -> bool,
    label: impl Fn([f64; 2]) -> String,
) -> PlanarSection {
    assert!(xs.len() >= 2 && ys.len() >= 2);
    assert!(xs.windows(2).all(|w| w[1] > w[0]) && ys.windows(2).all(|w| w[1] > w[0]));
    let (nx, ny) = (xs.len() - 1, ys.len() - 1);
    let kept = |i: usize, j: usize| inside([0.5 * (xs[i] + xs[i + 1]), 0.5 * (ys[j] + ys[j + 1])]);
    let mut index = vec![None; xs.len() * ys.len()];
    let mut section = PlanarSection::default();
    let mut node = |section: &mut PlanarSection, i: usize, j: usize| -> usize {
        let slot = i * ys.len() + j;
        *index[slot].get_or_insert_with(|| {
            section.points.push([xs[i], ys[j]]);
            section.points.len() - 1
        })
    };
    let mut edge_count = BTreeMap::<(usize, usize), usize>::new();
    for i in 0..nx {
        for j in 0..ny {
            if !kept(i, j) {
                continue;
            }
            let corners = [
                node(&mut section, i, j),
                node(&mut section, i + 1, j),
                node(&mut section, i + 1, j + 1),
                node(&mut section, i, j + 1),
            ];
            section.quad(corners[0], corners[1], corners[2], corners[3]);
            for k in 0..4 {
                let (a, b) = (corners[k], corners[(k + 1) % 4]);
                *edge_count.entry((a.min(b), a.max(b))).or_default() += 1;
            }
        }
    }
    for (&(a, b), &count) in &edge_count {
        if count == 1 {
            let (p, q) = (section.points[a], section.points[b]);
            let name = label([0.5 * (p[0] + q[0]), 0.5 * (p[1] + q[1])]);
            section.label(a, b, &name);
        }
    }
    section
}

/// Extrudes `section` through the ascending axial coordinates `z`. The end caps are named
/// `start` and `end`; side faces take their section edge's name. One volume region `fluid`.
pub fn extruded_mesh(
    section: &PlanarSection,
    z: &[f64],
    start: &str,
    end: &str,
) -> SolverMeshArtifact {
    assert!(z.len() >= 2 && z.windows(2).all(|w| w[1] > w[0]));
    let mut artifact = super::canonical_tetrahedron_solver_mesh(ElementOrder::Tet4);
    let solid = entity(PersistentEntityKind::Solid, "extruded");
    let region = entity(PersistentEntityKind::Region, "fluid");
    let per = section.points.len();
    let mut nodes = Vec::with_capacity(per * z.len());
    for &height in z {
        for point in &section.points {
            let index = nodes.len();
            nodes.push(SolverMeshNode {
                node_id: index as u64 + 1,
                stable_identity: node_digest(index),
                coordinates_m: runmat_types::physical::Quantity::<
                    runmat_types::physical::kind::Position,
                    _,
                >::new([point[0], point[1], height]),
                provenance: vec![solid.clone()],
                exact_parameters: Vec::new(),
            });
        }
    }
    let id = |layer: usize, point: usize| (layer * per + point) as u64 + 1;
    let mut elements = Vec::with_capacity(3 * section.triangles.len() * (z.len() - 1));
    for layer in 0..z.len() - 1 {
        for triangle in &section.triangles {
            let mut t = *triangle;
            t.sort_unstable();
            let [i, j, k] = t;
            let (a, b) = (|p| id(layer, p), |p| id(layer + 1, p));
            for mut corners in [
                [a(i), a(j), a(k), b(k)],
                [a(i), a(j), b(j), b(k)],
                [a(i), b(i), b(j), b(k)],
            ] {
                if signed_six_volume(corners, &nodes) < 0.0 {
                    corners.swap(1, 2);
                }
                let element_id = elements.len() as u64 + 1;
                elements.push(SolverVolumeElement {
                    element_id,
                    stable_identity: solver_volume_element_identity(
                        corners.map(|id| nodes[id as usize - 1].stable_identity),
                    ),
                    order: ElementOrder::Tet4,
                    node_ids: corners.to_vec(),
                    region_id: region.clone(),
                    provenance: vec![solid.clone()],
                });
            }
        }
    }
    let mut face_owners = BTreeMap::<[u64; 3], Vec<(u64, u8)>>::new();
    for element in &elements {
        for (local_face, local_nodes) in TETRAHEDRON_FACES.iter().enumerate() {
            let mut face = local_nodes.map(|index| element.node_ids[index]);
            face.sort_unstable();
            face_owners
                .entry(face)
                .or_default()
                .push((element.element_id, local_face as u8));
        }
    }
    let neighbors = elements
        .iter()
        .flat_map(|element| {
            let face_owners = &face_owners;
            TETRAHEDRON_FACES
                .iter()
                .enumerate()
                .map(move |(local_face, local_nodes)| {
                    let mut face = local_nodes.map(|index| element.node_ids[index]);
                    face.sort_unstable();
                    MeshNeighbor {
                        element_id: element.element_id,
                        local_face_index: local_face as u8,
                        adjacent_element_id: face_owners[&face].iter().find_map(|(owner, _)| {
                            (*owner != element.element_id).then_some(*owner)
                        }),
                    }
                })
        })
        .collect::<Vec<_>>();
    let last = z.len() - 1;
    let boundary_faces = face_owners
        .iter()
        .filter(|(_, owners)| owners.len() == 1)
        .enumerate()
        .map(|(index, (node_ids, owners))| {
            let layers = node_ids.map(|id| (id as usize - 1) / per);
            let source = if layers.iter().all(|&l| l == 0) {
                start.to_string()
            } else if layers.iter().all(|&l| l == last) {
                end.to_string()
            } else {
                let mut points = node_ids.map(|id| (id as usize - 1) % per).to_vec();
                points.sort_unstable();
                points.dedup();
                let [p, q] = points[..] else {
                    panic!("extruded side face spans one section edge");
                };
                section
                    .boundary_edges
                    .get(&(p, q))
                    .cloned()
                    .expect("every exterior section edge is named")
            };
            SolverBoundaryFace {
                face_id: index as u64 + 1,
                stable_identity: solver_boundary_face_identity(
                    node_ids.map(|id| nodes[id as usize - 1].stable_identity),
                ),
                order: BoundaryTriangleOrder::Tri3,
                node_ids: node_ids.to_vec(),
                adjacent_volume_element_ids: vec![owners[0].0],
                role: BoundaryFaceRole::Exterior,
                provenance: vec![entity(PersistentEntityKind::Face, &source)],
            }
        })
        .collect::<Vec<_>>();
    let node_ids = nodes.iter().map(|node| node.node_id).collect::<Vec<_>>();
    let element_ids = elements.iter().map(|e| e.element_id).collect::<Vec<_>>();
    let face_ids = boundary_faces.iter().map(|f| f.face_id).collect::<Vec<_>>();
    artifact.topology.nodes = nodes;
    artifact.topology.volume_elements = elements;
    artifact.topology.neighbors = neighbors;
    artifact.topology.boundary_faces = boundary_faces;
    artifact.topology.boundary_edges.clear();
    artifact.topology.regions = vec![MeshRegion {
        region_id: region,
        element_ids: element_ids.clone(),
    }];
    artifact.topology.field_topologies = vec![
        field("nodes", FieldTopologyLocation::Node, node_ids),
        field(
            "elements",
            FieldTopologyLocation::VolumeElement,
            element_ids,
        ),
        field("faces", FieldTopologyLocation::BoundaryFace, face_ids),
        field("edges", FieldTopologyLocation::BoundaryEdge, Vec::new()),
    ];
    artifact.resolved_request.limits.maximum_nodes = artifact.topology.nodes.len() as u64;
    artifact.resolved_request.limits.maximum_elements =
        artifact.topology.volume_elements.len() as u64;
    artifact.seal_canonical_digest().unwrap();
    artifact
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn geometric_spacing_starts_at_the_requested_fraction_and_ends_at_one() {
        let x = geometric_spacing(12, 0.01);
        assert!((x[1] - 0.01).abs() < 1e-9);
        assert!((x[12] - 1.0).abs() < 1e-12);
        assert!(x.windows(3).all(|w| w[2] - w[1] > w[1] - w[0]));
        assert_eq!(geometric_spacing(4, 0.5), vec![0.0, 0.25, 0.5, 0.75, 1.0]);
    }

    #[test]
    fn l_shaped_grid_section_names_every_exterior_edge() {
        let xs = [-1.0, 0.0, 1.0, 2.0];
        let ys = [0.0, 1.0, 2.0];
        let section = grid_section(
            &xs,
            &ys,
            |c| c[0] > 0.0 || c[1] > 1.0,
            |m| {
                if m[0] <= -1.0 {
                    "inlet".into()
                } else if m[0] >= 2.0 {
                    "outlet".into()
                } else {
                    "wall".into()
                }
            },
        );
        // Five cells, ten triangles, ten exterior edges.
        assert_eq!(section.triangles.len(), 10);
        assert_eq!(section.boundary_edges.len(), 10);
        let mesh = extruded_mesh(&section, &[0.0, 0.5], "side", "side");
        assert_eq!(mesh.topology.volume_elements.len(), 30);
    }

    #[test]
    fn pipe_mesh_is_conformal_with_positive_volumes_and_named_faces() {
        let section = pipe_section(0.5, 4, 5, 0.05);
        let z = (0..=3).map(|k| k as f64 * 0.2).collect::<Vec<_>>();
        let mesh = extruded_mesh(&section, &z, "inlet", "outlet");
        let nodes = &mesh.topology.nodes;
        let volume: f64 = mesh
            .topology
            .volume_elements
            .iter()
            .map(|e| {
                let corners: [u64; 4] = std::array::from_fn(|k| e.node_ids[k]);
                let v = signed_six_volume(corners, nodes) / 6.0;
                assert!(v > 0.0);
                v
            })
            .sum();
        // Polygonal disk of 16 sides inscribed in r = 0.5, times length 0.6.
        let polygon = 0.5 * 16.0 * 0.25 * (std::f64::consts::TAU / 16.0).sin();
        assert!((volume - polygon * 0.6).abs() < 1e-12 * volume.max(1.0) + 1e-12);
        let wall = mesh
            .topology
            .boundary_faces
            .iter()
            .filter(|f| f.provenance[0] == entity(PersistentEntityKind::Face, "wall"))
            .count();
        // Each of 16 wall edges and 3 layers gives two triangles.
        assert_eq!(wall, 16 * 3 * 2);
        assert_eq!(
            mesh.topology.boundary_faces.len(),
            wall + 2 * section.triangles.len()
        );
    }
}
