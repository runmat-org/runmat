//! Trace of the 3D Nédélec space on a port face, and the nodal space of the longitudinal
//! field. The tangential trace of the 3D basis is the 2D first-kind space of the same
//! order, so modes and volume fields share their edge and face unknowns.
use super::super::space::{cross, dot, WaveSpace, NOT_FREE};
use super::super::{invalid, FullWaveError, FullWaveProblem, WaveBoundary, ETA0_OHM};
use crate::topology::nedelec::{TET_EDGES, TET_FACES};
use std::collections::{HashMap, HashSet};

/// Local trace functions of one face: 3 (order 1) or 8 (order 2).
pub(super) const MAX_TRACE: usize = 8;
/// Local nodal functions: 3 (order 1) or 6 (order 2).
pub(super) const MAX_NODAL: usize = 6;
/// Largest |Z_s|/η0 of a wall whose guided modes are taken as those of a perfect conductor.
/// The fields then change by a relative amount of this order; copper at 10 GHz has 1e-4.
const GOOD_CONDUCTOR: f64 = 0.01;

pub(super) struct FaceTriangle {
    pub tet: usize,
    /// Corner nodes and their positions in the tetrahedron.
    pub nodes: [usize; 3],
    pub corners: [usize; 3],
    pub area_m2: f64,
    /// Surface gradients of the three barycentrics.
    pub gradients: [[f64; 3]; 3],
    /// Tetrahedron basis index and trace unknown (or `NOT_FREE`) of each trace function.
    pub trace: Vec<(usize, usize)>,
    /// Index into `FaceSpace::wall_rows` (or `NOT_FREE`) of each trace function.
    pub wall: Vec<usize>,
    /// Nodal unknown (or `NOT_FREE`): corners, then the edges opposite each corner.
    pub nodal: Vec<usize>,
}

pub(super) struct FaceSpace {
    pub triangles: Vec<FaceTriangle>,
    /// Unit normal into the structure.
    pub inward: [f64; 3],
    /// System row of each trace unknown.
    pub trace_rows: Vec<usize>,
    /// System rows of the trace functions on lossy walls at the rim. The modal electric field
    /// is zero there, but the modal magnetic field drives the wall current through them.
    pub wall_rows: Vec<usize>,
    pub nodal_count: usize,
}

/// Index of a system row, appended to `rows` on first sight.
fn number_row(row: usize, index_of: &mut HashMap<usize, usize>, rows: &mut Vec<usize>) -> usize {
    *index_of.entry(row).or_insert_with(|| {
        rows.push(row);
        rows.len() - 1
    })
}

fn edge_key(mut nodes: [usize; 2]) -> [usize; 2] {
    nodes.sort_unstable();
    nodes
}

/// Edges on lossy conductor walls that may touch the port. The port's modes treat them as
/// perfect conductors: the loss along the structure is solved in the volume, and the change
/// of the mode shape is of order |Z_s|/η0.
fn conductor_edges(
    problem: &FullWaveProblem,
    id: &str,
    port: &[[usize; 3]],
) -> Result<HashSet<[usize; 2]>, FullWaveError> {
    let port_nodes: HashSet<usize> = port.iter().flatten().copied().collect();
    let mut edges = HashSet::new();
    for surface in &problem.surfaces {
        let WaveBoundary::Impedance {
            surface_impedance_ohm,
        } = surface.boundary
        else {
            continue;
        };
        for &[a, b, c] in &surface.triangles {
            for edge in [[a, b], [b, c], [a, c]] {
                if !edge.iter().all(|n| port_nodes.contains(n)) {
                    continue;
                }
                if surface_impedance_ohm.norm() > GOOD_CONDUCTOR * ETA0_OHM {
                    return Err(FullWaveError::Unsupported(format!(
                        "wave port {id} touches a wall of surface impedance {surface_impedance_ohm} ohm; its modes are only available for good conductors (at most {:.1} ohm)",
                        GOOD_CONDUCTOR * ETA0_OHM
                    )));
                }
                edges.insert(edge_key(edge));
            }
        }
    }
    Ok(edges)
}

impl FaceSpace {
    pub fn build(
        problem: &FullWaveProblem,
        space: &WaveSpace,
        id: &str,
        triangles: &[[usize; 3]],
    ) -> Result<Self, FullWaveError> {
        let nodes = &problem.mesh.nodes;
        let walls = conductor_edges(problem, id, triangles)?;
        let mut inward: Option<([f64; 3], f64)> = None;
        let mut located = Vec::with_capacity(triangles.len());
        let mut grounded_nodes = HashSet::new();
        let mut seen = HashSet::new();
        let extent = triangles
            .iter()
            .flatten()
            .flat_map(|&n| nodes.get(n).copied().unwrap_or_default())
            .fold(0.0_f64, |m, v| m.max(v.abs()));
        for &triangle in triangles {
            let mut key = triangle;
            key.sort_unstable();
            if !seen.insert(key) {
                return Err(invalid(format!("wave port {id} lists a triangle twice")));
            }
            let adjacent = space.face_tets(triangle)?;
            let &[(tet, local_face)] = adjacent else {
                return Err(invalid(format!(
                    "wave port {id} must lie on the boundary of the mesh"
                )));
            };
            let corners = TET_FACES[local_face];
            let tet_nodes = problem.mesh.tets[tet];
            let x = corners.map(|c| nodes[tet_nodes[c]]);
            let e1: [f64; 3] = std::array::from_fn(|k| x[1][k] - x[0][k]);
            let e2: [f64; 3] = std::array::from_fn(|k| x[2][k] - x[0][k]);
            let normal = cross(e1, e2);
            let twice = dot(normal, normal).sqrt();
            let mut unit = normal.map(|v| v / twice);
            let apex = nodes[tet_nodes[local_face]];
            let toward: [f64; 3] = std::array::from_fn(|k| apex[k] - x[0][k]);
            if dot(unit, toward) < 0.0 {
                unit = unit.map(|v| -v);
            }
            let offset = dot(unit, x[0]);
            match inward {
                None => inward = Some((unit, offset)),
                Some((first, first_offset)) => {
                    if dot(first, unit) < 1.0 - 1e-9
                        || (offset - first_offset).abs() > 1e-7 * extent
                    {
                        return Err(invalid(format!("wave port {id} is not planar")));
                    }
                }
            }
            // The longitudinal field vanishes where the port meets a conductor: at both
            // ends of every eliminated edge that touches the face.
            for (e, pair) in TET_EDGES.iter().enumerate() {
                if space.dof_row[space.tet_dofs[tet][e]] == NOT_FREE
                    || walls.contains(&edge_key(pair.map(|c| tet_nodes[c])))
                {
                    grounded_nodes.extend(pair.map(|c| tet_nodes[c]));
                }
            }
            located.push((tet, local_face, corners, x, 0.5 * twice, unit));
        }
        let (inward, _) = inward.ok_or_else(|| invalid("a wave port needs triangles"))?;

        let mut trace_of_row = HashMap::new();
        let mut trace_rows = Vec::new();
        let mut wall_of_row = HashMap::new();
        let mut wall_rows = Vec::new();
        let mut nodal_of = HashMap::new();
        let mut out = Vec::with_capacity(located.len());
        for (tet, local_face, corners, x, area_m2, unit) in located {
            let tet_nodes = problem.mesh.tets[tet];
            let local_edge = |a: usize, b: usize| {
                TET_EDGES
                    .iter()
                    .position(|&[p, q]| (p, q) == (a.min(b), a.max(b)))
                    .expect("two corners of a tetrahedron span an edge")
            };
            let opposite = [
                local_edge(corners[1], corners[2]),
                local_edge(corners[0], corners[2]),
                local_edge(corners[0], corners[1]),
            ];
            let mut functions = opposite.to_vec();
            if space.order == 2 {
                functions.extend(opposite.map(|e| 6 + e));
                functions.extend([12 + 2 * local_face, 13 + 2 * local_face]);
            }
            let on_wall = opposite
                .map(|e| walls.contains(&edge_key(TET_EDGES[e].map(|corner| tet_nodes[corner]))));
            let mut wall = vec![NOT_FREE; functions.len()];
            let mut trace = Vec::with_capacity(functions.len());
            for (slot, function) in functions.into_iter().enumerate() {
                let row = space.dof_row[space.tet_dofs[tet][function]];
                // Slots 0-2 and 3-5 belong to the edges, 6 and 7 to the face.
                let index = if row == NOT_FREE {
                    NOT_FREE
                } else if slot < 6 && on_wall[slot % 3] {
                    wall[slot] = number_row(row, &mut wall_of_row, &mut wall_rows);
                    NOT_FREE
                } else {
                    number_row(row, &mut trace_of_row, &mut trace_rows)
                };
                trace.push((function, index));
            }
            let node_ids = corners.map(|c| tet_nodes[c]);
            let mut nodal = Vec::with_capacity(MAX_NODAL);
            let mut number = |key: (usize, usize), grounded: bool| {
                if grounded {
                    return NOT_FREE;
                }
                let next = nodal_of.len();
                *nodal_of.entry(key).or_insert(next)
            };
            for node in node_ids {
                nodal.push(number((node, node), grounded_nodes.contains(&node)));
            }
            if space.order == 2 {
                for (skip, edge) in opposite.into_iter().enumerate() {
                    let (a, b) = (node_ids[(skip + 1) % 3], node_ids[(skip + 2) % 3]);
                    let grounded =
                        on_wall[skip] || space.dof_row[space.tet_dofs[tet][edge]] == NOT_FREE;
                    nodal.push(number((a.min(b), a.max(b)), grounded));
                }
            }
            // ∇λ_i = n̂ × (x_k − x_j) / 2A for corners (i, j, k) counterclockwise about n̂.
            let area_normal = cross(
                std::array::from_fn(|k| x[1][k] - x[0][k]),
                std::array::from_fn(|k| x[2][k] - x[0][k]),
            );
            let ccw = dot(area_normal, unit).signum();
            let gradients = std::array::from_fn(|i| {
                let (j, k) = ((i + 1) % 3, (i + 2) % 3);
                let edge: [f64; 3] = std::array::from_fn(|a| x[k][a] - x[j][a]);
                cross(unit, edge).map(|v| ccw * v / (2.0 * area_m2))
            });
            out.push(FaceTriangle {
                tet,
                nodes: node_ids,
                corners,
                area_m2,
                gradients,
                trace,
                wall,
                nodal,
            });
        }
        if trace_rows.is_empty() {
            return Err(invalid(format!("wave port {id} is entirely conductor")));
        }
        Ok(Self {
            triangles: out,
            inward,
            trace_rows,
            wall_rows,
            nodal_count: nodal_of.len(),
        })
    }
}

/// Basis values of one triangle at a point: tangential trace vectors with their surface
/// curls, and nodal values with their gradients.
pub(super) struct FaceBasis {
    pub trace: [[f64; 3]; MAX_TRACE],
    pub trace_curl: [f64; MAX_TRACE],
    pub nodal: [f64; MAX_NODAL],
    pub nodal_gradient: [[f64; 3]; MAX_NODAL],
}

impl FaceSpace {
    pub fn basis(&self, space: &WaveSpace, triangle: &FaceTriangle, mu: &[f64; 3]) -> FaceBasis {
        let mut lambda = [0.0; 4];
        for (corner, value) in triangle.corners.iter().zip(mu) {
            lambda[*corner] = *value;
        }
        let (values, curls) = space.basis(triangle.tet, &lambda);
        let mut out = FaceBasis {
            trace: [[0.0; 3]; MAX_TRACE],
            trace_curl: [0.0; MAX_TRACE],
            nodal: [0.0; MAX_NODAL],
            nodal_gradient: [[0.0; 3]; MAX_NODAL],
        };
        for (slot, &(function, _)) in triangle.trace.iter().enumerate() {
            let normal = dot(values[function], self.inward);
            out.trace[slot] =
                std::array::from_fn(|k| values[function][k] - normal * self.inward[k]);
            out.trace_curl[slot] = dot(curls[function], self.inward);
        }
        let g = &triangle.gradients;
        out.nodal[..3].copy_from_slice(&mu[..3]);
        out.nodal_gradient[..3].copy_from_slice(&g[..3]);
        if triangle.nodal.len() == MAX_NODAL {
            for skip in 0..3 {
                let (a, b) = ((skip + 1) % 3, (skip + 2) % 3);
                out.nodal[3 + skip] = mu[a] * mu[b];
                out.nodal_gradient[3 + skip] =
                    std::array::from_fn(|k| mu[a] * g[b][k] + mu[b] * g[a][k]);
            }
        }
        out
    }
}
