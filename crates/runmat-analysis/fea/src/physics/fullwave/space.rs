//! Degree-of-freedom space of the full-wave solver: global edge and face numbering, the
//! shared Nédélec frame per tetrahedron, PEC elimination, element geometry and the
//! quadrature rules.
use super::{invalid, FullWaveError, FullWaveProblem, PortSupport, WaveBoundary};
use crate::topology::nedelec::{self, NedelecFrame, TET_EDGES, TET_FACES};
use std::collections::HashMap;

pub(super) const NOT_FREE: usize = usize::MAX;

#[derive(Debug, Clone, Copy)]
pub(super) struct TetGeometry {
    pub corners: [[f64; 3]; 4],
    pub gradients: [[f64; 3]; 4],
    pub volume_m3: f64,
}

impl TetGeometry {
    pub fn new(corners: [[f64; 3]; 4]) -> Result<Self, FullWaveError> {
        let d = |i: usize| -> [f64; 3] { std::array::from_fn(|a| corners[i][a] - corners[0][a]) };
        let (d1, d2, d3) = (d(1), d(2), d(3));
        let det = dot(d1, cross(d2, d3));
        if !det.is_finite() || det.abs() < 1e-300 {
            return Err(invalid("degenerate tetrahedron"));
        }
        let g1 = cross(d2, d3).map(|v| v / det);
        let g2 = cross(d3, d1).map(|v| v / det);
        let g3 = cross(d1, d2).map(|v| v / det);
        let g0 = std::array::from_fn(|a| -g1[a] - g2[a] - g3[a]);
        Ok(Self {
            corners,
            gradients: [g0, g1, g2, g3],
            volume_m3: det.abs() / 6.0,
        })
    }

    pub fn position(&self, lambda: &[f64; 4]) -> [f64; 3] {
        std::array::from_fn(|a| (0..4).map(|i| lambda[i] * self.corners[i][a]).sum())
    }
}

/// Face index and the (tetrahedron, local face) pairs that share the face.
type FaceEntry = (usize, Vec<(usize, usize)>);

pub(super) struct WaveSpace {
    pub order: usize,
    pub basis_count: usize,
    pub edge_count: usize,
    edges: HashMap<[usize; 2], usize>,
    /// Sorted node triple -> (face index, adjacent tets with their local face).
    faces: HashMap<[usize; 3], FaceEntry>,
    pub frames: Vec<NedelecFrame>,
    pub geometry: Vec<TetGeometry>,
    /// Global DOF per local basis function (first `basis_count` entries used).
    pub tet_dofs: Vec<[usize; 20]>,
    /// Global DOF -> row of the reduced system, or NOT_FREE when eliminated.
    pub dof_row: Vec<usize>,
    free: usize,
}

fn sorted2(a: usize, b: usize) -> [usize; 2] {
    if a < b {
        [a, b]
    } else {
        [b, a]
    }
}

fn sorted3(mut t: [usize; 3]) -> [usize; 3] {
    t.sort_unstable();
    t
}

impl WaveSpace {
    pub fn build(problem: &FullWaveProblem) -> Result<Self, FullWaveError> {
        let mesh = &problem.mesh;
        if !matches!(problem.element_order, 1 | 2) {
            return Err(FullWaveError::Unsupported(format!(
                "Nédélec order {} (supported: 1, 2)",
                problem.element_order
            )));
        }
        if mesh.tets.is_empty() || mesh.tet_material.len() != mesh.tets.len() {
            return Err(invalid("mesh needs one material index per tetrahedron"));
        }
        if mesh
            .tet_material
            .iter()
            .any(|&m| m >= problem.materials.len())
        {
            return Err(invalid("tetrahedron references a missing material"));
        }
        let order = problem.element_order;
        let basis_count = nedelec::nedelec_dimension(order);
        let mut edges = HashMap::new();
        let mut faces: HashMap<[usize; 3], FaceEntry> = HashMap::new();
        let mut frames = Vec::with_capacity(mesh.tets.len());
        let mut geometry = Vec::with_capacity(mesh.tets.len());
        let mut local_entities = Vec::with_capacity(mesh.tets.len());
        for (t, tet) in mesh.tets.iter().enumerate() {
            if tet.iter().any(|&n| n >= mesh.nodes.len()) {
                return Err(invalid("tetrahedron references a missing node"));
            }
            geometry.push(TetGeometry::new(tet.map(|n| mesh.nodes[n]))?);
            frames.push(NedelecFrame::from_keys(tet));
            let mut edge_ids = [0usize; 6];
            for (e, [a, b]) in TET_EDGES.iter().copied().enumerate() {
                let next = edges.len();
                edge_ids[e] = *edges.entry(sorted2(tet[a], tet[b])).or_insert(next);
            }
            let mut face_ids = [0usize; 4];
            for (f, corners) in TET_FACES.iter().enumerate() {
                let key = sorted3(corners.map(|c| tet[c]));
                let next = faces.len();
                let entry = faces.entry(key).or_insert((next, Vec::new()));
                if entry.1.len() == 2 {
                    return Err(invalid("a face is shared by more than two tetrahedra"));
                }
                entry.1.push((t, f));
                face_ids[f] = entry.0;
            }
            local_entities.push((edge_ids, face_ids));
        }
        let edge_count = edges.len();
        let tet_dofs = local_entities
            .iter()
            .map(|(edge_ids, face_ids)| {
                let mut dofs = [NOT_FREE; 20];
                for e in 0..6 {
                    dofs[e] = edge_ids[e];
                    if order == 2 {
                        dofs[6 + e] = edge_count + edge_ids[e];
                    }
                }
                if order == 2 {
                    for f in 0..4 {
                        dofs[12 + 2 * f] = 2 * edge_count + 2 * face_ids[f];
                        dofs[13 + 2 * f] = 2 * edge_count + 2 * face_ids[f] + 1;
                    }
                }
                dofs
            })
            .collect();
        let dof_total = if order == 1 {
            edge_count
        } else {
            2 * edge_count + 2 * faces.len()
        };
        let mut space = Self {
            order,
            basis_count,
            edge_count,
            edges,
            faces,
            frames,
            geometry,
            tet_dofs,
            dof_row: vec![0; dof_total],
            free: 0,
        };
        let mut eliminated = vec![false; dof_total];
        for &[a, b] in &problem.pec_edges {
            space.eliminate_edge(a, b, &mut eliminated)?;
        }
        for surface in &problem.surfaces {
            if surface.boundary == WaveBoundary::Pec {
                for &tri in &surface.triangles {
                    space.eliminate_face(tri, &mut eliminated)?;
                }
            }
        }
        for &t in &problem.pec_tets {
            let tet = *mesh
                .tets
                .get(t)
                .ok_or_else(|| invalid("PEC tetrahedron index"))?;
            for corners in TET_FACES {
                space.eliminate_face(corners.map(|c| tet[c]), &mut eliminated)?;
            }
        }
        let mut free = 0;
        for (dof, row) in space.dof_row.iter_mut().enumerate() {
            if eliminated[dof] {
                *row = NOT_FREE;
            } else {
                *row = free;
                free += 1;
            }
        }
        space.free = free;
        for port in &problem.ports {
            if let PortSupport::Volume(tets) = &port.support {
                if tets.iter().any(|&t| t >= mesh.tets.len()) {
                    return Err(invalid(format!(
                        "port {} references a missing tetrahedron",
                        port.id
                    )));
                }
            }
        }
        Ok(space)
    }

    fn eliminate_edge(&self, a: usize, b: usize, out: &mut [bool]) -> Result<(), FullWaveError> {
        let edge = *self
            .edges
            .get(&sorted2(a, b))
            .ok_or_else(|| invalid("PEC edge is not a mesh edge"))?;
        out[edge] = true;
        if self.order == 2 {
            out[self.edge_count + edge] = true;
        }
        Ok(())
    }

    fn eliminate_face(&self, tri: [usize; 3], out: &mut [bool]) -> Result<(), FullWaveError> {
        let face = self.face_index(tri)?;
        for (a, b) in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[0], tri[2])] {
            self.eliminate_edge(a, b, out)?;
        }
        if self.order == 2 {
            out[2 * self.edge_count + 2 * face] = true;
            out[2 * self.edge_count + 2 * face + 1] = true;
        }
        Ok(())
    }

    /// Pairs of tetrahedra that share a face, in no particular order.
    pub fn face_pairs(&self) -> impl Iterator<Item = [usize; 2]> + '_ {
        self.faces
            .values()
            .filter_map(|(_, sides)| match sides[..] {
                [(a, _), (b, _)] => Some([a, b]),
                _ => None,
            })
    }

    pub fn face_index(&self, tri: [usize; 3]) -> Result<usize, FullWaveError> {
        self.faces
            .get(&sorted3(tri))
            .map(|(index, _)| *index)
            .ok_or_else(|| invalid("surface triangle is not a mesh face"))
    }

    /// Tetrahedra adjacent to a triangle with the local index of the shared face.
    pub fn face_tets(&self, tri: [usize; 3]) -> Result<&[(usize, usize)], FullWaveError> {
        self.faces
            .get(&sorted3(tri))
            .map(|(_, tets)| tets.as_slice())
            .ok_or_else(|| invalid("surface triangle is not a mesh face"))
    }

    pub fn free_count(&self) -> usize {
        self.free
    }

    /// Basis values and curls of tetrahedron `t` at barycentric point `lambda`.
    pub fn basis(&self, t: usize, lambda: &[f64; 4]) -> ([[f64; 3]; 20], [[f64; 3]; 20]) {
        let mut values = [[0.0; 3]; 20];
        let mut curls = [[0.0; 3]; 20];
        nedelec::evaluate(
            &self.frames[t],
            self.order,
            lambda,
            &self.geometry[t].gradients,
            &mut values,
            &mut curls,
        );
        (values, curls)
    }
}

pub(super) fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub(super) fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Gauss–Legendre nodes and weights on [0, 1].
fn gauss_unit(n: usize) -> Vec<(f64, f64)> {
    let table: &[(f64, f64)] = match n {
        2 => &[
            (-0.577_350_269_189_625_8, 1.0),
            (0.577_350_269_189_625_8, 1.0),
        ],
        3 => &[
            (-0.774_596_669_241_483_4, 5.0 / 9.0),
            (0.0, 8.0 / 9.0),
            (0.774_596_669_241_483_4, 5.0 / 9.0),
        ],
        _ => &[
            (-0.861_136_311_594_052_6, 0.347_854_845_137_453_9),
            (-0.339_981_043_584_856_3, 0.652_145_154_862_546_1),
            (0.339_981_043_584_856_3, 0.652_145_154_862_546_1),
            (0.861_136_311_594_052_6, 0.347_854_845_137_453_9),
        ],
    };
    table
        .iter()
        .map(|&(x, w)| (0.5 * (x + 1.0), 0.5 * w))
        .collect()
}

/// Collapsed-coordinate (Duffy) tetrahedron rule: barycentric points and weights that sum
/// to 1 (multiply by the volume). With n Gauss points per direction it is exact for
/// polynomials of degree 2n − 3 on the tetrahedron.
pub(super) fn tet_rule(n: usize) -> Vec<([f64; 4], f64)> {
    let g = gauss_unit(n);
    let mut rule = Vec::with_capacity(n * n * n);
    for &(u, wu) in &g {
        for &(v, wv) in &g {
            for &(w, ww) in &g {
                let x = u;
                let y = v * (1.0 - u);
                let z = w * (1.0 - u) * (1.0 - v);
                let weight = 6.0 * wu * wv * ww * (1.0 - u) * (1.0 - u) * (1.0 - v);
                rule.push(([1.0 - x - y - z, x, y, z], weight));
            }
        }
    }
    rule
}

/// Collapsed triangle rule: barycentric points and weights summing to 1.
pub(super) fn triangle_rule(n: usize) -> Vec<([f64; 3], f64)> {
    let g = gauss_unit(n);
    let mut rule = Vec::with_capacity(n * n);
    for &(u, wu) in &g {
        for &(v, wv) in &g {
            let x = u;
            let y = v * (1.0 - u);
            rule.push(([1.0 - x - y, x, y], 2.0 * wu * wv * (1.0 - u)));
        }
    }
    rule
}

/// Lift a triangle-barycentric point on local face `face` of a tetrahedron whose face
/// corners (in mesh-node order) are `tri`, into the tetrahedron's barycentrics.
pub(super) fn lift_to_tet(tet: &[usize; 4], tri: &[usize; 3], mu: &[f64; 3]) -> [f64; 4] {
    let mut lambda = [0.0; 4];
    for (k, node) in tri.iter().enumerate() {
        let corner = tet
            .iter()
            .position(|n| n == node)
            .expect("face node in its tetrahedron");
        lambda[corner] = mu[k];
    }
    lambda
}
