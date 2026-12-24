//! Contact pressure on the exterior from nodal contact forces.
use super::model::SurfaceFace;
use super::tensor::{cross, norm, sub};

pub(super) struct SurfacePressure {
    faces: Vec<Vec<u32>>,
    /// Share of each nodal force that belongs to each face entry.
    share: Vec<Vec<f64>>,
    area: Vec<f64>,
    nodal_area: Vec<f64>,
}

impl SurfacePressure {
    pub fn new(faces: &[SurfaceFace], x: &[[f64; 3]]) -> Self {
        let mut nodal_area = vec![0.0; x.len()];
        let mut area = Vec::with_capacity(faces.len());
        // A six-node face splits into four triangles: a corner touches one, a midside three.
        let weight = |face: &SurfaceFace, local: usize| match (face.nodes.len(), local) {
            (6, 0..3) => 1.0 / 12.0,
            (6, _) => 0.25,
            _ => 1.0 / 3.0,
        };
        for face in faces {
            let [a, b, c] = [0, 1, 2].map(|i| x[face.nodes[i] as usize]);
            let value = 0.5 * norm(cross(sub(b, a), sub(c, a)));
            for (local, &node) in face.nodes.iter().enumerate() {
                nodal_area[node as usize] += weight(face, local) * value;
            }
            area.push(value);
        }
        let share = faces
            .iter()
            .zip(&area)
            .map(|(face, area)| {
                face.nodes
                    .iter()
                    .enumerate()
                    .map(|(local, &node)| weight(face, local) * area / nodal_area[node as usize])
                    .collect()
            })
            .collect();
        Self {
            faces: faces.iter().map(|face| face.nodes.clone()).collect(),
            share,
            area,
            nodal_area,
        }
    }

    /// Nodal pressure: the mean over each face, averaged back to its nodes. Lumped forces
    /// alternate between corners and midsides; the face mean does not.
    pub fn pressure(&self, force: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; force.len()];
        for ((nodes, share), area) in self.faces.iter().zip(&self.share).zip(&self.area) {
            let total: f64 = nodes
                .iter()
                .zip(share)
                .map(|(&node, share)| force[node as usize] * share)
                .sum();
            if total != 0.0 {
                for (&node, share) in nodes.iter().zip(share) {
                    out[node as usize] += total / area * share;
                }
            }
        }
        debug_assert_eq!(self.nodal_area.len(), force.len());
        out
    }
}
