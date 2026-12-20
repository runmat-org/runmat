//! Face non-orthogonality of a linear tetrahedral mesh, as a cell-centred finite-volume solver
//! reads it. For an interior face the angle is between the face normal and the line joining the
//! two cell centroids; for a boundary face it is between the outward normal and the line from the
//! cell centroid to the face centroid. Zero is an orthogonal face. A finite-volume flux across a
//! face needs a correction that grows with the tangent of this angle, so faces near 90 degrees
//! dominate the error of a flow solve.
//!
//! The mesher's non-orthogonality cap, its log line and the `mesh.quality` report all read this
//! one definition.
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Distribution of face non-orthogonality over one tetrahedral mesh, in degrees.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FaceOrthogonalityReport {
    pub interior_faces: u64,
    pub boundary_faces: u64,
    /// Largest interior-face angle (zero without interior faces).
    pub maximum_degrees: f64,
    /// Nearest-rank 99th and 99.9th percentiles of the interior-face angles.
    pub p99_degrees: f64,
    pub p999_degrees: f64,
    pub faces_over_60_degrees: u64,
    pub faces_over_70_degrees: u64,
    /// Largest and 99th-percentile boundary-face angles.
    pub maximum_boundary_degrees: f64,
    pub p99_boundary_degrees: f64,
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

/// Centroid of a tetrahedron.
pub fn cell_centroid(cell: &[[f64; 3]; 4]) -> [f64; 3] {
    std::array::from_fn(|axis| {
        0.25 * (cell[0][axis] + cell[1][axis] + cell[2][axis] + cell[3][axis])
    })
}

/// Centroid of the face of `cell` opposite corner `opposite`.
pub fn tetrahedron_face_centroid(cell: &[[f64; 3]; 4], opposite: usize) -> [f64; 3] {
    let mut sum = [0.0; 3];
    for (corner, point) in cell.iter().enumerate() {
        if corner != opposite {
            for axis in 0..3 {
                sum[axis] += point[axis];
            }
        }
    }
    sum.map(|value| value / 3.0)
}

/// Angle in degrees between the outward normal of the face of `cell` opposite corner `opposite`
/// and the vector from the cell centroid to `target`: the neighbouring cell's centroid for an
/// interior face, the face centroid for a boundary face. `None` for a degenerate face or a
/// target at the centroid.
pub fn face_non_orthogonality_degrees(
    cell: &[[f64; 3]; 4],
    centroid: [f64; 3],
    opposite: usize,
    target: [f64; 3],
) -> Option<f64> {
    let [a, b, c] = match opposite {
        0 => [cell[1], cell[2], cell[3]],
        1 => [cell[0], cell[2], cell[3]],
        2 => [cell[0], cell[1], cell[3]],
        _ => [cell[0], cell[1], cell[2]],
    };
    let mut normal = cross(sub(b, a), sub(c, a));
    if dot(normal, sub(cell[opposite], a)) > 0.0 {
        normal = normal.map(|value| -value);
    }
    let joining = sub(target, centroid);
    let scale = (dot(normal, normal) * dot(joining, joining)).sqrt();
    (scale > 0.0 && scale.is_finite()).then(|| {
        (dot(normal, joining) / scale)
            .clamp(-1.0, 1.0)
            .acos()
            .to_degrees()
    })
}

/// Collects face angles and summarizes them. Percentiles are order independent, so a parallel or
/// reordered traversal gives the same report.
#[derive(Debug, Default)]
pub struct FaceOrthogonalityAccumulator {
    interior: Vec<f64>,
    boundary: Vec<f64>,
}

impl FaceOrthogonalityAccumulator {
    pub fn with_capacity(interior: usize, boundary: usize) -> Self {
        Self {
            interior: Vec::with_capacity(interior),
            boundary: Vec::with_capacity(boundary),
        }
    }
    pub fn interior(&mut self, degrees: f64) {
        self.interior.push(degrees);
    }
    pub fn boundary(&mut self, degrees: f64) {
        self.boundary.push(degrees);
    }
    pub fn finish(mut self) -> FaceOrthogonalityReport {
        self.interior.sort_unstable_by(f64::total_cmp);
        self.boundary.sort_unstable_by(f64::total_cmp);
        let over = |limit: f64| self.interior.iter().filter(|angle| **angle > limit).count() as u64;
        FaceOrthogonalityReport {
            interior_faces: self.interior.len() as u64,
            boundary_faces: self.boundary.len() as u64,
            maximum_degrees: self.interior.last().copied().unwrap_or(0.0),
            p99_degrees: nearest_rank(&self.interior, 0.99),
            p999_degrees: nearest_rank(&self.interior, 0.999),
            faces_over_60_degrees: over(60.0),
            faces_over_70_degrees: over(70.0),
            maximum_boundary_degrees: self.boundary.last().copied().unwrap_or(0.0),
            p99_boundary_degrees: nearest_rank(&self.boundary, 0.99),
        }
    }
}

fn nearest_rank(sorted: &[f64], quantile: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let rank = (quantile * sorted.len() as f64).ceil() as usize;
    sorted[rank.clamp(1, sorted.len()) - 1]
}

/// Face non-orthogonality of a tetrahedral mesh given as corner indices into `points`. Faces are
/// matched by their sorted corner indices; a face seen once is a boundary face. Cells with an
/// index outside `points` are skipped.
pub fn tetrahedron_face_orthogonality(
    points: &[[f64; 3]],
    cells: &[[u32; 4]],
) -> FaceOrthogonalityReport {
    let corners = |cell: &[u32; 4]| -> Option<[[f64; 3]; 4]> {
        let mut out = [[0.0; 3]; 4];
        for (slot, index) in cell.iter().enumerate() {
            out[slot] = *points.get(*index as usize)?;
        }
        Some(out)
    };
    let geometry = cells
        .iter()
        .map(|cell| corners(cell).map(|points| (points, cell_centroid(&points))))
        .collect::<Vec<_>>();
    let mut first_seen = HashMap::<[u32; 3], (usize, usize)>::with_capacity(2 * cells.len());
    let mut accumulator = FaceOrthogonalityAccumulator::with_capacity(2 * cells.len(), 0);
    for (index, cell) in cells.iter().enumerate() {
        let Some((points, centroid)) = geometry[index] else {
            continue;
        };
        for opposite in 0..4 {
            let mut key = [0_u32; 3];
            let mut slot = 0;
            for (corner, vertex) in cell.iter().enumerate() {
                if corner != opposite {
                    key[slot] = *vertex;
                    slot += 1;
                }
            }
            key.sort_unstable();
            match first_seen.remove(&key) {
                Some((other, _)) => {
                    let Some((_, other_centroid)) = geometry[other] else {
                        continue;
                    };
                    if let Some(angle) =
                        face_non_orthogonality_degrees(&points, centroid, opposite, other_centroid)
                    {
                        accumulator.interior(angle);
                    }
                }
                None => {
                    first_seen.insert(key, (index, opposite));
                }
            }
        }
    }
    for (index, opposite) in first_seen.into_values() {
        let Some((points, centroid)) = geometry[index] else {
            continue;
        };
        let target = tetrahedron_face_centroid(&points, opposite);
        if let Some(angle) = face_non_orthogonality_degrees(&points, centroid, opposite, target) {
            accumulator.boundary(angle);
        }
    }
    accumulator.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn regular_neighbours_share_an_orthogonal_face() {
        // Two regular tetrahedra mirrored across their shared face.
        let points = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.5, 3.0_f64.sqrt() / 2.0, 0.0],
            [0.5, 3.0_f64.sqrt() / 6.0, (2.0_f64 / 3.0).sqrt()],
            [0.5, 3.0_f64.sqrt() / 6.0, -(2.0_f64 / 3.0).sqrt()],
        ];
        let report = tetrahedron_face_orthogonality(&points, &[[0, 1, 2, 3], [0, 2, 1, 4]]);
        assert_eq!(report.interior_faces, 1);
        assert_eq!(report.boundary_faces, 6);
        assert!(report.maximum_degrees < 1e-9, "{report:?}");
        assert!(report.maximum_boundary_degrees < 1e-9, "{report:?}");
    }

    #[test]
    fn a_sheared_neighbour_is_non_orthogonal() {
        let points = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.2, 0.2, 1.0],
            [3.0, 3.0, -0.2],
        ];
        let report = tetrahedron_face_orthogonality(&points, &[[0, 1, 2, 3], [0, 2, 1, 4]]);
        assert_eq!(report.interior_faces, 1);
        assert!(report.maximum_degrees > 60.0, "{report:?}");
        assert_eq!(report.faces_over_60_degrees, 1);
        assert_eq!(report.p99_degrees, report.maximum_degrees);
    }

    #[test]
    fn nearest_rank_percentiles() {
        let mut accumulator = FaceOrthogonalityAccumulator::default();
        for angle in 1..=1000 {
            accumulator.interior(angle as f64 / 10.0);
        }
        let report = accumulator.finish();
        assert_eq!(report.p99_degrees, 99.0);
        assert_eq!(report.p999_degrees, 99.9);
        assert_eq!(report.maximum_degrees, 100.0);
        assert_eq!(report.faces_over_70_degrees, 300);
    }
}
