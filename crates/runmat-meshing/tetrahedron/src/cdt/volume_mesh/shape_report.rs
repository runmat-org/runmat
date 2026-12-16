//! Euclidean shape facts of a finished volume mesh, as a finite-volume solver reads them: the
//! dihedral angles of each tetrahedron and the non-orthogonality of each interior face (the angle
//! between the face normal and the line joining the two cell centroids). Diagnostic only; one
//! pass over the cells, no decision reads it.
use crate::cdt::DelaunayVolumeTopology;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(in crate::cdt) struct EuclideanShapeReport {
    pub minimum_dihedral_degrees: f64,
    pub tetrahedra_below_2_degrees: usize,
    pub tetrahedra_below_5_degrees: usize,
    pub maximum_non_orthogonality_degrees: f64,
    pub faces_over_60_degrees: usize,
    pub faces_over_70_degrees: usize,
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
fn unit(a: [f64; 3]) -> Option<[f64; 3]> {
    let length = dot(a, a).sqrt();
    (length > 0.0 && length.is_finite()).then(|| a.map(|value| value / length))
}
fn centroid(points: &[[f64; 3]]) -> [f64; 3] {
    let scale = 1.0 / points.len() as f64;
    std::array::from_fn(|axis| points.iter().map(|point| point[axis]).sum::<f64>() * scale)
}

/// Outward unit normal of the face opposite `opposite`, when it is not degenerate.
fn face_normal(points: &[[f64; 3]; 4], opposite: usize) -> Option<[f64; 3]> {
    let face = (0..4)
        .filter(|index| *index != opposite)
        .collect::<Vec<_>>();
    let normal = cross(
        sub(points[face[1]], points[face[0]]),
        sub(points[face[2]], points[face[0]]),
    );
    let inward = sub(points[opposite], points[face[0]]);
    let normal = if dot(normal, inward) > 0.0 {
        normal.map(|value| -value)
    } else {
        normal
    };
    unit(normal)
}

pub(in crate::cdt) fn euclidean_shape_report(
    topology: &DelaunayVolumeTopology,
) -> EuclideanShapeReport {
    let point = |index: u32| {
        topology.nodes[index as usize]
            .coordinates_m
            .canonical_value()
    };
    let cells = topology
        .tetrahedra
        .iter()
        .map(|cell| cell.vertex_indices.map(point))
        .collect::<Vec<_>>();
    let centroids = cells.iter().map(|cell| centroid(cell)).collect::<Vec<_>>();
    let mut report = EuclideanShapeReport {
        minimum_dihedral_degrees: f64::INFINITY,
        tetrahedra_below_2_degrees: 0,
        tetrahedra_below_5_degrees: 0,
        maximum_non_orthogonality_degrees: 0.0,
        faces_over_60_degrees: 0,
        faces_over_70_degrees: 0,
    };
    for (index, (cell, points)) in topology.tetrahedra.iter().zip(&cells).enumerate() {
        let dihedral = crate::cdt::volume_quality::euclidean_minimum_dihedral_degrees(*points, 0);
        report.minimum_dihedral_degrees = report.minimum_dihedral_degrees.min(dihedral);
        report.tetrahedra_below_2_degrees += usize::from(dihedral < 2.0);
        report.tetrahedra_below_5_degrees += usize::from(dihedral < 5.0);
        for (opposite, neighbor) in cell.neighbors.iter().enumerate() {
            let Some(neighbor) = *neighbor else { continue };
            if (neighbor as usize) < index {
                continue;
            }
            let (Some(normal), Some(joining)) = (
                face_normal(points, opposite),
                unit(sub(centroids[neighbor as usize], centroids[index])),
            ) else {
                continue;
            };
            let angle = dot(normal, joining).clamp(-1.0, 1.0).acos().to_degrees();
            report.maximum_non_orthogonality_degrees =
                report.maximum_non_orthogonality_degrees.max(angle);
            report.faces_over_60_degrees += usize::from(angle > 60.0);
            report.faces_over_70_degrees += usize::from(angle > 70.0);
        }
    }
    report
}

#[cfg(test)]
mod tests {
    use crate::cdt::volume_quality::euclidean_minimum_dihedral_degrees as minimum;

    #[test]
    fn regular_tetrahedron_dihedral_is_arccos_one_third() {
        let points = [
            [1.0, 1.0, 1.0],
            [1.0, -1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0],
        ];
        let expected = (1.0_f64 / 3.0).acos().to_degrees();
        assert!((minimum(points, 0) - expected).abs() < 1e-9);
    }

    #[test]
    fn flat_sliver_has_a_small_dihedral() {
        let points = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.01],
            [0.0, 1.0, 0.0],
        ];
        assert!(minimum(points, 0) < 2.0);
    }

    #[test]
    fn a_dihedral_between_two_surface_faces_is_not_counted() {
        // A wedge: corners 0 and 1 are close, so the angle along edge 2-3, between the faces
        // opposite corners 0 and 1, is the only small one.
        let points = [
            [0.5, 1.0, 0.0],
            [0.5, 1.0, 0.05],
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
        ];
        let all = minimum(points, 0);
        let surface = minimum(points, 0b0011);
        assert!(all < 3.0, "{all}");
        assert!(surface > 50.0, "{surface}");
        assert_eq!(minimum(points, 0b1111), 90.0);
    }
}
