//! Euclidean shape facts of a finished volume mesh, as a finite-volume solver reads them: the
//! dihedral angles of each tetrahedron and the face non-orthogonality distribution
//! (`runmat_meshing_core::face_non_orthogonality_degrees`). Diagnostic only; one pass over the
//! cells, no decision reads it.
use crate::cdt::DelaunayVolumeTopology;
use runmat_meshing_core::{
    cell_centroid, face_non_orthogonality_degrees, tetrahedron_face_centroid,
    FaceOrthogonalityAccumulator, FaceOrthogonalityReport,
};

#[derive(Clone, Copy, Debug, PartialEq)]
pub(in crate::cdt) struct EuclideanShapeReport {
    pub minimum_dihedral_degrees: f64,
    pub tetrahedra_below_2_degrees: usize,
    pub tetrahedra_below_5_degrees: usize,
    pub faces: FaceOrthogonalityReport,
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
    let centroids = cells.iter().map(cell_centroid).collect::<Vec<_>>();
    let mut minimum_dihedral_degrees = f64::INFINITY;
    let mut tetrahedra_below_2_degrees = 0;
    let mut tetrahedra_below_5_degrees = 0;
    let mut faces = FaceOrthogonalityAccumulator::with_capacity(2 * cells.len(), 0);
    for (index, (cell, points)) in topology.tetrahedra.iter().zip(&cells).enumerate() {
        let dihedral = crate::cdt::volume_quality::euclidean_minimum_dihedral_degrees(*points, 0);
        minimum_dihedral_degrees = minimum_dihedral_degrees.min(dihedral);
        tetrahedra_below_2_degrees += usize::from(dihedral < 2.0);
        tetrahedra_below_5_degrees += usize::from(dihedral < 5.0);
        for (opposite, neighbor) in cell.neighbors.iter().enumerate() {
            match *neighbor {
                Some(neighbor) if (neighbor as usize) < index => {}
                Some(neighbor) => {
                    if let Some(angle) = face_non_orthogonality_degrees(
                        points,
                        centroids[index],
                        opposite,
                        centroids[neighbor as usize],
                    ) {
                        faces.interior(angle);
                    }
                }
                None => {
                    let target = tetrahedron_face_centroid(points, opposite);
                    if let Some(angle) =
                        face_non_orthogonality_degrees(points, centroids[index], opposite, target)
                    {
                        faces.boundary(angle);
                    }
                }
            }
        }
    }
    EuclideanShapeReport {
        minimum_dihedral_degrees,
        tetrahedra_below_2_degrees,
        tetrahedra_below_5_degrees,
        faces: faces.finish(),
    }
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
