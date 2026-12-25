use super::super::{scene_from_topology, AnalysisFieldLocation, FieldData};
use crate::analysis::{AnalysisRenderMesh, AnalysisRenderTopology, AnalysisRenderTopologySource};

// witness: FEA-SHARED-OBSERVATIONS-001/governed_observation_corpus @
//   shared_infrastructure/canonical_mixed_topology/numerical_kernel;
//   boundary: A modal scene's displayed positions are invariant under eigenvector rescaling while
//   its original field values and scalar range remain intact. Synthetic scene only; no modal
//   accuracy, mesh convergence, publication closure, distributed evaluation or whole-task resource
//   claim.
#[test]
fn original_modal_vectors_keep_their_values_while_display_shape_is_normalization_invariant() {
    let topology = AnalysisRenderTopology {
        schema_version: "test".into(),
        source: AnalysisRenderTopologySource::AnalysisMesh,
        volume_element_count: 1,
        meshes: vec![AnalysisRenderMesh {
            mesh_id: "mesh".into(),
            vertices: vec![[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.0, 0.0, 0.1]],
            triangles: vec![[0, 1, 2]],
            regions: vec![],
            vertex_volume_node_indices: vec![Some(0), Some(1), Some(2)],
            triangle_volume_element_indices: vec![Some(0)],
            second_side: None,
        }],
    };
    let capture = |amplitude| {
        let field = FieldData::inline(
            AnalysisFieldLocation::Node,
            3,
            vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, amplitude, 0.0, 0.0],
            "modal.mode_shape.1",
            "1",
        )
        .mode_shape();
        let (scene, scale) = scene_from_topology(
            "run",
            &topology,
            Some(&field),
            Some(&field),
            "exaggerated",
            1.0,
            true,
        )
        .unwrap();
        assert_eq!(field.range(6, 3).unwrap(), [amplitude, 0.0, 0.0]);
        assert!(scale < 1.0);
        assert_eq!(
            scene
                .overlay
                .as_ref()
                .unwrap()
                .scalar_legend
                .as_ref()
                .unwrap()
                .maximum,
            amplitude
        );
        scene
    };
    let first = capture(7.0);
    let rescaled = capture(70.0);
    assert_eq!(first.chunks.len(), rescaled.chunks.len());
    for (first, rescaled) in first.chunks.iter().zip(&rescaled.chunks) {
        for (first, rescaled) in first.vertices.iter().zip(&rescaled.vertices) {
            for (first, rescaled) in first.position.iter().zip(&rescaled.position) {
                assert!((first - rescaled).abs() < 1e-7);
            }
        }
    }
    assert!(first.bounds.max.x < 0.02);
    assert!(first.bounds.max.z < 0.11);
}
