use super::super::{scene_from_topology, AnalysisFieldLocation, FieldData};
use super::present_mode_amplitude;
use crate::analysis::{AnalysisRenderMesh, AnalysisRenderTopology, AnalysisRenderTopologySource};

fn triangle() -> AnalysisRenderTopology {
    AnalysisRenderTopology {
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
    }
}

// A mass-normalized eigenvector (published with unit "1") peaks at 7.0; the live view's
// legend reads its relative amplitude, 0 to 1, as the snapshot poster does, never
// "0 – 7.0" or a length.
#[test]
fn a_mode_shape_legend_reads_relative_amplitude_not_metres() {
    let field = FieldData::inline(
        AnalysisFieldLocation::Node,
        3,
        vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 7.0, 0.0, 0.0],
        "structural.displacement",
        "1",
    )
    .mode_shape();
    let (mut scene, _) = scene_from_topology(
        "run",
        &triangle(),
        Some(&field),
        Some(&field),
        "exaggerated",
        1.0,
        false,
    )
    .unwrap();
    let overlay = scene.overlay.as_mut().unwrap();
    present_mode_amplitude(overlay, &field, None).unwrap();
    let legend = overlay.scalar_legend.as_ref().unwrap();
    assert_eq!(legend.label, "Mode 1 relative amplitude");
    assert_eq!(legend.unit, "relative");
    assert_eq!((legend.minimum, legend.maximum), (0.0, 1.0));
    assert!(legend.limit.is_none() && legend.note.is_none());
}
