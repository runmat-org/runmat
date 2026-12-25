//! A drawn view reads whole stored blocks of a field. Its values are the ones the public page
//! operation returns, and a damaged block stops the draw.
use super::*;
use crate::analysis::tests::{analysis_test_guard, sample_model};
use crate::analysis::{
    analysis_field_page_by_run_id_op, analysis_run_linear_static_with_options, AnalysisRenderMesh,
    AnalysisRenderTopologySource, AnalysisRunOptions, ANALYSIS_FIELD_DEFAULT_PAGE_SIZE,
};
use runmat_analysis_core::{
    AnalysisField, AnalysisFieldLayout, FieldLocation, ObservationQuantity,
};
use runmat_analysis_fea::ComputeBackend;

const RUN: &str = "run_stored_blocks";
const FIELD: &str = "probe.displacement";
/// Two full blocks and a partly filled third. A block isn't a whole number of nodes, so the
/// values of some nodes lie in two blocks.
const NODES: usize = (2 * FIELD_PAGE_VALUES + 15_000) / 3;

/// Nodes at both ends of the field and on both block boundaries, in no stored order, as three
/// triangles whose corners all start at the origin.
fn drawn_nodes() -> [usize; 9] {
    let split = [FIELD_PAGE_VALUES / 3, 2 * FIELD_PAGE_VALUES / 3];
    assert!(split
        .iter()
        .any(|node| node * 3 / FIELD_PAGE_VALUES != (node * 3 + 2) / FIELD_PAGE_VALUES));
    [
        NODES - 1,
        0,
        split[1],
        split[0] - 1,
        split[1] + 1,
        1,
        split[0],
        split[1] - 1,
        split[0] + 1,
    ]
}

fn draw() -> Result<Vec<[f32; 3]>, String> {
    let nodes = drawn_nodes();
    let topology = AnalysisRenderTopology {
        schema_version: "test".into(),
        source: AnalysisRenderTopologySource::AnalysisMesh,
        volume_element_count: 1,
        meshes: vec![AnalysisRenderMesh {
            mesh_id: "mesh".into(),
            vertices: vec![[0.0; 3]; nodes.len()],
            triangles: vec![[0, 1, 2], [3, 4, 5], [6, 7, 8]],
            regions: vec![],
            second_side: None,
            vertex_volume_node_indices: nodes.map(Some).to_vec(),
            triangle_volume_element_indices: vec![Some(0); 3],
        }],
    };
    let field = load_field(RUN, &AnalysisFieldSelection::new(FIELD, None))?;
    let (scene, _) = scene_from_topology(RUN, &topology, None, Some(&field), "true", 1.0, false)?;
    let vertices = scene.chunks.iter().flat_map(|chunk| &chunk.vertices);
    // The surface comes first, then its edge lines.
    let surface = vertices.take(nodes.len());
    Ok(surface.map(|vertex| vertex.position).collect())
}

/// The field's values of one node, from the public page operation.
fn paged(node: usize) -> [f32; 3] {
    [0, 1, 2].map(|component| {
        let index = node * 3 + component;
        let offset = index / ANALYSIS_FIELD_DEFAULT_PAGE_SIZE * ANALYSIS_FIELD_DEFAULT_PAGE_SIZE;
        let options = AnalysisFieldRequestOptions {
            offset: Some(offset),
            limit: Some(usize::MAX),
        };
        let page = analysis_field_page_by_run_id_op(
            RUN,
            AnalysisFieldSelection::new(FIELD, None),
            options,
            OperationContext::new(None, None),
        )
        .unwrap()
        .data;
        assert!(page.count <= ANALYSIS_FIELD_DEFAULT_PAGE_SIZE);
        page_real_values(page.values)[index - offset] as f32
    })
}

#[test]
fn a_view_draws_the_paged_values_across_stored_blocks_and_refuses_a_damaged_block() {
    let _host = analysis_test_guard();
    let directory = tempfile::tempdir().unwrap();
    let root = directory.path().join("results");
    let mut run = analysis_run_linear_static_with_options(
        &sample_model(),
        ComputeBackend::Cpu,
        AnalysisRunOptions::default(),
        OperationContext::new(None, None),
    )
    .unwrap()
    .data;
    run.run_id = RUN.into();
    run.run.fields = vec![AnalysisField::host_f64(
        FIELD,
        AnalysisFieldLayout::vector3(ObservationQuantity::Displacement, FieldLocation::Node),
        vec![NODES, 3],
        (0..NODES * 3).map(|index| index as f64 + 0.25).collect(),
    )];
    let store = storage::FilesystemAnalysisArtifactStore::new(root.clone());
    storage::AnalysisArtifactStore::persist_run(&store, &run).unwrap();
    storage::configure_artifact_store(storage::AnalysisArtifactStoreConfig::Filesystem {
        root: root.clone(),
    })
    .unwrap();

    assert_eq!(draw().unwrap(), drawn_nodes().map(paged));

    let record = std::fs::read(root.join("runs").join(format!("{RUN}.json"))).unwrap();
    let record: serde_json::Value = serde_json::from_slice(&record).unwrap();
    let chunks = record["fields"][0]["manifest"]["chunks"]
        .as_array()
        .unwrap();
    assert_eq!(chunks.len(), 3);
    for chunk in chunks {
        let digest = chunk["digest"].as_str().unwrap();
        let path = root
            .join("objects")
            .join(digest.strip_prefix("sha256:").unwrap());
        let saved = std::fs::read(&path).unwrap();
        let mut damaged = saved.clone();
        damaged[100] ^= 1;
        std::fs::write(&path, damaged).unwrap();
        let error = draw().unwrap_err();
        assert!(
            error.contains("differs from its content address"),
            "{error}"
        );
        std::fs::write(&path, saved).unwrap();
    }
    assert!(draw().is_ok());
}
