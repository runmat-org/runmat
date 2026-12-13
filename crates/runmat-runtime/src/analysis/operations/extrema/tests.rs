use super::super::point_test_support::{linear, point_fixture, PointFixture};
use super::*;
use runmat_meshing_core::ElementOrder;

fn request(fixture: &PointFixture, field_id: &str) -> AnalysisResultsExtremaRequest {
    AnalysisResultsExtremaRequest {
        run_id: fixture.run.run_id.clone(),
        field_id: field_id.to_string(),
        solver_mesh_artifact_path: Some(fixture.mesh_path.clone()),
        component: None,
        mode: None,
        region: None,
    }
}

fn nodal_extremes(
    nodes: &[[f64; 3]],
    keep: impl Fn(usize) -> bool,
) -> ((f64, usize), (f64, usize)) {
    let mut min = (f64::INFINITY, 0);
    let mut max = (f64::NEG_INFINITY, 0);
    for (index, node) in nodes.iter().enumerate().filter(|(index, _)| keep(*index)) {
        let value = linear(*node);
        if value < min.0 {
            min = (value, index);
        }
        if value > max.0 {
            max = (value, index);
        }
    }
    (min, max)
}

#[test]
fn extrema_of_a_nodal_field_with_and_without_a_region() {
    let fixture = point_fixture(ElementOrder::Tet10);
    let whole = analysis_results_extrema_op(
        &fixture.run,
        request(&fixture, "probe.temperature"),
        OperationContext::new(None, None),
    )
    .unwrap();
    assert_eq!(whole.operation, "fea.results_extrema");
    let whole = whole.data;
    let (min, max) = nodal_extremes(&fixture.nodes, |_| true);
    assert_eq!(whole.count, fixture.nodes.len());
    assert_eq!((whole.min.value, whole.min.node), (min.0, Some(min.1)));
    assert_eq!((whole.max.value, whole.max.node), (max.0, Some(max.1)));
    assert_eq!(whole.max.position_m, fixture.nodes[max.1]);

    // A boundary face region keeps that face's six nodes.
    let face = &fixture.mesh.topology.boundary_faces[0];
    let region = face.provenance[0].analysis_selection_id().unwrap();
    let face_nodes: Vec<usize> = face
        .node_ids
        .iter()
        .map(|id| {
            fixture
                .mesh
                .topology
                .nodes
                .iter()
                .position(|node| node.node_id == *id)
                .unwrap()
        })
        .collect();
    let mut on_face = request(&fixture, "probe.temperature");
    on_face.region = Some(region.clone());
    let restricted =
        analysis_results_extrema_op(&fixture.run, on_face, OperationContext::new(None, None))
            .unwrap()
            .data;
    let (min, max) = nodal_extremes(&fixture.nodes, |index| face_nodes.contains(&index));
    assert_eq!(restricted.count, face_nodes.len());
    assert_eq!(
        (restricted.min.value, restricted.min.node),
        (min.0, Some(min.1))
    );
    assert_eq!(
        (restricted.max.value, restricted.max.node),
        (max.0, Some(max.1))
    );

    // The solid region keeps everything.
    let solid = fixture.mesh.topology.volume_elements[0]
        .provenance
        .iter()
        .chain(std::iter::once(
            &fixture.mesh.topology.volume_elements[0].region_id,
        ))
        .find_map(|entity| entity.analysis_selection_id().ok())
        .unwrap();
    let mut in_solid = request(&fixture, "probe.temperature");
    in_solid.region = Some(solid);
    assert_eq!(
        analysis_results_extrema_op(&fixture.run, in_solid, OperationContext::new(None, None))
            .unwrap()
            .data,
        whole
    );

    let mut unknown = request(&fixture, "probe.temperature");
    unknown.region = Some(format!("persistent-entity:sha256:{}", "0".repeat(64)));
    assert_eq!(
        analysis_results_extrema_op(&fixture.run, unknown, OperationContext::new(None, None))
            .unwrap_err()
            .error_code,
        "RM.FEA.RESULTS_EXTREMA.REGION_NOT_FOUND"
    );
    let mut malformed = request(&fixture, "probe.temperature");
    malformed.region = Some("body".into());
    assert_eq!(
        analysis_results_extrema_op(&fixture.run, malformed, OperationContext::new(None, None))
            .unwrap_err()
            .error_code,
        "RM.FEA.RESULTS_EXTREMA.REGION_INVALID"
    );
}

#[test]
fn extrema_of_vector_element_and_integration_point_fields() {
    let fixture = point_fixture(ElementOrder::Tet4);
    let displacement = analysis_results_extrema_op(
        &fixture.run,
        request(&fixture, "probe.displacement"),
        OperationContext::new(None, None),
    )
    .unwrap()
    .data;
    // Magnitudes of (x, 2y, 1 - z) at the corners: 1, sqrt 2, sqrt 5, 0.
    assert_eq!(displacement.min.value, 0.0);
    assert_eq!(displacement.min.node, Some(3));
    assert!((displacement.max.value - 5.0_f64.sqrt()).abs() <= 1.0e-15);
    let mut all = request(&fixture, "probe.displacement");
    all.component = Some(AnalysisResultsComponent::Named(
        runmat_analysis_core::ObservationComponent::All,
    ));
    assert_eq!(
        analysis_results_extrema_op(&fixture.run, all, OperationContext::new(None, None))
            .unwrap_err()
            .error_code,
        "RM.FEA.RESULTS_EXTREMA.COMPONENT_INVALID"
    );
    let ip = analysis_results_extrema_op(
        &fixture.run,
        request(&fixture, "probe.ip_von_mises"),
        OperationContext::new(None, None),
    )
    .unwrap()
    .data;
    assert_eq!(ip.count, 4);
    assert_eq!((ip.min.value, ip.min.integration_point), (1.0, Some(0)));
    assert_eq!((ip.max.value, ip.max.integration_point), (6.0, Some(3)));
    assert_eq!(ip.max.element, Some(0));
    assert_eq!(ip.max.position_m, [0.25, 0.25, 0.25]);
    let stress = analysis_results_extrema_op(
        &fixture.run,
        request(&fixture, "probe.stress"),
        OperationContext::new(None, None),
    )
    .unwrap()
    .data;
    assert!((stress.max.value - 1.0e6).abs() <= 1.0e-6);
}

#[test]
fn saved_run_extrema_match_the_session_after_reopening() {
    let fixture = point_fixture(ElementOrder::Tet10);
    let session = analysis_results_extrema_op(
        &fixture.run,
        request(&fixture, "probe.displacement"),
        OperationContext::new(None, None),
    )
    .unwrap()
    .data;
    let root = fixture.save();
    let saved = analysis_results_extrema_by_run_id_op(
        request(&fixture, "probe.displacement"),
        OperationContext::new(None, None),
    )
    .unwrap()
    .data;
    assert_eq!(saved, session);
    storage::reset_artifact_store_for_tests();
    fixture.reopen(&root);
    let reopened = analysis_results_extrema_by_run_id_op(
        request(&fixture, "probe.displacement"),
        OperationContext::new(None, None),
    )
    .unwrap()
    .data;
    assert_eq!(reopened, session);
}
