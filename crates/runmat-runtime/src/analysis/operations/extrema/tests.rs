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
    // The same question for one face, which keeps six of the ten nodes.
    let mut on_face = request(&fixture, "probe.temperature");
    on_face.region = Some(
        fixture.mesh.topology.boundary_faces[0].provenance[0]
            .analysis_selection_id()
            .unwrap(),
    );
    let face = analysis_results_extrema_op(
        &fixture.run,
        on_face.clone(),
        OperationContext::new(None, None),
    )
    .unwrap()
    .data;
    assert_eq!(face.count, 6);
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
    let reopened_face =
        analysis_results_extrema_by_run_id_op(on_face, OperationContext::new(None, None))
            .unwrap()
            .data;
    assert_eq!(reopened_face, face);
}

/// One element's stored stress, strain and a node vector as `statistic` (`None`: a state).
fn statistic_fixture(statistic: Option<runmat_analysis_core::FieldStatistic>) -> PointFixture {
    use runmat_analysis_core::{AnalysisFieldLayout, FieldLocation, ObservationQuantity};
    let mut fixture = point_fixture(ElementOrder::Tet4);
    let field = |id: &str, mut layout: AnalysisFieldLayout, shape: Vec<usize>, values| {
        layout.statistic = statistic;
        AnalysisField::host_f64(id, layout, shape, values)
    };
    let tensor =
        |quantity| AnalysisFieldLayout::symmetric_tensor3(quantity, FieldLocation::Element);
    let nodes = fixture.nodes.len();
    fixture.run.run.fields = vec![
        field(
            "probe.stress",
            tensor(ObservationQuantity::Stress),
            vec![1, 6],
            vec![5.0e6, 5.0e6, 1.0e6, 2.0e6, 3.0e6, 4.0e6],
        ),
        field(
            "probe.strain",
            tensor(ObservationQuantity::Strain),
            vec![1, 6],
            vec![5.0e-5, 5.0e-5, 1.0e-5, 2.0e-5, 3.0e-5, 4.0e-5],
        ),
        field(
            "probe.displacement",
            AnalysisFieldLayout::vector3(ObservationQuantity::Displacement, FieldLocation::Node),
            vec![nodes, 3],
            [3.0, 4.0, 12.0].repeat(nodes),
        ),
    ];
    fixture
}

fn maximum(
    fixture: &PointFixture,
    field_id: &str,
    component: Option<AnalysisResultsComponent>,
) -> Result<f64, OperationErrorEnvelope> {
    let mut request = request(fixture, field_id);
    request.component = component;
    analysis_results_extrema_op(&fixture.run, request, OperationContext::new(None, None))
        .map(|found| found.data.max.value)
}

#[test]
fn a_statistic_of_a_tensor_has_components_but_no_invariants() {
    use runmat_analysis_core::{FieldStatistic, ObservationComponent as C};
    use AnalysisResultsComponent::{Index, Named};
    let invariants = [
        (C::VonMises, "von Mises stress", "equivalent strain"),
        (
            C::MaximumPrincipal,
            "maximum principal stress",
            "maximum principal strain",
        ),
        (
            C::MinimumPrincipal,
            "minimum principal stress",
            "minimum principal strain",
        ),
        (
            C::Trace,
            "the trace of the stress",
            "the trace of the strain",
        ),
        (C::Hydrostatic, "hydrostatic stress", "hydrostatic strain"),
    ];
    let message = |asked: &str| {
        format!(
            "RunMat can't work out {asked} from this field, because its components were combined separately and have no signs. Choose one of the six components."
        )
    };
    for statistic in [
        FieldStatistic::ComponentMagnitudeEnvelope,
        FieldStatistic::RootMeanSquare,
        FieldStatistic::Variance,
    ] {
        let fixture = statistic_fixture(Some(statistic));
        for (field, default) in [
            ("probe.stress", "von Mises stress"),
            ("probe.strain", "equivalent strain"),
        ] {
            let refused = maximum(&fixture, field, None).unwrap_err();
            assert_eq!(
                refused.error_code,
                "RM.FEA.RESULTS_EXTREMA.COMPONENT_REQUIRED"
            );
            assert_eq!(refused.message, message(default));
        }
        for (component, stress, strain) in invariants {
            for (field, asked) in [("probe.stress", stress), ("probe.strain", strain)] {
                let refused = maximum(&fixture, field, Some(Named(component))).unwrap_err();
                assert_eq!(
                    refused.error_code,
                    "RM.FEA.RESULTS_EXTREMA.COMPONENT_INVALID"
                );
                assert_eq!(refused.message, message(asked));
            }
        }
        // The published order of the six entries.
        for (index, (entry, value)) in [
            ("xx", 5.0e6),
            ("yy", 5.0e6),
            ("zz", 1.0e6),
            ("yz", 2.0e6),
            ("xz", 3.0e6),
            ("xy", 4.0e6),
        ]
        .into_iter()
        .enumerate()
        {
            let read = maximum(&fixture, "probe.stress", Some(Index(index))).unwrap();
            assert_eq!(read, value, "{entry}");
        }
    }
}

#[test]
fn a_variance_vector_has_no_magnitude_and_the_other_statistics_keep_theirs() {
    use runmat_analysis_core::{FieldStatistic, ObservationComponent as C};
    use AnalysisResultsComponent::Named;
    for statistic in [
        None,
        Some(FieldStatistic::ComponentMagnitudeEnvelope),
        Some(FieldStatistic::RootMeanSquare),
    ] {
        let fixture = statistic_fixture(statistic);
        for component in [None, Some(Named(C::Magnitude))] {
            assert_eq!(
                maximum(&fixture, "probe.displacement", component).unwrap(),
                13.0
            );
        }
    }
    let fixture = statistic_fixture(Some(FieldStatistic::Variance));
    for component in [None, Some(Named(C::Magnitude))] {
        assert_eq!(
            maximum(&fixture, "probe.displacement", component).unwrap_err().message,
            "RunMat can't work out a magnitude from this field, because its values are variances. Choose one of the three components."
        );
    }
    for (component, value) in [(C::X, 3.0), (C::Y, 4.0), (C::Z, 12.0)] {
        assert_eq!(
            maximum(&fixture, "probe.displacement", Some(Named(component))).unwrap(),
            value
        );
    }
}

#[test]
fn a_stress_state_keeps_its_invariants() {
    use runmat_analysis_core::ObservationComponent as C;
    use AnalysisResultsComponent::Named;
    let fixture = statistic_fixture(None);
    // ((5-5)^2 + (5-1)^2 + (1-5)^2) / 2 + 3 (2^2 + 3^2 + 4^2) = 103.
    for component in [None, Some(Named(C::VonMises))] {
        let value = maximum(&fixture, "probe.stress", component).unwrap();
        assert!((value - 103.0_f64.sqrt() * 1.0e6).abs() <= 1.0e-6);
    }
    assert_eq!(
        maximum(&fixture, "probe.stress", Some(Named(C::Trace))).unwrap(),
        11.0e6
    );
}
