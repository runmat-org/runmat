use super::super::point_test_support::{linear, point_fixture, PointFixture};
use super::*;
use runmat_analysis_core::ObservationComponent;
use runmat_meshing_core::ElementOrder;

fn request(
    fixture: &PointFixture,
    field_id: &str,
    at: AnalysisResultsProbeTarget,
) -> AnalysisResultsProbeRequest {
    AnalysisResultsProbeRequest {
        run_id: fixture.run.run_id.clone(),
        field_id: field_id.to_string(),
        solver_mesh_artifact_path: Some(fixture.mesh_path.clone()),
        component: None,
        mode: None,
        at,
    }
}

fn at_point(point_m: [f64; 3]) -> AnalysisResultsProbeTarget {
    AnalysisResultsProbeTarget::One(AnalysisResultsProbeLocation::ElementPoint(
        AnalysisResultsProbeElementPoint {
            element: 0,
            point_m,
        },
    ))
}

fn one(data: AnalysisResultsProbeData) -> AnalysisResultsProbeValue {
    match data {
        AnalysisResultsProbeData::One(value) => value,
        other => panic!("expected one value, got {other:?}"),
    }
}

fn scalar(value: &AnalysisResultsProbeValue) -> f64 {
    match value.value {
        AnalysisResultsProbeQuantity::Scalar(value) => value,
        other => panic!("expected a scalar, got {other:?}"),
    }
}

const POINTS: [[f64; 3]; 4] = [
    [0.1, 0.2, 0.3],
    [0.25, 0.25, 0.25],
    [0.6, 0.1, 0.05],
    [0.0, 0.0, 0.0],
];

#[test]
fn linear_nodal_field_is_interpolated_exactly_on_tet4_and_tet10() {
    for order in [ElementOrder::Tet4, ElementOrder::Tet10] {
        let fixture = point_fixture(order);
        for point in POINTS {
            let value = one(analysis_results_probe_op(
                &fixture.run,
                request(&fixture, "probe.temperature", at_point(point)),
                OperationContext::new(None, None),
            )
            .unwrap()
            .data);
            assert!(
                (scalar(&value) - linear(point)).abs() <= 1.0e-12,
                "{order:?} at {point:?}: {value:?}"
            );
            assert_eq!(
                value.interpolation,
                AnalysisResultsProbeInterpolation::ShapeFunctions
            );
            assert_eq!(value.element, Some(0));
            assert_eq!(value.distance_to_element_m, 0.0);
            assert_eq!(value.unit, "K");
            assert_eq!(
                value.quantity,
                runmat_analysis_core::ObservationQuantity::Temperature
            );
        }
    }
}

#[test]
fn an_index_reads_tensor_components_in_the_published_order() {
    let fixture = point_fixture(ElementOrder::Tet4);
    let names = ["xx", "yy", "zz", "yz", "xz", "xy"];
    for (index, name) in names.into_iter().enumerate() {
        let mut raw = request(&fixture, "probe.six_components", at_point(POINTS[0]));
        raw.component = Some(AnalysisResultsComponent::Index(index));
        let value =
            one(
                analysis_results_probe_op(&fixture.run, raw, OperationContext::new(None, None))
                    .unwrap()
                    .data,
            );
        assert_eq!(scalar(&value), index as f64 + 1.0, "{name}");
    }
}

#[test]
fn vector_fields_default_to_magnitude_and_return_components_for_all() {
    let fixture = point_fixture(ElementOrder::Tet10);
    let point = [0.1, 0.2, 0.3];
    let expected = [0.1, 0.4, 0.7];
    let mut probe = request(&fixture, "probe.displacement", at_point(point));
    let magnitude = one(analysis_results_probe_op(
        &fixture.run,
        probe.clone(),
        OperationContext::new(None, None),
    )
    .unwrap()
    .data);
    let norm = expected.iter().map(|v| v * v).sum::<f64>().sqrt();
    assert!((scalar(&magnitude) - norm).abs() <= 1.0e-12);
    probe.component = Some(AnalysisResultsComponent::Named(ObservationComponent::All));
    let all = one(analysis_results_probe_op(
        &fixture.run,
        probe.clone(),
        OperationContext::new(None, None),
    )
    .unwrap()
    .data);
    let AnalysisResultsProbeQuantity::Vector(components) = all.value else {
        panic!("all returns three components");
    };
    for axis in 0..3 {
        assert!((components[axis] - expected[axis]).abs() <= 1.0e-12);
    }
    probe.component = Some(AnalysisResultsComponent::Named(ObservationComponent::Y));
    let y = one(analysis_results_probe_op(
        &fixture.run,
        probe.clone(),
        OperationContext::new(None, None),
    )
    .unwrap()
    .data);
    assert!((scalar(&y) - 0.4).abs() <= 1.0e-12);
    probe.component = Some(AnalysisResultsComponent::Named(
        ObservationComponent::VonMises,
    ));
    let refused = analysis_results_probe_op(&fixture.run, probe, OperationContext::new(None, None))
        .unwrap_err();
    assert_eq!(refused.error_code, "RM.FEA.RESULTS_PROBE.COMPONENT_INVALID");
}

#[test]
fn element_and_integration_point_fields_return_the_element_value() {
    let fixture = point_fixture(ElementOrder::Tet4);
    let point = [0.2, 0.2, 0.2];
    let von_mises = one(analysis_results_probe_op(
        &fixture.run,
        request(&fixture, "probe.von_mises", at_point(point)),
        OperationContext::new(None, None),
    )
    .unwrap()
    .data);
    assert_eq!(scalar(&von_mises), 4.5e6);
    assert_eq!(
        von_mises.interpolation,
        AnalysisResultsProbeInterpolation::ElementConstant
    );
    // A symmetric tensor defaults to von Mises: uniaxial 1 MPa gives 1 MPa.
    let stress = one(analysis_results_probe_op(
        &fixture.run,
        request(&fixture, "probe.stress", at_point(point)),
        OperationContext::new(None, None),
    )
    .unwrap()
    .data);
    assert!((scalar(&stress) - 1.0e6).abs() <= 1.0e-6);
    let mut principal = request(&fixture, "probe.stress", at_point(point));
    principal.component = Some(AnalysisResultsComponent::Named(
        ObservationComponent::MaximumPrincipal,
    ));
    let principal =
        one(
            analysis_results_probe_op(&fixture.run, principal, OperationContext::new(None, None))
                .unwrap()
                .data,
        );
    assert!((scalar(&principal) - 1.0e6).abs() <= 1.0e-6);
    let mut raw = request(&fixture, "probe.stress", at_point(point));
    raw.component = Some(AnalysisResultsComponent::Index(0));
    assert_eq!(
        scalar(&one(analysis_results_probe_op(
            &fixture.run,
            raw,
            OperationContext::new(None, None)
        )
        .unwrap()
        .data)),
        1.0e6
    );
    let ip = one(analysis_results_probe_op(
        &fixture.run,
        request(&fixture, "probe.ip_von_mises", at_point(point)),
        OperationContext::new(None, None),
    )
    .unwrap()
    .data);
    assert_eq!(scalar(&ip), 3.0);
    assert_eq!(
        ip.interpolation,
        AnalysisResultsProbeInterpolation::IntegrationPointMean
    );
    assert_eq!(ip.integration_point_count, Some(4));
    // An element field has no value at a node.
    let mut at_node = request(&fixture, "probe.von_mises", at_point(point));
    at_node.at = AnalysisResultsProbeTarget::One(AnalysisResultsProbeLocation::Node(
        AnalysisResultsProbeNode { node: 1 },
    ));
    assert_eq!(
        analysis_results_probe_op(&fixture.run, at_node, OperationContext::new(None, None))
            .unwrap_err()
            .error_code,
        "RM.FEA.RESULTS_PROBE.LOCATION_UNSUPPORTED"
    );
}

#[test]
fn outside_point_is_refused_with_its_distance_and_surface_picks_pass() {
    let fixture = point_fixture(ElementOrder::Tet4);
    let refused = analysis_results_probe_op(
        &fixture.run,
        request(&fixture, "probe.temperature", at_point([-0.1, 0.2, 0.2])),
        OperationContext::new(None, None),
    )
    .unwrap_err();
    assert_eq!(refused.error_code, "RM.FEA.RESULTS_PROBE.OUTSIDE_ELEMENT");
    let distance: f64 = refused.context["distance_to_element_m"].parse().unwrap();
    assert!((distance - 0.1).abs() <= 1.0e-12, "{refused:?}");
    // A pick on the slanted face x + y + z = 1, rounded to f32 as a GPU pick returns it.
    let on_face = [0.1_f32, 0.1_f32, 0.8_f32].map(f64::from);
    let value = one(analysis_results_probe_op(
        &fixture.run,
        request(&fixture, "probe.temperature", at_point(on_face)),
        OperationContext::new(None, None),
    )
    .unwrap()
    .data);
    assert!(value.distance_to_element_m <= 1.0e-6);
    assert!((scalar(&value) - linear(on_face)).abs() <= 1.0e-5);
    assert_eq!(value.nearest_node, 3);
}

#[test]
fn batch_answers_every_location_in_order_and_refuses_bad_entries_in_their_slot() {
    let fixture = point_fixture(ElementOrder::Tet10);
    let mut probe = request(&fixture, "probe.temperature", at_point([0.0; 3]));
    probe.at = AnalysisResultsProbeTarget::Many(vec![
        AnalysisResultsProbeLocation::ElementPoint(AnalysisResultsProbeElementPoint {
            element: 0,
            point_m: [0.1, 0.1, 0.1],
        }),
        AnalysisResultsProbeLocation::ElementPoint(AnalysisResultsProbeElementPoint {
            element: 0,
            point_m: [2.0, 2.0, 2.0],
        }),
        AnalysisResultsProbeLocation::Node(AnalysisResultsProbeNode { node: 4 }),
        AnalysisResultsProbeLocation::ElementPoint(AnalysisResultsProbeElementPoint {
            element: 7,
            point_m: [0.1, 0.1, 0.1],
        }),
    ]);
    let AnalysisResultsProbeData::Batch(batch) =
        analysis_results_probe_op(&fixture.run, probe, OperationContext::new(None, None))
            .unwrap()
            .data
    else {
        panic!("a list probe answers with slots");
    };
    assert_eq!(batch.values.len(), 4);
    let AnalysisResultsProbeSlot::Value(first) = &batch.values[0] else {
        panic!("{:?}", batch.values[0]);
    };
    assert!((scalar(first) - linear([0.1, 0.1, 0.1])).abs() <= 1.0e-12);
    let AnalysisResultsProbeSlot::Error(outside) = &batch.values[1] else {
        panic!("{:?}", batch.values[1]);
    };
    assert_eq!(
        outside.error.error_code,
        "RM.FEA.RESULTS_PROBE.OUTSIDE_ELEMENT"
    );
    assert!(outside.error.context.contains_key("distance_to_element_m"));
    let AnalysisResultsProbeSlot::Value(node) = &batch.values[2] else {
        panic!("{:?}", batch.values[2]);
    };
    assert_eq!(node.interpolation, AnalysisResultsProbeInterpolation::Nodal);
    assert!((scalar(node) - linear(fixture.nodes[4])).abs() <= 1.0e-12);
    let AnalysisResultsProbeSlot::Error(range) = &batch.values[3] else {
        panic!("{:?}", batch.values[3]);
    };
    assert_eq!(
        range.error.error_code,
        "RM.FEA.RESULTS_PROBE.ELEMENT_OUT_OF_RANGE"
    );
    // The wire form: slots carry either a value or `{ error }`.
    let wire = serde_json::to_value(AnalysisResultsProbeData::Batch(batch)).unwrap();
    assert!(wire["values"][1]["error"]["error_code"].is_string());
    assert!(wire["values"][0]["value"].is_number());
}

#[test]
fn saved_run_closed_and_reopened_gives_the_same_answers() {
    let fixture = point_fixture(ElementOrder::Tet10);
    let mut probe = request(&fixture, "probe.temperature", at_point([0.0; 3]));
    probe.at = AnalysisResultsProbeTarget::Many(
        POINTS
            .iter()
            .map(|&point_m| {
                AnalysisResultsProbeLocation::ElementPoint(AnalysisResultsProbeElementPoint {
                    element: 0,
                    point_m,
                })
            })
            .chain([AnalysisResultsProbeLocation::Node(
                AnalysisResultsProbeNode { node: 2 },
            )])
            .collect(),
    );
    let session = analysis_results_probe_op(
        &fixture.run,
        probe.clone(),
        OperationContext::new(None, None),
    )
    .unwrap()
    .data;
    let root = fixture.save();
    let saved =
        analysis_results_probe_by_run_id_op(probe.clone(), OperationContext::new(None, None))
            .unwrap();
    assert_eq!(saved.operation, "fea.results_probe");
    assert_eq!(saved.op_version, "fea.results_probe/v1");
    assert_eq!(saved.data, session);
    storage::reset_artifact_store_for_tests();
    fixture.reopen(&root);
    let reopened =
        analysis_results_probe_by_run_id_op(probe.clone(), OperationContext::new(None, None))
            .unwrap()
            .data;
    assert_eq!(reopened, session);
    // Missing runs and fields are refused with the operation's codes.
    let mut missing = probe;
    missing.field_id = "probe.missing".into();
    assert_eq!(
        analysis_results_probe_by_run_id_op(missing.clone(), OperationContext::new(None, None))
            .unwrap_err()
            .error_code,
        "RM.FEA.RESULTS_PROBE.FIELD_NOT_FOUND"
    );
    missing.run_id = "run_missing_1".into();
    assert_eq!(
        analysis_results_probe_by_run_id_op(missing, OperationContext::new(None, None))
            .unwrap_err()
            .error_code,
        "RM.FEA.RESULTS_PROBE.RUN_NOT_FOUND"
    );
}

#[test]
fn request_wire_form_accepts_one_location_or_a_list() {
    let one: AnalysisResultsProbeRequest = serde_json::from_value(serde_json::json!({
        "run_id": "r", "field_id": "f", "solver_mesh_artifact_path": "m",
        "component": "von_mises",
        "at": { "element": 3, "point_m": [0.0, 1.0, 2.0] }
    }))
    .unwrap();
    assert_eq!(
        one.component,
        Some(AnalysisResultsComponent::Named(
            ObservationComponent::VonMises
        ))
    );
    assert!(matches!(
        one.at,
        AnalysisResultsProbeTarget::One(AnalysisResultsProbeLocation::ElementPoint(_))
    ));
    let many: AnalysisResultsProbeRequest = serde_json::from_value(serde_json::json!({
        "run_id": "r", "field_id": "f", "solver_mesh_artifact_path": "m",
        "component": 4, "mode": 2,
        "at": [{ "node": 1 }, { "element": 0, "point_m": [0.0, 0.0, 0.0] }]
    }))
    .unwrap();
    assert_eq!(many.component, Some(AnalysisResultsComponent::Index(4)));
    assert_eq!(many.mode, Some(2));
    assert!(matches!(&many.at, AnalysisResultsProbeTarget::Many(list) if list.len() == 2));
    assert!(
        serde_json::from_value::<AnalysisResultsProbeRequest>(serde_json::json!({
            "run_id": "r", "field_id": "f", "solver_mesh_artifact_path": "m",
            "at": { "node": 1, "element": 2 }
        }))
        .is_err()
    );
}

/// A curved Tet10 (one midside node pushed off its edge): a field linear in physical
/// coordinates is reproduced exactly only when the point's natural coordinates come from the
/// element's quadratic geometric map.
#[test]
fn curved_tet10_uses_the_quadratic_inverse_map() {
    let mut nodes: Vec<[f64; 3]> = vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.5, 0.0, 0.0],
        [0.5, 0.5, 0.0],
        [0.0, 0.5, 0.0],
        [0.0, 0.0, 0.5],
        [0.5, 0.0, 0.5],
        [0.0, 0.5, 0.5],
    ];
    // Bow edge 1-2 outward.
    nodes[5] = [0.6, 0.6, 0.0];
    let values: Vec<f64> = nodes.iter().map(|p| linear(*p)).collect();
    for reference in [
        [0.1, 0.2, 0.3, 0.4],
        [0.05, 0.45, 0.45, 0.05],
        [0.7, 0.1, 0.1, 0.1],
    ] {
        let weights = shape_weights(10, reference);
        let point: [f64; 3] =
            std::array::from_fn(|axis| nodes.iter().zip(&weights).map(|(p, w)| p[axis] * w).sum());
        let located = locate(&nodes, point).unwrap();
        assert_eq!(located.distance_m, 0.0, "{reference:?}");
        for k in 0..4 {
            assert!((located.barycentric[k] - reference[k]).abs() <= 1.0e-10);
        }
        let interpolated: f64 = shape_weights(10, located.barycentric)
            .iter()
            .zip(&values)
            .map(|(w, v)| w * v)
            .sum();
        assert!((interpolated - linear(point)).abs() <= 1.0e-10);
        // The straight-sided map puts the point elsewhere in the element.
        let straight = locate(&nodes[..4], point).unwrap().barycentric;
        assert!(
            (0..4).any(|k| (straight[k] - reference[k]).abs() > 1.0e-3),
            "{reference:?}: the bowed edge must move the natural coordinates"
        );
    }
    // A point beyond the bowed edge is outside with a positive distance.
    let beyond_bow = [0.7, 0.7, 0.0];
    let located = locate(&nodes, beyond_bow).unwrap();
    assert!(!located.on_element());
}

/// The faces of a curved element are drawn flat, so a point picked on them lies beside the
/// element by the depth of the curve. It gets the value at the element's own surface there; a
/// point that is not on the drawn faces is still refused.
#[test]
fn a_pick_on_a_drawn_curved_face_is_moved_onto_the_element() {
    let straight: [[f64; 3]; 10] = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.5, 0.0, 0.0],
        [0.5, 0.5, 0.0],
        [0.0, 0.5, 0.0],
        [0.0, 0.0, 0.5],
        [0.5, 0.0, 0.5],
        [0.0, 0.5, 0.5],
    ];
    let mean = |points: [[f64; 3]; 3]| -> [f64; 3] {
        std::array::from_fn(|axis| points.iter().map(|p| p[axis]).sum::<f64>() / 3.0)
    };
    // The slanted face 1-2-3 (midside nodes 5, 8, 9) curved outward and inward.
    for depth in [0.02, -0.02] {
        let mut nodes = straight;
        for node in [5, 8, 9] {
            nodes[node] = nodes[node].map(|c| c + depth);
        }
        let mut beside = 0;
        for drawn in [
            [nodes[1], nodes[2], nodes[3]],
            [nodes[1], nodes[5], nodes[8]],
            [nodes[5], nodes[2], nodes[9]],
            [nodes[8], nodes[9], nodes[3]],
            [nodes[5], nodes[9], nodes[8]],
        ] {
            let picked = mean(drawn);
            let located = locate(&nodes, picked).unwrap();
            assert!(located.on_element(), "{depth} {picked:?} {located:?}");
            assert!(located.barycentric.iter().all(|&l| l >= 0.0));
            beside += usize::from(located.distance_m > located.tolerance_m);
            // `linear` changes by at most sqrt(83) per metre.
            let value: f64 = shape_weights(10, located.barycentric)
                .iter()
                .zip(&nodes)
                .map(|(weight, node)| weight * linear(*node))
                .sum();
            let reach = located.distance_m * 83.0_f64.sqrt();
            assert!((value - linear(picked)).abs() <= reach + 1.0e-10);
            assert!(located.distance_m <= 2.0 * 3.0_f64.sqrt() * depth.abs());
        }
        // The flat triangles lie inside an outward curve and beside an inward one.
        assert_eq!(beside > 0, depth < 0.0, "{depth}: {beside} points beside");
    }
    let mut nodes = straight;
    for node in [5, 8, 9] {
        nodes[node] = nodes[node].map(|c| c + 0.02);
    }
    let off = mean([nodes[5], nodes[9], nodes[8]]).map(|c| c + 0.05);
    assert!(!locate(&nodes, off).unwrap().on_element());
}

#[test]
fn degenerate_elements_are_refused() {
    let flat = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
    ];
    assert!(locate(&flat, [0.2, 0.2, 0.0]).is_err());
}

#[test]
fn request_without_a_solver_mesh_is_refused_with_mesh_required() {
    let fixture = point_fixture(ElementOrder::Tet4);
    let mut probe = request(&fixture, "probe.temperature", at_point(POINTS[0]));
    probe.solver_mesh_artifact_path = None;
    let wire = serde_json::to_value(&probe).unwrap();
    assert!(wire.get("solver_mesh_artifact_path").is_none());
    assert_eq!(
        serde_json::from_value::<AnalysisResultsProbeRequest>(wire).unwrap(),
        probe
    );
    assert_eq!(
        analysis_results_probe_op(&fixture.run, probe, OperationContext::new(None, None))
            .unwrap_err()
            .error_code,
        "RM.FEA.RESULTS_PROBE.MESH_REQUIRED"
    );
}

#[test]
fn a_probe_refuses_an_invariant_of_a_statistic_and_returns_its_components() {
    let mut fixture = point_fixture(ElementOrder::Tet4);
    for field in &mut fixture.run.run.fields {
        if field.field_id == "probe.stress" {
            field.layout.statistic = Some(runmat_analysis_core::FieldStatistic::RootMeanSquare);
        }
    }
    let read = |component| {
        let mut probe = request(&fixture, "probe.stress", at_point([0.2, 0.2, 0.2]));
        probe.component = component;
        analysis_results_probe_op(&fixture.run, probe, OperationContext::new(None, None))
    };
    for (component, code) in [
        (None, "RM.FEA.RESULTS_PROBE.COMPONENT_REQUIRED"),
        (
            Some(AnalysisResultsComponent::Named(
                ObservationComponent::VonMises,
            )),
            "RM.FEA.RESULTS_PROBE.COMPONENT_INVALID",
        ),
    ] {
        let refused = read(component).unwrap_err();
        assert_eq!(refused.error_code, code);
        assert!(refused.message.contains("von Mises stress from this field"));
    }
    let component = read(Some(AnalysisResultsComponent::Index(0))).unwrap();
    assert_eq!(scalar(&one(component.data)), 1.0e6);
}
