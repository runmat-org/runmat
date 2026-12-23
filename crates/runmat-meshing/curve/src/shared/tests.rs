#[path = "tests/cancellation.rs"]
mod cancellation;
#[path = "tests/codec_admission.rs"]
mod codec_admission;

use std::f64::consts::{PI, TAU};
use std::sync::atomic::{AtomicU64, Ordering};

use runmat_geometry_core::ParameterRange;

use super::*;

#[test]
fn shared_curve_contract_covers_exact_edges_and_face_uses() {
    let (_, topology, _) = runmat_geometry_fixtures::exact_circle();
    let mesh = circle_mesh(&topology);
    mesh.validate_against(&topology).unwrap();

    let mut reordered = mesh.clone();
    reordered.edges[0].nodes.swap(0, 1);
    assert!(reordered.validate_against(&topology).is_err());

    let mut missing_use = mesh.clone();
    missing_use.edges[0].face_uses.clear();
    assert!(missing_use.validate_against(&topology).is_err());

    let mut tampered_identity = mesh.clone();
    tampered_identity.edges[0].nodes[1].node_id = tampered_identity.edges[0].nodes[0].node_id;
    assert!(tampered_identity.validate_against(&topology).is_err());

    let mut missed_bound = mesh;
    missed_bound.edges[0].achieved.maximum_chordal_deviation_m =
        runmat_types::physical::Length::new(0.2);
    assert!(missed_bound.validate_against(&topology).is_err());
}

#[test]
fn shared_curve_codec_is_canonical_bounded_and_topology_admitted() {
    let (_, topology, _) = runmat_geometry_fixtures::exact_circle();
    let mesh = circle_mesh(&topology);
    let encoded = encode_shared_curve_mesh(&mesh, &topology).unwrap();
    let decoded = decode_shared_curve_mesh(&encoded, &topology).unwrap();
    assert_eq!(decoded, mesh);
    assert_eq!(
        encode_shared_curve_mesh(&decoded, &topology).unwrap(),
        encoded
    );

    let mut trailing = encoded.clone();
    trailing.push(0);
    assert!(decode_shared_curve_mesh(&trailing, &topology).is_err());

    let mut corrupt = encoded;
    corrupt[0] ^= 1;
    assert!(decode_shared_curve_mesh(&corrupt, &topology).is_err());

    let encoded = encode_shared_curve_mesh(&mesh, &topology).unwrap();
    assert!(super::codec::decode_with_byte_limit(&encoded, &topology, encoded.len() - 1).is_err());

    let mut displaced_vertex = mesh.clone();
    {
        let quantity_change = 1.0e-12;
        let quantity_index = 0;
        let quantity_slot = &mut displaced_vertex.edges[0].nodes[0].coordinates_m;
        let mut quantity_coordinates = quantity_slot.canonical_value();
        quantity_coordinates[quantity_index] += quantity_change;
        *quantity_slot = runmat_types::physical::Quantity::<
            runmat_types::physical::kind::Position,
            _,
        >::new(quantity_coordinates);
    };
    assert!(encode_shared_curve_mesh(&displaced_vertex, &topology).is_err());

    let mut different_topology = topology.clone();
    different_topology.edges.clear();
    different_topology.coedges.clear();
    assert!(decode_shared_curve_mesh(&encoded, &different_topology,).is_err());
}

#[test]
fn exact_circle_is_constructively_discretized_once_with_pcurve_images() {
    let (document, topology, registry) = runmat_geometry_fixtures::exact_circle();
    let runmat_geometry_core::GeometryModel::ExactBRep { model } = &document.model else {
        panic!("fixture must be exact");
    };
    let evaluator =
        runmat_geometry_core::PortableExactEvaluator::new(&registry, &topology, model).unwrap();
    let metric = UniformCurveMetric::from_target_size_m(0.25).unwrap();
    let options = shared_options();
    let mesh = discretize_shared_curves(
        &topology,
        &evaluator,
        &evaluator,
        &metric,
        &UnlimitedControl,
        options,
    )
    .unwrap();

    assert_eq!(mesh.edges.len(), 1);
    let curve = &mesh.edges[0];
    assert!(curve.nodes.len() > 8);
    assert_eq!(curve.face_uses.len(), 1);
    assert_eq!(curve.face_uses[0].node_uv.len(), curve.nodes.len());
    assert_eq!(
        curve.face_uses[0].node_uv.first(),
        curve.face_uses[0].node_uv.last(),
        "a closed edge on a non-periodic face has one canonical endpoint UV"
    );
    assert!((curve.nodes.last().unwrap().arc_length_m.canonical_value() - TAU).abs() < 1.0e-10);
    assert!(
        curve.achieved.maximum_chordal_deviation_m.canonical_value()
            <= options
                .resolution
                .maximum_chordal_deviation_m
                .canonical_value()
    );
    assert!(
        curve.achieved.maximum_tangent_change_rad <= options.resolution.maximum_tangent_change_rad
    );
    assert!(
        curve.achieved.maximum_metric_edge_length <= options.resolution.maximum_metric_edge_length
    );
    assert_eq!(
        discretize_shared_curves(
            &topology,
            &evaluator,
            &evaluator,
            &metric,
            &UnlimitedControl,
            options,
        )
        .unwrap(),
        mesh
    );
    let report = validate_shared_curve_geometry(
        &mesh,
        &topology,
        &evaluator,
        &evaluator,
        &metric,
        &UnlimitedControl,
        options,
    )
    .unwrap();
    assert_eq!(report.edge_count, 1);
    assert_eq!(report.node_count, curve.nodes.len() as u64);
    let CurveMetricResolutionEvidence::Evaluated {
        evaluation_count, ..
    } = curve.metric_resolution
    else {
        panic!("ordinary edge must retain evaluated metric evidence")
    };
    assert_eq!(report.metric_evaluation_count, evaluation_count);
}

// witness: FEA-MESH-DISCRETIZATION-001/curve_discretization @
//   shared_infrastructure/canonical_mixed_topology/numerical_kernel; coverage: partial;
//   boundary: A nonperiodic closed face with distinct pcurve endpoints is rejected; tiny edges and
//   periodic curves are separate cases.
#[test]
fn nonperiodic_closed_face_rejects_distinct_pcurve_endpoints() {
    let (document, topology, mut registry) = runmat_geometry_fixtures::exact_circle();
    registry.pcurves[0].implementation =
        runmat_geometry_core::ExactPcurveImplementation::Portable {
            definition: runmat_geometry_core::ExactPcurveDefinition::Line {
                origin_uv: [0.0, 0.0],
                direction_uv_per_parameter: [1.0, 0.0],
                domain: ParameterRange {
                    start: 0.0,
                    end: TAU,
                },
            },
        };
    let runmat_geometry_core::GeometryModel::ExactBRep { model } = &document.model else {
        panic!("fixture must be exact");
    };
    let evaluator =
        runmat_geometry_core::PortableExactEvaluator::new(&registry, &topology, model).unwrap();
    let error = discretize_shared_curves(
        &topology,
        &evaluator,
        &evaluator,
        &UniformCurveMetric::from_target_size_m(0.25).unwrap(),
        &UnlimitedControl,
        shared_options(),
    )
    .unwrap_err();

    // The circle's seam vertex closes the edge, so the pcurve end at (2*pi, 0) is checked against
    // that vertex: its image on the face lies far outside the vertex tolerance.
    assert_eq!(error.kind, SharedCurveErrorKind::GeometricMismatch);
    assert_eq!(error.field, "vertex pcurve coordinate");
}

#[test]
fn independent_curve_validation_rejects_geometry_uv_arc_and_evidence_tampering() {
    let (document, topology, registry) = runmat_geometry_fixtures::exact_circle();
    let runmat_geometry_core::GeometryModel::ExactBRep { model } = &document.model else {
        panic!("fixture must be exact");
    };
    let evaluator =
        runmat_geometry_core::PortableExactEvaluator::new(&registry, &topology, model).unwrap();
    let metric = UniformCurveMetric::from_target_size_m(0.25).unwrap();
    let options = shared_options();
    let mesh = discretize_shared_curves(
        &topology,
        &evaluator,
        &evaluator,
        &metric,
        &UnlimitedControl,
        options,
    )
    .unwrap();
    let validate = |candidate: &SharedCurveMesh| {
        validate_shared_curve_geometry(
            candidate,
            &topology,
            &evaluator,
            &evaluator,
            &metric,
            &UnlimitedControl,
            options,
        )
    };

    let cancelled = validate_shared_curve_geometry(
        &mesh,
        &topology,
        &evaluator,
        &evaluator,
        &metric,
        &CancelledControl,
        options,
    )
    .unwrap_err();
    assert_eq!(
        cancelled.kind,
        SharedCurveErrorKind::GeometryEvaluation(
            runmat_geometry_core::GeometryEvaluationErrorKind::Cancelled
        )
    );

    let mut coordinates = mesh.clone();
    {
        let quantity_change = 1.0e-4;
        let quantity_index = 0;
        let quantity_slot = &mut coordinates.edges[0].nodes[1].coordinates_m;
        let mut quantity_coordinates = quantity_slot.canonical_value();
        quantity_coordinates[quantity_index] += quantity_change;
        *quantity_slot = runmat_types::physical::Quantity::<
            runmat_types::physical::kind::Position,
            _,
        >::new(quantity_coordinates);
    };
    assert_eq!(
        validate(&coordinates).unwrap_err().kind,
        SharedCurveErrorKind::GeometricMismatch
    );

    let mut uv = mesh.clone();
    uv.edges[0].face_uses[0].node_uv[1][0] += 1.0e-4;
    assert_eq!(
        validate(&uv).unwrap_err().kind,
        SharedCurveErrorKind::GeometricMismatch
    );

    let mut arc = mesh.clone();
    arc.edges[0].nodes[1].arc_length_m = runmat_types::physical::Quantity::new(
        arc.edges[0].nodes[1].arc_length_m.canonical_value() + (1.0e-4),
    );
    assert_eq!(
        validate(&arc).unwrap_err().kind,
        SharedCurveErrorKind::GeometricMismatch
    );

    let mut understated = mesh.clone();
    understated.edges[0].achieved.maximum_chordal_deviation_m =
        runmat_types::physical::Length::new(1.0e-12);
    assert_eq!(
        validate(&understated).unwrap_err().kind,
        SharedCurveErrorKind::GeometricMismatch
    );

    let mut false_count = mesh.clone();
    let CurveMetricResolutionEvidence::Evaluated {
        applied_contribution_count,
        ..
    } = &mut false_count.edges[0].metric_resolution
    else {
        panic!("ordinary edge must retain evaluated metric evidence")
    };
    *applied_contribution_count += 1;
    assert_eq!(
        validate(&false_count).unwrap_err().kind,
        SharedCurveErrorKind::GeometricMismatch
    );

    let mut false_source = mesh;
    let CurveMetricResolutionEvidence::Evaluated { active_sources, .. } =
        &mut false_source.edges[0].metric_resolution
    else {
        panic!("ordinary edge must retain evaluated metric evidence")
    };
    *active_sources = vec![
        runmat_meshing_core::MetricSourceKind::Global,
        runmat_meshing_core::MetricSourceKind::Feature,
    ];
    assert_eq!(
        validate(&false_source).unwrap_err().kind,
        SharedCurveErrorKind::GeometricMismatch
    );
}

// witness: FEA-MESH-DISCRETIZATION-001/curve_discretization @
//   shared_infrastructure/canonical_mixed_topology/numerical_kernel; coverage: partial;
//   boundary: Constructive curve discretization fails at its hard node limit.
#[test]
fn constructive_curve_discretization_fails_at_its_hard_node_limit() {
    let (document, topology, registry) = runmat_geometry_fixtures::exact_circle();
    let runmat_geometry_core::GeometryModel::ExactBRep { model } = &document.model else {
        panic!("fixture must be exact");
    };
    let evaluator =
        runmat_geometry_core::PortableExactEvaluator::new(&registry, &topology, model).unwrap();
    let metric = UniformCurveMetric::from_target_size_m(0.25).unwrap();
    let mut options = shared_options();
    options.maximum_nodes_per_edge = 2;
    let error = discretize_shared_curves(
        &topology,
        &evaluator,
        &evaluator,
        &metric,
        &UnlimitedControl,
        options,
    )
    .unwrap_err();
    assert_eq!(error.kind, SharedCurveErrorKind::ResourceLimit);
    assert_eq!(error.edge_id, Some(topology.edges[0].id.clone()));
}

#[test]
fn constructive_curve_discretization_reports_incompatible_minimum_length() {
    let (document, topology, registry) = runmat_geometry_fixtures::exact_circle();
    let runmat_geometry_core::GeometryModel::ExactBRep { model } = &document.model else {
        panic!("fixture must be exact");
    };
    let evaluator =
        runmat_geometry_core::PortableExactEvaluator::new(&registry, &topology, model).unwrap();
    let metric = UniformCurveMetric::from_target_size_m(0.25).unwrap();
    let mut options = shared_options();
    options.resolution.minimum_metric_edge_length = 0.9;
    let error = discretize_shared_curves(
        &topology,
        &evaluator,
        &evaluator,
        &metric,
        &UnlimitedControl,
        options,
    )
    .unwrap_err();
    assert_eq!(error.kind, SharedCurveErrorKind::UnsatisfiedConstraint);
    assert_eq!(error.field, "minimum metric edge length");
}

#[test]
fn constructive_curves_apply_occurrence_scale_to_coordinates_and_arc_length() {
    let (document, mut topology, registry) = runmat_geometry_fixtures::exact_circle();
    topology.instances[0].transform = runmat_geometry_core::GeometryTransform([
        2.0, 0.0, 0.0, 3.0, 0.0, 2.0, 0.0, 4.0, 0.0, 0.0, 2.0, 5.0, 0.0, 0.0, 0.0, 1.0,
    ]);
    let runmat_geometry_core::GeometryModel::ExactBRep { model } = &document.model else {
        panic!("fixture must be exact");
    };
    let evaluator =
        runmat_geometry_core::PortableExactEvaluator::new(&registry, &topology, model).unwrap();
    let metric = UniformCurveMetric::from_target_size_m(0.5).unwrap();
    let mesh = discretize_shared_curves(
        &topology,
        &evaluator,
        &evaluator,
        &metric,
        &UnlimitedControl,
        shared_options(),
    )
    .unwrap();
    let curve = &mesh.edges[0];
    assert_eq!(
        curve.nodes[0].coordinates_m.canonical_value(),
        [5.0, 4.0, 5.0]
    );
    assert_eq!(curve.nodes[0].node_id, curve.nodes.last().unwrap().node_id);
    assert_eq!(
        curve.nodes[0].node_id,
        shared_curve_vertex_node_id(curve.nodes[0].source_vertex_id.as_ref().unwrap())
    );
    assert_eq!(
        curve.nodes[0].coordinates_m.canonical_value(),
        curve.nodes.last().unwrap().coordinates_m.canonical_value()
    );
    assert!(
        (curve.nodes.last().unwrap().arc_length_m.canonical_value() - 2.0 * TAU).abs() < 1.0e-10
    );
}

#[test]
fn constructive_curves_integrate_arc_length_under_nonconformal_affine_placement() {
    let (document, mut topology, registry) = runmat_geometry_fixtures::exact_circle();
    topology.instances[0].transform = runmat_geometry_core::GeometryTransform([
        2.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ]);
    let runmat_geometry_core::GeometryModel::ExactBRep { model } = &document.model else {
        panic!("fixture must be exact");
    };
    let evaluator =
        runmat_geometry_core::PortableExactEvaluator::new(&registry, &topology, model).unwrap();
    let metric = UniformCurveMetric::from_target_size_m(0.5).unwrap();
    let mesh = discretize_shared_curves(
        &topology,
        &evaluator,
        &evaluator,
        &metric,
        &UnlimitedControl,
        shared_options(),
    )
    .unwrap();
    let circumference = mesh.edges[0]
        .nodes
        .last()
        .unwrap()
        .arc_length_m
        .canonical_value();
    assert!((circumference - 9.688_448_220_547_675).abs() < 1.0e-8);
}

#[test]
fn constructive_curves_preserve_typed_evaluator_cancellation() {
    let (document, topology, registry) = runmat_geometry_fixtures::exact_circle();
    let runmat_geometry_core::GeometryModel::ExactBRep { model } = &document.model else {
        panic!("fixture must be exact");
    };
    let evaluator =
        runmat_geometry_core::PortableExactEvaluator::new(&registry, &topology, model).unwrap();
    let metric = UniformCurveMetric::from_target_size_m(0.25).unwrap();
    let error = discretize_shared_curves(
        &topology,
        &evaluator,
        &evaluator,
        &metric,
        &CancelledControl,
        shared_options(),
    )
    .unwrap_err();
    assert_eq!(
        error.kind,
        SharedCurveErrorKind::GeometryEvaluation(
            runmat_geometry_core::GeometryEvaluationErrorKind::Cancelled
        )
    );
}

#[test]
fn singular_edge_preserves_pcurve_interval_as_one_collapsed_mesh_node() {
    let (document, topology, registry) = runmat_geometry_fixtures::exact_singular_edge();
    let runmat_geometry_core::GeometryModel::ExactBRep { model } = &document.model else {
        panic!("fixture must be exact");
    };
    let evaluator =
        runmat_geometry_core::PortableExactEvaluator::new(&registry, &topology, model).unwrap();
    let metric = CountingMetric::new();
    let options = shared_options();
    let mesh = discretize_shared_curves(
        &topology,
        &evaluator,
        &evaluator,
        &metric,
        &UnlimitedControl,
        options,
    )
    .unwrap();
    let curve = &mesh.edges[0];
    assert_eq!(curve.nodes.len(), 2);
    assert_eq!(curve.nodes[0].node_id, curve.nodes[1].node_id);
    assert_eq!(
        curve.nodes[0].coordinates_m.canonical_value(),
        [0.0, 0.0, 1.0]
    );
    assert_eq!(
        curve.nodes[0].coordinates_m.canonical_value(),
        curve.nodes[1].coordinates_m.canonical_value()
    );
    assert_eq!(curve.nodes[0].arc_length_m.canonical_value(), 0.0);
    assert_eq!(curve.nodes[1].arc_length_m.canonical_value(), 0.0);
    assert_eq!(curve.face_uses[0].node_uv[0], [0.0, PI / 2.0]);
    assert_eq!(curve.face_uses[0].node_uv[1], [TAU, PI / 2.0]);
    assert_eq!(
        curve.metric_resolution,
        CurveMetricResolutionEvidence::DegenerateTopologicalCollapse
    );
    assert_eq!(metric.calls.load(Ordering::Relaxed), 0);

    let encoded = encode_shared_curve_mesh(&mesh, &topology).unwrap();
    assert_eq!(decode_shared_curve_mesh(&encoded, &topology).unwrap(), mesh);
    let report = validate_shared_curve_geometry(
        &mesh,
        &topology,
        &evaluator,
        &evaluator,
        &metric,
        &UnlimitedControl,
        options,
    )
    .unwrap();
    assert_eq!(report.metric_evaluation_count, 0);
    assert_eq!(metric.calls.load(Ordering::Relaxed), 0);

    let mut fabricated_metric = mesh.clone();
    fabricated_metric.edges[0].metric_resolution = CurveMetricResolutionEvidence::Evaluated {
        active_sources: vec![runmat_meshing_core::MetricSourceKind::Global],
        evaluation_count: 2,
        applied_contribution_count: 0,
        minimum_tangent_target_size_m: 1.0,
        maximum_tangent_target_size_m: 1.0,
        clipped_contribution_count: 0,
        rejected_contribution_count: 0,
    };
    assert!(fabricated_metric.validate_against(&topology).is_err());

    let mut fabricated_length = mesh;
    fabricated_length.edges[0].nodes[1].arc_length_m = runmat_types::physical::Length::new(-0.0);
    assert!(fabricated_length.validate_against(&topology).is_err());
}

#[test]
fn declared_degenerate_edge_must_geometrically_collapse() {
    let (document, topology, registry) = runmat_geometry_fixtures::exact_circle();
    let runmat_geometry_core::GeometryModel::ExactBRep { model } = &document.model else {
        panic!("fixture must be exact");
    };
    let evaluator =
        runmat_geometry_core::PortableExactEvaluator::new(&registry, &topology, model).unwrap();
    let mut false_topology = topology.clone();
    false_topology.edges[0].is_degenerate = true;
    false_topology.edges[0].is_periodic = false;
    let error = discretize_shared_curves(
        &false_topology,
        &evaluator,
        &evaluator,
        &CountingMetric::new(),
        &UnlimitedControl,
        shared_options(),
    )
    .unwrap_err();
    assert_eq!(error.kind, SharedCurveErrorKind::GeometricMismatch);
    assert_eq!(error.field, "degenerate exact edge");
}

#[test]
fn resolved_curve_metric_combines_all_incident_typed_sources() {
    let (document, topology, registry) = runmat_geometry_fixtures::exact_circle();
    let runmat_geometry_core::GeometryModel::ExactBRep { model } = &document.model else {
        panic!("fixture must be exact");
    };
    let evaluator =
        runmat_geometry_core::PortableExactEvaluator::new(&registry, &topology, model).unwrap();
    let request = resolved_metric_request(&topology);
    let metric = ResolvedCurveMetricField::new(&topology, &request).unwrap();
    let edge = &topology.edges[0];
    let evaluation = metric
        .evaluate(CurveMetricQuery {
            edge_id: &edge.id,
            parameter: 0.0,
            point_m: [1.0, 0.0, 0.0],
            unit_tangent: [0.0, 1.0, 0.0],
        })
        .unwrap();
    assert_eq!(evaluation.metric.xx, 1.0);
    assert_eq!(evaluation.metric.yy, 1.0);
    assert_eq!(evaluation.metric.zz, 1.0);
    assert_eq!(evaluation.applied_contribution_count, 4);
    assert_eq!(
        evaluation.active_sources,
        vec![
            runmat_meshing_core::MetricSourceKind::Global,
            runmat_meshing_core::MetricSourceKind::Region,
            runmat_meshing_core::MetricSourceKind::Curve,
            runmat_meshing_core::MetricSourceKind::Face,
            runmat_meshing_core::MetricSourceKind::Feature,
        ]
    );

    let mesh = discretize_shared_curves(
        &topology,
        &evaluator,
        &evaluator,
        &metric,
        &UnlimitedControl,
        shared_options(),
    )
    .unwrap();
    let CurveMetricResolutionEvidence::Evaluated {
        active_sources,
        applied_contribution_count,
        ..
    } = &mesh.edges[0].metric_resolution
    else {
        panic!("ordinary edge must retain evaluated metric evidence")
    };
    assert_eq!(active_sources, &evaluation.active_sources);
    assert!(*applied_contribution_count > 4);

    let mut unknown = request;
    let runmat_meshing_core::MetricContributionScope::Entity { entity_id } =
        &mut unknown.contributions[1].scope
    else {
        panic!("curve contribution must remain entity-scoped")
    };
    entity_id.source_topology_id = "unknown-edge".into();
    assert_eq!(
        ResolvedCurveMetricField::new(&topology, &unknown)
            .unwrap_err()
            .kind,
        SharedCurveErrorKind::InvalidRequest
    );
}

#[test]
fn resolved_curve_metric_grades_fine_edge_constraints_across_topology_adjacency() {
    let (_, base, _) = runmat_geometry_fixtures::exact_circle();
    let topology = repeated_circle_topology(&base, 2);
    let request = runmat_meshing_core::MetricFieldRequest {
        wall_layers: Vec::new(),
        entity_supports: Vec::new(),
        located_sources: Vec::new(),
        combination: runmat_meshing_core::MetricCombinationRule::MostRestrictiveIntersection,
        global_metric: runmat_meshing_core::MetricTensor3::isotropic_length_m(1.0).unwrap(),
        maximum_grading_ratio: 2.0,
        contributions: vec![runmat_meshing_core::MetricContribution {
            source: runmat_meshing_core::MetricSourceKind::Curve,
            scope: runmat_meshing_core::MetricContributionScope::Entity {
                entity_id: topology.edges[0].id.clone(),
            },
            metric: runmat_meshing_core::MetricTensor3::isotropic_length_m(0.1).unwrap(),
        }],
        cells_across_gap: None,
    };
    let metric = ResolvedCurveMetricField::new(&topology, &request).unwrap();
    let evaluation = metric
        .evaluate(CurveMetricQuery {
            edge_id: &topology.edges[1].id,
            parameter: 0.0,
            point_m: [1.0, 0.0, 0.0],
            unit_tangent: [0.0, 1.0, 0.0],
        })
        .unwrap();

    assert!((evaluation.metric.xx - 25.0).abs() <= 16.0 * f64::EPSILON * 25.0);
    assert_eq!(
        evaluation.active_sources,
        vec![
            runmat_meshing_core::MetricSourceKind::Global,
            runmat_meshing_core::MetricSourceKind::Curve,
        ]
    );
    // The shared face trace retains the adjacent curve's source provenance.
    assert_eq!(evaluation.applied_contribution_count, 1);
    // Edge grading and the conservatively rounded face trace each tighten once.
    assert_eq!(evaluation.clipped_contribution_count, 2);
}

#[test]
fn exact_curve_curvature_becomes_a_typed_cancellable_metric_source() {
    let (document, topology, registry) = runmat_geometry_fixtures::exact_circle();
    let runmat_geometry_core::GeometryModel::ExactBRep { model } = &document.model else {
        panic!("fixture must be exact")
    };
    let evaluator =
        runmat_geometry_core::PortableExactEvaluator::new(&registry, &topology, model).unwrap();
    let request = runmat_meshing_core::MetricFieldRequest {
        wall_layers: Vec::new(),
        entity_supports: Vec::new(),
        located_sources: Vec::new(),
        combination: runmat_meshing_core::MetricCombinationRule::MostRestrictiveIntersection,
        global_metric: runmat_meshing_core::MetricTensor3::isotropic_length_m(1.0).unwrap(),
        maximum_grading_ratio: 1.3,
        contributions: Vec::new(),
        cells_across_gap: None,
    };
    let quality = runmat_meshing_core::CurveQualityTargets {
        maximum_chordal_deviation_m: runmat_types::physical::Length::new(0.001),
        maximum_tangent_change_degrees: 5.0,
        minimum_metric_edge_length: 0.01,
        maximum_metric_edge_length: 1.5,
    };
    let surface_quality = runmat_meshing_core::SurfaceQualityTargets {
        minimum_metric_edge_length: 0.1,
        minimum_metric_angle_degrees: 20.0,
        maximum_physical_aspect_ratio: 10.0,
        maximum_chordal_deviation_m: runmat_types::physical::Length::new(0.001),
        maximum_normal_deviation_degrees: 5.0,
    };
    let derived = derive_curve_geometry_metric(
        &topology,
        &evaluator,
        &UnlimitedControl,
        &request,
        quality_targets(quality, surface_quality),
    )
    .unwrap();

    assert_eq!(derived.contributions.len(), 2);
    assert_eq!(
        derived.contributions[0].source,
        runmat_meshing_core::MetricSourceKind::Curve
    );
    assert_eq!(
        derived.contributions[1].source,
        runmat_meshing_core::MetricSourceKind::Feature
    );
    assert!(derived.contributions[0].metric.xx > 100.0);
    let cancelled = derive_curve_geometry_metric(
        &topology,
        &evaluator,
        &CancelledControl,
        &request,
        quality_targets(quality, surface_quality),
    )
    .unwrap_err();
    assert_eq!(
        cancelled.kind,
        SharedCurveErrorKind::GeometryEvaluation(
            runmat_geometry_core::GeometryEvaluationErrorKind::Cancelled
        )
    );

    let (document, mut topology, mut registry) = runmat_geometry_fixtures::exact_circle();
    topology.faces[0].periodic_u = true;
    registry.pcurves[0].implementation =
        runmat_geometry_core::ExactPcurveImplementation::Portable {
            definition: runmat_geometry_core::ExactPcurveDefinition::Line {
                origin_uv: [0.0, 0.0],
                direction_uv_per_parameter: [1.0, 0.0],
                domain: runmat_geometry_core::ParameterRange {
                    start: 0.0,
                    end: TAU,
                },
            },
        };
    registry.surfaces[0].implementation =
        runmat_geometry_core::ExactSurfaceImplementation::Portable {
            definition: runmat_geometry_core::ExactSurfaceDefinition::Cylinder {
                origin_m: runmat_types::physical::Quantity::<
                    runmat_types::physical::kind::Position,
                    _,
                >::new([0.0, 0.0, 0.0]),
                x_axis: [1.0, 0.0, 0.0],
                y_axis: [0.0, 1.0, 0.0],
                axis_m_per_v: [0.0, 0.0, 1.0],
                radius_m: runmat_types::physical::Length::new(1.0),
                domains: [
                    runmat_geometry_core::ParameterRange {
                        start: 0.0,
                        end: TAU,
                    },
                    runmat_geometry_core::ParameterRange {
                        start: -1.0,
                        end: 1.0,
                    },
                ],
            },
        };
    let runmat_geometry_core::GeometryModel::ExactBRep { model } = &document.model else {
        panic!("fixture must be exact")
    };
    let evaluator =
        runmat_geometry_core::PortableExactEvaluator::new(&registry, &topology, model).unwrap();
    let derived = derive_curve_geometry_metric(
        &topology,
        &evaluator,
        &UnlimitedControl,
        &request,
        quality_targets(quality, surface_quality),
    )
    .unwrap();
    assert_eq!(
        derived
            .contributions
            .iter()
            .map(|contribution| contribution.source)
            .collect::<Vec<_>>(),
        vec![
            runmat_meshing_core::MetricSourceKind::Curve,
            runmat_meshing_core::MetricSourceKind::Face,
            runmat_meshing_core::MetricSourceKind::Feature,
        ]
    );
}

#[test]
fn canonical_edge_batches_join_independently_of_layout_and_completion_order() {
    let (document, base_topology, registry) = runmat_geometry_fixtures::exact_circle();
    let runmat_geometry_core::GeometryModel::ExactBRep { model } = &document.model else {
        panic!("fixture must be exact");
    };
    let evaluator =
        runmat_geometry_core::PortableExactEvaluator::new(&registry, &base_topology, model)
            .unwrap();
    let topology = repeated_circle_topology(&base_topology, 5);
    let metric = UniformCurveMetric::from_target_size_m(0.25).unwrap();
    let options = shared_options();
    let execute_layout = |maximum_edges| {
        let descriptors = curve_partition_descriptors(&topology, maximum_edges).unwrap();
        let mut batches = descriptors
            .into_iter()
            .map(|partition| {
                discretize_shared_curve_partition(
                    &topology,
                    &evaluator,
                    &evaluator,
                    &metric,
                    &UnlimitedControl,
                    options,
                    partition,
                )
                .unwrap()
            })
            .collect::<Vec<_>>();
        batches.reverse();
        join_shared_curve_batches(&topology, batches).unwrap()
    };
    let single_edge_batches = execute_layout(1);
    let three_edge_batches = execute_layout(3);
    assert_eq!(single_edge_batches, three_edge_batches);
    assert_eq!(
        encode_shared_curve_mesh(&single_edge_batches, &topology).unwrap(),
        encode_shared_curve_mesh(&three_edge_batches, &topology).unwrap()
    );

    let descriptors = curve_partition_descriptors(&topology, 2).unwrap();
    let incomplete = descriptors
        .into_iter()
        .take(2)
        .map(|partition| {
            discretize_shared_curve_partition(
                &topology,
                &evaluator,
                &evaluator,
                &metric,
                &UnlimitedControl,
                options,
                partition,
            )
            .unwrap()
        })
        .collect();
    assert!(join_shared_curve_batches(&topology, incomplete).is_err());

    let descriptors = curve_partition_descriptors(&topology, 2).unwrap();
    let first = discretize_shared_curve_partition(
        &topology,
        &evaluator,
        &evaluator,
        &metric,
        &UnlimitedControl,
        options,
        descriptors[0].clone(),
    )
    .unwrap();
    let encoded = encode_shared_curve_batch(&first, &topology).unwrap();
    assert_eq!(
        decode_shared_curve_batch(&encoded, &topology).unwrap(),
        first
    );
    assert_eq!(
        encode_shared_curve_batch(
            &decode_shared_curve_batch(&encoded, &topology).unwrap(),
            &topology
        )
        .unwrap(),
        encoded
    );
    assert!(
        super::batch_codec::decode_with_byte_limit(&encoded, &topology, encoded.len() - 1).is_err()
    );

    let mut trailing = encoded.clone();
    trailing.push(0);
    assert!(decode_shared_curve_batch(&trailing, &topology).is_err());

    let mut corrupt = encoded;
    corrupt[0] ^= 1;
    assert!(decode_shared_curve_batch(&corrupt, &topology).is_err());

    let mut substituted = first.clone();
    substituted.edges[1] = single_edge_batches.edges[2].clone();
    assert!(encode_shared_curve_batch(&substituted, &topology).is_err());

    let duplicate = vec![first.clone(), first];
    assert!(join_shared_curve_batches(&topology, duplicate).is_err());
}

#[test]
fn curve_partition_policy_automatically_bounds_join_fan_in() {
    let (_, topology, _) = runmat_geometry_fixtures::exact_circle();
    assert!(curve_partition_descriptors(&topology, 0).is_err());
    let descriptors =
        curve_partition_descriptors(&repeated_circle_topology(&topology, 4_097), 1).unwrap();
    assert_eq!(descriptors.len(), 63);
    assert_eq!(
        descriptors
            .iter()
            .map(|descriptor| descriptor.entity_range.as_ref().unwrap().entity_count)
            .sum::<u64>(),
        4_097
    );
}

fn shared_options() -> SharedCurveDiscretizationOptions {
    SharedCurveDiscretizationOptions {
        resolution: CurveResolutionPolicy {
            maximum_chordal_deviation_m: runmat_types::physical::Length::new(0.01),
            maximum_tangent_change_rad: 0.2,
            minimum_metric_edge_length: 0.1,
            maximum_metric_edge_length: 1.0,
        },
        maximum_nodes_per_edge: 1_024,
        maximum_subdivision_depth: 20,
        geometry_absolute_error_m: runmat_types::physical::Length::new(1.0e-10),
        pcurve_absolute_error: 1.0e-10,
        arc_length_absolute_error_m: runmat_types::physical::Length::new(1.0e-10),
    }
}

fn resolved_metric_request(
    topology: &runmat_geometry_core::ExactBRepTopology,
) -> runmat_meshing_core::MetricFieldRequest {
    let unit = runmat_meshing_core::MetricTensor3::isotropic_length_m(1.0).unwrap();
    runmat_meshing_core::MetricFieldRequest {
        wall_layers: Vec::new(),
        entity_supports: Vec::new(),
        located_sources: Vec::new(),
        combination: runmat_meshing_core::MetricCombinationRule::MostRestrictiveIntersection,
        global_metric: unit,
        maximum_grading_ratio: 1.3,
        contributions: vec![
            runmat_meshing_core::MetricContribution {
                source: runmat_meshing_core::MetricSourceKind::Region,
                scope: runmat_meshing_core::MetricContributionScope::Region {
                    region_id: topology.regions[0].id.clone(),
                },
                metric: unit,
            },
            runmat_meshing_core::MetricContribution {
                source: runmat_meshing_core::MetricSourceKind::Curve,
                scope: runmat_meshing_core::MetricContributionScope::Entity {
                    entity_id: topology.edges[0].id.clone(),
                },
                metric: unit,
            },
            runmat_meshing_core::MetricContribution {
                source: runmat_meshing_core::MetricSourceKind::Face,
                scope: runmat_meshing_core::MetricContributionScope::Entity {
                    entity_id: topology.faces[0].id.clone(),
                },
                metric: unit,
            },
            runmat_meshing_core::MetricContribution {
                source: runmat_meshing_core::MetricSourceKind::Feature,
                scope: runmat_meshing_core::MetricContributionScope::Entity {
                    entity_id: topology.vertices[0].id.clone(),
                },
                metric: unit,
            },
        ],
        cells_across_gap: None,
    }
}

struct UnlimitedControl;

struct CountingMetric {
    calls: AtomicU64,
}

impl CountingMetric {
    fn new() -> Self {
        Self {
            calls: AtomicU64::new(0),
        }
    }
}

impl CurveMetricField for CountingMetric {
    fn evaluate(
        &self,
        _query: CurveMetricQuery<'_>,
    ) -> Result<CurveMetricEvaluation, SharedCurveError> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        panic!("a degenerate edge must not request a tangent metric")
    }
}

impl runmat_geometry_core::GeometryEvaluationControl for UnlimitedControl {
    fn checkpoint(&self) -> Result<(), runmat_geometry_core::GeometryEvaluationError> {
        Ok(())
    }

    fn consume_iterations(
        &self,
        _count: u64,
    ) -> Result<(), runmat_geometry_core::GeometryEvaluationError> {
        Ok(())
    }

    fn consume_search_work(
        &self,
        _count: u64,
    ) -> Result<(), runmat_geometry_core::GeometryEvaluationError> {
        Ok(())
    }

    fn consume_allocation_bytes(
        &self,
        _count: u64,
    ) -> Result<(), runmat_geometry_core::GeometryEvaluationError> {
        Ok(())
    }
}

struct CancelledControl;

impl runmat_geometry_core::GeometryEvaluationControl for CancelledControl {
    fn checkpoint(&self) -> Result<(), runmat_geometry_core::GeometryEvaluationError> {
        Err(runmat_geometry_core::GeometryEvaluationError::new(
            runmat_geometry_core::GeometryEvaluationErrorKind::Cancelled,
            "cancelled by test",
        ))
    }

    fn consume_iterations(
        &self,
        _count: u64,
    ) -> Result<(), runmat_geometry_core::GeometryEvaluationError> {
        self.checkpoint()
    }

    fn consume_search_work(
        &self,
        _count: u64,
    ) -> Result<(), runmat_geometry_core::GeometryEvaluationError> {
        self.checkpoint()
    }

    fn consume_allocation_bytes(
        &self,
        _count: u64,
    ) -> Result<(), runmat_geometry_core::GeometryEvaluationError> {
        self.checkpoint()
    }
}

fn circle_mesh(topology: &runmat_geometry_core::ExactBRepTopology) -> SharedCurveMesh {
    let edge = &topology.edges[0];
    let coedge = &topology.coedges[0];
    let parameter_range = ParameterRange {
        start: 0.0,
        end: TAU,
    };
    let nodes = [
        (0.0, 0.0, [1.0, 0.0, 0.0], edge.start_vertex_id.clone()),
        (PI, PI, [-1.0, 0.0, 0.0], None),
        (TAU, TAU, [1.0, 0.0, 0.0], edge.end_vertex_id.clone()),
    ]
    .into_iter()
    .map(
        |(parameter, arc_length_m, coordinates_m, source_vertex_id)| SharedCurveNode {
            node_id: source_vertex_id.as_ref().map_or_else(
                || shared_curve_interior_node_id(&edge.id, parameter),
                shared_curve_vertex_node_id,
            ),
            source_vertex_id,
            parameter,
            arc_length_m: runmat_types::physical::Length::new(arc_length_m),
            coordinates_m: runmat_types::physical::Quantity::<
                runmat_types::physical::kind::Position,
                _,
            >::new(coordinates_m),
        },
    )
    .collect();
    SharedCurveMesh {
        schema_version: SHARED_CURVE_MESH_SCHEMA_VERSION,
        edges: vec![SharedCurve {
            source_edge_id: edge.id.clone(),
            parameter_range,
            nodes,
            face_uses: vec![SharedCurveFaceUse {
                coedge_id: coedge.id.clone(),
                face_id: coedge.face_id.clone(),
                orientation: coedge.orientation,
                seam_image: coedge.seam_image,
                node_uv: vec![[0.0, 0.0], [PI, 0.0], [TAU, 0.0]],
            }],
            requested: CurveResolutionPolicy {
                maximum_chordal_deviation_m: runmat_types::physical::Quantity::<
                    runmat_types::physical::kind::Length,
                    _,
                >::new(0.1),
                maximum_tangent_change_rad: PI,
                minimum_metric_edge_length: 0.5,
                maximum_metric_edge_length: 4.0,
            },
            achieved: CurveResolutionEvidence {
                maximum_chordal_deviation_m: runmat_types::physical::Quantity::<
                    runmat_types::physical::kind::Length,
                    _,
                >::new(0.05),
                maximum_tangent_change_rad: PI,
                minimum_metric_edge_length: 2.0,
                maximum_metric_edge_length: 2.0,
            },
            metric_resolution: CurveMetricResolutionEvidence::Evaluated {
                active_sources: vec![runmat_meshing_core::MetricSourceKind::Global],
                evaluation_count: 3,
                applied_contribution_count: 0,
                minimum_tangent_target_size_m: 1.0,
                maximum_tangent_target_size_m: 1.0,
                clipped_contribution_count: 0,
                rejected_contribution_count: 0,
            },
        }],
    }
}

fn repeated_circle_topology(
    base: &runmat_geometry_core::ExactBRepTopology,
    edge_count: usize,
) -> runmat_geometry_core::ExactBRepTopology {
    let mut topology = base.clone();
    topology.edges = (0..edge_count)
        .map(|index| {
            let mut edge = base.edges[0].clone();
            edge.id.source_topology_id = format!("edge:{index:04}");
            edge
        })
        .collect();
    topology.coedges = topology
        .edges
        .iter()
        .enumerate()
        .map(|(index, edge)| {
            let mut coedge = base.coedges[0].clone();
            coedge.id.source_topology_id = format!("coedge:{index:04}");
            coedge.edge_id = edge.id.clone();
            coedge
        })
        .collect();
    topology
}

/// Curve and surface targets with the default volume target (radius-edge ratio 10).
fn quality_targets(
    curve: runmat_meshing_core::CurveQualityTargets,
    surface: runmat_meshing_core::SurfaceQualityTargets,
) -> runmat_meshing_core::MeshingQualityTargets {
    runmat_meshing_core::MeshingQualityTargets {
        curve,
        surface,
        volume: runmat_meshing_core::VolumeQualityTargets {
            maximum_radius_edge_ratio: 10.0,
            minimum_scaled_jacobian: 0.001,
            maximum_metric_edge_length: 1.0,
            maximum_non_orthogonality_degrees: None,
        },
    }
}
