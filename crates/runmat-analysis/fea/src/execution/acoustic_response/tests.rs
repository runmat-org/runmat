use super::*;
use crate::fixtures::{fixture_model, replace_fixture_excitations, FixtureId};
use crate::topology::test_meshes::quadratic_slab_mesh;
use runmat_analysis_core::{MaterialAcousticModel, PropertyRegionTarget};

fn model(step: ProcedureStep) -> AnalysisModel {
    let mut model = fixture_model(FixtureId::CantileverLinearStatic);
    replace_fixture_excitations(&mut model, Vec::new());
    model.constraints.clear();
    model.boundaries = vec![runmat_analysis_core::AnalysisBoundary {
        boundary_id: "closed_end".into(),
        target: runmat_analysis_core::RegionTarget::boundary(
            runmat_meshing_core::fixtures::fixture_face("slab_left"),
        ),
        operator: runmat_analysis_core::BoundaryOperator::AcousticRigidWall,
    }];
    model.materials[0].acoustic = Some(MaterialAcousticModel {
        speed_of_sound_m_per_s: runmat_types::physical::Quantity::new(2.0),
        damping_ratio: runmat_types::physical::Quantity::new(0.0),
    });
    model.materials[0].mass_density_kg_per_m3 = Some(runmat_types::physical::Quantity::new(3.0));
    model.material_assignments[0].target =
        PropertyRegionTarget::solid(runmat_meshing_core::fixtures::fixture_solid("slab"));
    model.sequence.steps = vec![step];
    model
}

fn modal_workload() -> AcousticResponseWorkload {
    AcousticResponseWorkload {
        model: model(ProcedureStep::acoustic_modal("cavity", 4)),
        step_id: ProcedureStepId("cavity".into()),
        solver: AcousticResponseSolver::Modal {
            policy: AcousticModalPolicy::default(),
        },
    }
}

#[test]
fn cavity_modes_publish_exact_mode_samples_frequencies_and_state() {
    let mesh = quadratic_slab_mesh(3);
    let workload = modal_workload();
    let result = workload.execute(&mesh).unwrap();
    let cold = AcousticResponseSolverResult::from_canonical_bytes_for(
        &result.canonical_bytes().unwrap(),
        &workload,
        &mesh,
    )
    .unwrap();
    assert_eq!(cold, result);
    assert_eq!(result.samples().len(), 4);
    let AcousticResponseDiagnostics::Modal { frequencies_hz, .. } = result.diagnostics() else {
        panic!("modal diagnostics");
    };
    assert!(frequencies_hz[0].abs() < 1e-5);
    for value in &frequencies_hz[1..] {
        assert!((value - 1.0).abs() < 5e-3, "{frequencies_hz:?}");
    }
    let receipt = AcousticResponseNumericalReceiptArtifact::new(&workload, &result, &mesh).unwrap();
    receipt.validate_against(&workload, &result, &mesh).unwrap();
    let request = result.native_field_request_from_result().unwrap();
    let fields = result.recover_native_fields_from_result(&request).unwrap();
    assert_eq!(fields.fields().len(), 4);
    let profiles = result
        .state_publication_profiles(Digest::sha256(result.canonical_bytes().unwrap()))
        .unwrap();
    let [state_request] = result
        .state_publication_requests()
        .unwrap()
        .try_into()
        .unwrap();
    let state = crate::execution::CanonicalSemanticState::from_acoustic_response_publication(
        &state_request,
        &result,
    )
    .unwrap();
    assert_eq!(state.kind, StateKind::AcousticModes);
    assert!(profiles.entry(&state_request).is_ok());
}

#[test]
fn transient_retains_the_final_field_and_energy_at_every_step() {
    let mesh = quadratic_slab_mesh(2);
    let workload = AcousticResponseWorkload {
        model: model(ProcedureStep::acoustic_transient("pulse", 0.1, 10)),
        step_id: ProcedureStepId("pulse".into()),
        solver: AcousticResponseSolver::Transient {
            policy: AcousticTransientPolicy::default(),
        },
    };
    let result = workload.execute(&mesh).unwrap();
    // Without sampled outputs only the final field is retained; energy covers all 11 points.
    assert_eq!(result.samples().len(), 1);
    assert_eq!(
        result.samples()[0],
        crate::results::field::RecoveredFieldSample::TimeSeconds(0.1)
    );
    let crate::execution::AcousticResponseDiagnostics::Transient {
        time_points_s,
        acoustic_energy_j,
        ..
    } = result.diagnostics()
    else {
        panic!("transient diagnostics")
    };
    assert_eq!(time_points_s.len(), 11);
    assert_eq!(acoustic_energy_j.len(), 11);
    AcousticResponseNumericalReceiptArtifact::new(&workload, &result, &mesh).unwrap();
    let mut with_output = workload.clone();
    with_output.model.sequence.steps[0].observations.push(
        runmat_analysis_core::ObservationRequest::Diagnostic(
            runmat_analysis_core::DiagnosticObservation {
                observation_id: runmat_analysis_core::ObservationId("balance".into()),
                diagnostic: runmat_analysis_core::DiagnosticKind::Balance,
                sampling: runmat_analysis_core::SamplingPolicy::Final,
                retention: runmat_analysis_core::RetentionPolicy::Canonical,
            },
        ),
    );
    assert!(with_output
        .validate()
        .unwrap_err()
        .to_string()
        .contains(PRESSURE_TRANSIENT_OUTPUTS));
}

#[test]
fn a_transient_takes_reductions_and_last_values_of_its_pressure() {
    use runmat_analysis_core::*;
    let mut workload = authored_transient(vec![0.0, 0.001]);
    let ObservationRequest::History(history) =
        workload.model.sequence.steps[0].observations[0].clone()
    else {
        unreachable!()
    };
    let maximum = ReductionPolicy {
        spatial: SpatialReduction::Maximum,
        series: SeriesReduction::None,
        extrema_ties: ExtremaTiePolicy::FirstCanonical,
    };
    let mut sampled = history.clone();
    sampled.observation_id = ObservationId("largest_history".into());
    sampled.reduction = Some(maximum.clone());
    let mut last = sampled.clone();
    last.observation_id = ObservationId("largest".into());
    last.sampling = SamplingPolicy::Final;
    let mut velocity = last.clone();
    velocity.quantity = ObservationQuantity::AcousticParticleVelocity;
    workload.model.sequence.steps[0].observations = vec![
        ObservationRequest::History(sampled),
        ObservationRequest::Reduction(last),
    ];
    workload.validate().unwrap();
    // The end time stays available to the last value beside the sampled times.
    let result = workload.execute(&quadratic_slab_mesh(2)).unwrap();
    assert_eq!(
        result.samples().last(),
        Some(&crate::results::field::RecoveredFieldSample::TimeSeconds(
            0.002
        ))
    );
    assert!(!is_pressure_transient_output(
        &ObservationRequest::Reduction(velocity)
    ));
}

fn authored_transient(times: Vec<f64>) -> AcousticResponseWorkload {
    use runmat_analysis_core::{
        ComplexRepresentation, CompressionPolicy, CoordinateFrame, FieldLocation,
        ObservationComponent, ObservationCostPolicy, ObservationId, ObservationPurpose,
        ObservationQuantity, ObservationRequest, ObservationSpec, ObservationStoragePolicy,
        ObservationTarget, ObservationValueShape, PartialAccessPolicy, RecoveryPolicy,
        RetentionPolicy, SamplingPolicy, SignConvention, SignalPrecision,
    };
    let mut step = ProcedureStep::acoustic_transient("pulse", 0.002, 20);
    step.accuracy.resources.maximum_samples = 21;
    step.observations = vec![ObservationRequest::History(ObservationSpec {
        observation_id: ObservationId("pressure_history".into()),
        quantity: ObservationQuantity::AcousticPressure,
        value_shape: ObservationValueShape::Scalar,
        target: ObservationTarget::WholeModel,
        source_location: FieldLocation::Node,
        output_location: FieldLocation::Node,
        recovery: RecoveryPolicy::Native,
        component: ObservationComponent::All,
        frame: CoordinateFrame::Global,
        sign_convention: SignConvention::Native,
        complex_representation: ComplexRepresentation::Real,
        sampling: SamplingPolicy::TimeSeconds(times.clone()),
        reduction: None,
        storage: ObservationStoragePolicy {
            precision: SignalPrecision::Real64,
            compression: CompressionPolicy::Lossless,
            retention: RetentionPolicy::ExplicitSamples {
                maximum_count: times.len(),
            },
            partial_access: PartialAccessPolicy::ManifestAndChunks,
        },
        purpose: ObservationPurpose::Publication,
        cost: ObservationCostPolicy::Automatic,
    })];
    AcousticResponseWorkload {
        model: model(step),
        step_id: ProcedureStepId("pulse".into()),
        solver: AcousticResponseSolver::Transient {
            policy: AcousticTransientPolicy::default(),
        },
    }
}

#[test]
fn authored_decimal_time_is_a_checked_grid_label_and_cold_identity() {
    let mesh = quadratic_slab_mesh(2);
    let workload = authored_transient(vec![0.0, 0.3e-3, 2e-3]);
    let result = workload.execute(&mesh).unwrap();
    assert_eq!(
        result.samples(),
        &[
            crate::results::field::RecoveredFieldSample::TimeSeconds(0.0),
            crate::results::field::RecoveredFieldSample::TimeSeconds(0.3e-3),
            crate::results::field::RecoveredFieldSample::TimeSeconds(2e-3),
        ]
    );
    let bytes = result.canonical_bytes().unwrap();
    let cold =
        AcousticResponseSolverResult::from_canonical_bytes_for(&bytes, &workload, &mesh).unwrap();
    assert_eq!(cold, result);
    assert_eq!(
        cold.source_result_identity().unwrap(),
        result.source_result_identity().unwrap()
    );

    let off_grid = authored_transient(vec![0.0, 0.35e-3, 2e-3]);
    assert!(off_grid
        .validate()
        .unwrap_err()
        .to_string()
        .contains("not an accepted transient time point"));
    let mut ambiguous = authored_transient(vec![0.0, 0.3e-3, 2e-3]);
    if let runmat_analysis_core::ObservationRequest::History(spec) =
        &mut ambiguous.model.sequence.steps[0].observations[0]
    {
        spec.sampling = runmat_analysis_core::SamplingPolicy::TimeSeconds(vec![
            0.0,
            0.3e-3,
            0.00030000000000000003,
            2e-3,
        ]);
        spec.storage.retention =
            runmat_analysis_core::RetentionPolicy::ExplicitSamples { maximum_count: 4 };
    }
    assert!(ambiguous
        .validate()
        .unwrap_err()
        .to_string()
        .contains("distinct authored acoustic times name one solver time point"));
}

#[test]
fn result_ceiling_covers_real_encodings_as_the_mesh_grows() {
    use crate::planning::resource::{
        acoustic_response_result_payload_bytes_upper_bound,
        output_bound_tests::{assert_covers, OutputSize},
    };
    let workload = modal_workload();
    let sizes = [2, 3, 4].map(|cells| {
        let mesh = quadratic_slab_mesh(cells);
        OutputSize::new(
            acoustic_response_result_payload_bytes_upper_bound(&workload, &mesh).unwrap(),
            workload
                .execute(&mesh)
                .unwrap()
                .canonical_bytes()
                .unwrap()
                .len(),
        )
    });
    assert_covers("acoustic modal response", &sizes);
}

/// The output `analysis.cavity.field.node.acoustic_pressure`.
fn mode_shapes() -> ObservationRequest {
    let ObservationRequest::History(spec) = crate::tests::nodal_history_observation(
        "mode_shapes",
        ObservationQuantity::AcousticPressure,
        SamplingPolicy::Final,
    ) else {
        unreachable!()
    };
    ObservationRequest::Field(spec)
}

#[test]
fn a_rigid_box_gives_its_cosine_mode_shapes_for_the_pressure_output() {
    const SIZE: [f64; 3] = [2.0, 1.4, 0.9];
    const C: f64 = 343.0;
    let mesh = runmat_meshing_core::fixtures::elevate_planar_tet4_fixture(
        runmat_meshing_core::fixtures::layered_box_mesh([6, 4, 3], SIZE, &[(SIZE[1] + 1.0, "air")]),
    );
    let mut workload = modal_workload();
    workload.model.material_assignments[0].target = PropertyRegionTarget::all_solids();
    workload.model.materials[0].acoustic = Some(MaterialAcousticModel {
        speed_of_sound_m_per_s: runmat_types::physical::Quantity::new(C),
        damping_ratio: runmat_types::physical::Quantity::new(0.0),
    });
    workload.model.boundaries[0].target = runmat_analysis_core::RegionTarget::boundary(
        runmat_meshing_core::fixtures::fixture_face("air_x_min"),
    );
    let mut step = ProcedureStep::acoustic_modal("cavity", 5);
    step.observations = vec![mode_shapes()];
    assert!(runmat_analysis_core::published_as_step_run_field(
        &step,
        &step.observations[0]
    ));
    workload.model.sequence.steps = vec![step];
    let result = workload.execute(&mesh).unwrap();
    let fields = result.published_fields().unwrap();
    let field = |id: &str| {
        fields
            .iter()
            .find(|field| field.field_id == id)
            .unwrap()
            .as_host_f64()
            .unwrap()
    };
    let frequencies = field("modal.frequency_hz");
    // f = c/2 sqrt((l/Lx)^2 + (m/Ly)^2 + (n/Lz)^2), p = cos(l pi x/Lx) cos(m pi y/Ly) cos(n pi z/Lz).
    for (mode, orders) in [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [2, 0, 0]]
        .into_iter()
        .enumerate()
    {
        let wave = |axis: usize| f64::from(orders[axis]) / SIZE[axis];
        let expected = C / 2.0 * (0..3).map(|axis| wave(axis).powi(2)).sum::<f64>().sqrt();
        assert!(
            (frequencies[mode] - expected).abs() < 1e-3 * C,
            "mode {orders:?}: {} Hz, exact {expected} Hz",
            frequencies[mode]
        );
        let shape = field(&format!("acoustic.mode_shape.{}", mode + 1));
        let exact = mesh
            .topology
            .nodes
            .iter()
            .map(|node| {
                let at = node.coordinates_m.canonical_value();
                (0..3)
                    .map(|axis| (std::f64::consts::PI * wave(axis) * at[axis]).cos())
                    .product::<f64>()
            })
            .collect::<Vec<_>>();
        // A mode shape has a free factor: take the one that fits best, then compare every node.
        let scale = shape.iter().zip(&exact).map(|(p, e)| p * e).sum::<f64>()
            / exact.iter().map(|e| e * e).sum::<f64>();
        for (p, e) in shape.iter().zip(&exact) {
            assert!(
                (p / scale - e).abs() < 0.02,
                "mode {orders:?}: {} vs {e}",
                p / scale
            );
        }
    }
}

#[test]
fn other_cavity_mode_outputs_are_refused_with_what_the_analysis_gives() {
    let mut workload = modal_workload();
    let ObservationRequest::Field(mut spec) = mode_shapes() else {
        unreachable!()
    };
    spec.sampling = SamplingPolicy::ModeIndices(vec![2]);
    workload.model.sequence.steps[0].observations = vec![ObservationRequest::History(spec)];
    let message = workload.validate().unwrap_err().to_string();
    assert!(message.contains(CAVITY_MODE_OUTPUTS), "{message}");
}
