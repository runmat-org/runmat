//! Study outputs at the end time of a transient: the values the last recovered state holds.
use super::*;
use runmat_analysis_core::*;

fn final_output(
    id: &str,
    quantity: ObservationQuantity,
    location: FieldLocation,
    maximum: Option<ObservationComponent>,
) -> ObservationRequest {
    let ObservationRequest::History(mut spec) =
        history_observation(id, quantity, SamplingPolicy::Final, location)
    else {
        unreachable!()
    };
    spec.cost = ObservationCostPolicy::Automatic;
    let Some(component) = maximum else {
        return ObservationRequest::Field(spec);
    };
    spec.component = component;
    spec.reduction = Some(ReductionPolicy {
        spatial: SpatialReduction::Maximum,
        series: SeriesReduction::None,
        extrema_ties: ExtremaTiePolicy::FirstCanonical,
    });
    ObservationRequest::Reduction(spec)
}

fn largest_magnitude(field: &AnalysisField) -> f64 {
    field
        .as_host_f64()
        .unwrap()
        .chunks_exact(3)
        .map(|vector| vector.iter().map(|value| value * value).sum::<f64>().sqrt())
        .fold(0.0, f64::max)
}

#[test]
fn final_fields_and_reductions_of_a_transient_read_its_last_state() {
    let mut model = fixture_model(FixtureId::StructuralTransientTet4Reference);
    let magnitude = || Some(ObservationComponent::Magnitude);
    let mut history = history_observation(
        "displacement_history",
        ObservationQuantity::Displacement,
        SamplingPolicy::EveryAcceptedIncrement,
        FieldLocation::Node,
    );
    if let ObservationRequest::History(spec) = &mut history {
        spec.cost = ObservationCostPolicy::Automatic;
    }
    model.sequence.steps[0].observations = vec![
        final_output(
            "displacement",
            ObservationQuantity::Displacement,
            FieldLocation::Node,
            None,
        ),
        final_output(
            "peak_displacement",
            ObservationQuantity::Displacement,
            FieldLocation::Node,
            magnitude(),
        ),
        final_output(
            "peak_velocity",
            ObservationQuantity::Velocity,
            FieldLocation::Node,
            magnitude(),
        ),
        final_output(
            "peak_acceleration",
            ObservationQuantity::Acceleration,
            FieldLocation::Node,
            magnitude(),
        ),
        final_output(
            "peak_stress",
            ObservationQuantity::VonMisesStress,
            FieldLocation::Element,
            Some(ObservationComponent::All),
        ),
        history,
    ];
    let options = |mesh| TransientSolveOptions {
        time_step_policy: StructuralTimeStepPolicy::Fixed { interval_count: 40 },
        residual_target: 1.0e-10,
        solver_mesh: Some(mesh),
        ..baseline_transient_options()
    };
    let mesh = single_tetrahedron_solver_mesh_for_model(&model);
    let result =
        crate::run_transient_with_options(&model, ComputeBackend::Cpu, options(mesh.clone()))
            .expect("the transient should solve and evaluate its outputs");

    let value = |id: &str| {
        let observation = result
            .run
            .observations
            .iter()
            .find(|observation| observation.observation_id.0 == id)
            .unwrap_or_else(|| panic!("output `{id}` was not published"));
        observation.field.as_host_f64().unwrap().to_vec()
    };
    let last = |snapshots: &[AnalysisField]| snapshots.last().unwrap().clone();
    let displacement = last(&result.displacement_snapshots);
    assert_eq!(result.run.observations.len(), 5);
    assert_eq!(value("displacement"), displacement.as_host_f64().unwrap());
    for (id, field) in [
        ("peak_displacement", &displacement),
        ("peak_velocity", &last(&result.velocity_snapshots)),
        ("peak_acceleration", &last(&result.acceleration_snapshots)),
    ] {
        let expected = largest_magnitude(field);
        assert!(expected > 0.0);
        let actual = value(id);
        assert_eq!(actual.len(), 1);
        assert!(
            (actual[0] - expected).abs() <= 1.0e-14 * expected,
            "{id}: {actual:?} against {expected}"
        );
    }
    let stress = last(&result.von_mises_snapshots);
    assert_eq!(value("peak_stress"), stress.as_host_f64().unwrap());
    assert_eq!(result.run.observation_histories.len(), 1);

    // Reading the outputs leaves the run's own fields as they were.
    model.sequence.steps[0].observations.clear();
    let plain = crate::run_transient_with_options(&model, ComputeBackend::Cpu, options(mesh))
        .expect("the same transient without outputs should solve");
    let sorted = |run: &FeaRunResult| {
        let mut fields = run.fields.clone();
        fields.sort_by(|left, right| left.field_id.cmp(&right.field_id));
        fields
    };
    assert_eq!(sorted(&result.run), sorted(&plain.run));
}
