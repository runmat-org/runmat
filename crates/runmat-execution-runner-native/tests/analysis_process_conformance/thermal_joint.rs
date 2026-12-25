//! A path across a thermal joint, evaluated over time in separate worker processes and joined
//! from the parts that read each side.
use super::thermal_radiation::lifecycle;
use runmat_analysis_core::*;
use runmat_analysis_execution::ImportedObservationHistoryStorage;
use runmat_analysis_fea::{
    execution::ThermalWorkload, physics::thermal::qualification::TARGET, ComputeBackend,
    ThermalProcedureControl,
};
use runmat_meshing_core::{
    fixtures::{fixture_boundary_selection, fixture_region, layered_box_mesh},
    SolverMeshArtifact,
};
use runmat_types::physical::Quantity;

const SPLIT: f64 = 0.4;

pub(super) async fn run() {
    let mesh = layered_box_mesh(
        [2, 5, 2],
        [0.5, 1.0, 0.5],
        &[(SPLIT, "lower"), (2.0, "upper")],
    );
    let position = |y: f64| Position::new([0.2, y, 0.2]);
    // Above, on and below the joint, and in a cell away from it.
    let heights = [SPLIT + 0.03, SPLIT, SPLIT - 0.03, 0.9];
    let mut observations = vec![temperature(
        "path",
        ObservationTarget::Path {
            positions: heights.map(position).to_vec(),
        },
        SamplingPolicy::EveryAcceptedIncrement,
    )];
    for (index, y) in heights.into_iter().enumerate() {
        observations.push(temperature(
            &format!("point-{index}"),
            ObservationTarget::Point {
                position: position(y),
            },
            SamplingPolicy::EveryAcceptedIncrement,
        ));
    }
    let done = lifecycle::run_with_observations(workload(&mesh), &mesh, observations).await;
    let histories = &done.observations.histories;
    assert_eq!(histories.len(), 5);
    let values = histories
        .iter()
        .map(|history| {
            let is_path = history.publication.history.observation_id.0 == "path";
            for evidence in &history.publication.checkpoint.partition_evidence {
                assert_eq!(evidence.second_source_field.is_some(), is_path);
                // Second side, first side, second side again.
                assert_eq!(evidence.contributions.len(), if is_path { 3 } else { 1 });
            }
            let ImportedObservationHistoryStorage::Whole { history, .. } = &history.history.storage
            else {
                panic!("the outputs ask for whole artifacts")
            };
            history
                .samples()
                .iter()
                .map(|sample| sample.result.field.as_host_f64().unwrap().to_vec())
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    assert_eq!(values[0].len(), 3);
    for (sample, path) in values[0].iter().enumerate() {
        let alone = values[1..]
            .iter()
            .map(|point| point[sample][0])
            .collect::<Vec<_>>();
        assert_eq!(path, &alone, "sample {sample}");
    }
    // The heated body is well above the other one beside the joint.
    assert!(values[0][2][2] - values[0][2][0] > 1.0);
    eprintln!("native thermal joint path: every point as it reads alone, 3 samples PASS");
}

fn temperature(
    id: &str,
    target: ObservationTarget,
    sampling: SamplingPolicy,
) -> ObservationRequest {
    let ObservationRequest::History(mut spec) =
        super::thermal::authored_observations(PartialAccessPolicy::WholeArtifact).remove(0)
    else {
        unreachable!()
    };
    spec.observation_id = ObservationId(id.into());
    spec.target = target;
    spec.sampling = sampling;
    spec.recovery = RecoveryPolicy::ShapeFunctionInterpolation;
    spec.output_location = FieldLocation::Point;
    spec.reduction = None;
    ObservationRequest::History(spec)
}

fn boundary(mesh: &SolverMeshArtifact, name: &str) -> RegionTarget {
    let mut target = RegionTarget::boundary(fixture_boundary_selection(name));
    let entities = mesh
        .topology
        .boundary_faces
        .iter()
        .flat_map(|face| &face.provenance)
        .filter(|entity| target.matches_persistent_entity(entity))
        .cloned()
        .collect::<std::collections::BTreeSet<_>>();
    target
        .bind_resolved_entities(entities.into_iter().collect())
        .unwrap();
    target
}

/// Two blocks from 350 K, the lower one held at 400 K below, with 500 W/m^2/K between them.
fn workload(mesh: &SolverMeshArtifact) -> ThermalWorkload {
    let mut model = super::fixture_model(super::FixtureId::CantileverLinearStatic);
    model.structural = None;
    model.thermo_mechanical = None;
    model.constraints.clear();
    model.boundaries.clear();
    model.excitations.clear();
    model.excitation_cases.clear();
    model.signals.clear();
    model.initial_conditions.clear();
    let (material, assignment) = (
        model.materials[0].clone(),
        model.material_assignments[0].clone(),
    );
    let bodies = [("lower", 40.0), ("upper", 10.0)];
    model.materials = bodies
        .map(|(name, conductivity)| {
            let mut material = material.clone();
            material.material_id = name.into();
            material.name = name.into();
            material.mass_density_kg_per_m3 = Some(Quantity::new(1000.0));
            let thermal = material.thermal.as_mut().unwrap();
            thermal.conductivity_w_per_mk = Quantity::new(conductivity);
            thermal.specific_heat_j_per_kgk = Quantity::new(500.0);
            material
        })
        .to_vec();
    model.material_assignments = bodies
        .map(|(name, _)| {
            let mut assignment = assignment.clone();
            assignment.target = PropertyRegionTarget::solid(fixture_region(name));
            assignment.expected_material_id = name.into();
            assignment.assigned_material_id = name.into();
            assignment
        })
        .to_vec();
    model.thermal = Some(ThermalDomain {
        reference_temperature: Temperature::new(350.0),
    });
    model.constraints = vec![AnalysisConstraint::Thermal(ThermalConstraint {
        constraint_id: "hot".into(),
        kind: ThermalConstraintKind::Prescribed {
            target: boundary(mesh, "lower_y_min"),
            value: PrescribedValue::Constant(Temperature::new(400.0)),
        },
    })];
    let joint = boundary(mesh, "interface_lower_upper");
    let mut secondary = joint.clone();
    // The two faces of the pair are one shared face in the mesh, under two region names.
    secondary.region_id.push_str("_other_side");
    model.interfaces = vec![AnalysisInterface {
        interface_id: "joint".into(),
        primary: joint,
        secondary,
        kind: AnalysisInterfaceKind::ConjugateHeatTransfer(ConjugateHeatTransferInterfaceModel {
            transfer: ThermalInterfaceTransfer::Conductance(HeatTransferCoefficient::new(500.0)),
        }),
    }];
    let mut step = ProcedureStep::thermal_transient("heat");
    step.independent_domain = IndependentDomain::TimeSeconds {
        origin: 0.0,
        start: 0.0,
        end: 200.0,
        interval_count: 2,
    };
    step.accuracy.resources.maximum_samples = 3;
    model.sequence = AnalysisSequence::from_steps("joint", vec![step]);
    ThermalWorkload {
        model,
        initial_fields: Vec::new(),
        step_id: ProcedureStepId("heat".into()),
        backend: ComputeBackend::Cpu,
        procedure: ThermalProcedureControl::BackwardEuler { snapshot_count: 3 },
        residual_target: TARGET,
    }
}
