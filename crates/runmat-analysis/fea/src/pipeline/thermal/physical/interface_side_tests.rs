//! Outputs beside a finite-conductance joint read the side of the body they name, and outputs at
//! points read the temperature, gradient and heat flux there.
use runmat_analysis_core::*;
use runmat_meshing_core::{
    fixtures::{elevate_planar_tet4_fixture, fixture_region, layered_box_mesh},
    SolverMeshArtifact,
};

use super::interface_tests::{boundary, workload, COLD, HOT};
use crate::{
    execution::ThermalWorkload,
    physics::thermal::history_fields,
    planning::resource::ThermalObservationResourceFacts,
    results::{
        field::{
            canonical_field_partition_descriptors, canonical_field_partitions,
            select_canonical_field_partitions, RecoveredField, RecoveredFieldArtifactEntry,
            RecoveredFieldCatalog, RecoveredFieldPartitionSet, RecoveredFieldSample,
        },
        observation::{
            evaluate_observations, evaluate_solid_observation_partition,
            reduce_observation_partitions, resolve_observation_plan, ObservationExecutionPolicy,
            ObservationLimits, ObservationPartitionPlan, ObservationResult,
            ResolvedObservationPlan, SolidObservationSourceSelection,
        },
    },
    topology::AnalysisProjection,
    ThermalProcedureControl,
};

const SPLIT: f64 = 0.4;
const H: f64 = 500.0;
/// Conductivity of the body named `lower` and of the body named `upper`, wherever they lie.
const K: [(&str, f64); 2] = [("lower", 40.0), ("upper", 10.0)];

fn conductivity(body: &str) -> f64 {
    K.iter().find(|(name, _)| *name == body).unwrap().1
}

/// Two boxes stacked in y, `bottom` below the joint and `top` above it. Region ids sort by name,
/// so `["upper", "lower"]` puts the joint's second side at the bottom.
fn stack(
    [bottom, top]: [&str; 2],
    transfer: ThermalInterfaceTransfer,
) -> (SolverMeshArtifact, ThermalWorkload) {
    let mesh = layered_box_mesh([2, 5, 2], [0.5, 1.0, 0.5], &[(SPLIT, bottom), (2.0, top)]);
    let named = super::interface_tests::mesh_with([2, 5, 2]);
    let mut input = workload(&named, transfer);
    let joint = boundary(&mesh, "interface_lower_upper");
    // The two faces of the pair are one shared face in the mesh, under two region names.
    let mut secondary = joint.clone();
    secondary.region_id.push_str("_other_side");
    input.model.interfaces[0].primary = joint;
    input.model.interfaces[0].secondary = secondary;
    input.model.constraints = [
        (format!("{bottom}_y_min"), HOT),
        (format!("{top}_y_max"), COLD),
    ]
    .into_iter()
    .map(|(name, value)| {
        AnalysisConstraint::Thermal(ThermalConstraint {
            kind: ThermalConstraintKind::Prescribed {
                target: boundary(&mesh, &name),
                value: PrescribedValue::Constant(Temperature::new(value)),
            },
            constraint_id: name,
        })
    })
    .collect();
    (mesh, input)
}

fn body(name: &str) -> ObservationTarget {
    ObservationTarget::Spatial(ExcitationTarget::Region(RegionTarget::volume(
        fixture_region(name),
    )))
}

fn face(mesh: &SolverMeshArtifact, name: &str) -> ObservationTarget {
    ObservationTarget::Spatial(ExcitationTarget::Region(boundary(mesh, name)))
}

pub(crate) fn temperature(
    id: &str,
    target: ObservationTarget,
    spatial: Option<SpatialReduction>,
) -> ObservationRequest {
    let ObservationRequest::History(mut spec) = crate::tests::nodal_history_observation(
        id,
        ObservationQuantity::Temperature,
        SamplingPolicy::Final,
    ) else {
        unreachable!()
    };
    if matches!(
        target,
        ObservationTarget::Point { .. } | ObservationTarget::Path { .. }
    ) {
        spec.recovery = RecoveryPolicy::ShapeFunctionInterpolation;
        spec.output_location = FieldLocation::Point;
        spec.target = target;
        return ObservationRequest::Probe(spec);
    }
    spec.target = target;
    let Some(spatial) = spatial else {
        return ObservationRequest::Field(spec);
    };
    // An extremum keeps the node it was found at.
    if !matches!(
        spatial,
        SpatialReduction::Minimum | SpatialReduction::Maximum
    ) {
        spec.output_location = FieldLocation::Global;
    }
    spec.reduction = Some(ReductionPolicy {
        spatial,
        series: SeriesReduction::None,
        extrema_ties: ExtremaTiePolicy::FirstCanonical,
    });
    ObservationRequest::Reduction(spec)
}

/// Solves, publishes the last sample's fields and evaluates `requests` on them.
fn observe(
    mesh: &SolverMeshArtifact,
    input: &ThermalWorkload,
    requests: Vec<ObservationRequest>,
) -> Vec<ObservationResult> {
    let mut step = input.model.sequence.steps[0].clone();
    step.observations = requests;
    ThermalObservationResourceFacts::derive(mesh, &step, &input.model).unwrap();
    let result = input.execute(mesh).unwrap();
    result.validate_complete().unwrap();
    crate::execution::ThermalSolverResultManifest::from_result(&result).unwrap();
    let last = result.temperature_snapshots.len() - 1;
    let fields = [
        (0, &result.temperature_snapshots),
        (
            history_fields::INTERFACE,
            &result.interface_temperature_snapshots,
        ),
        (1, &result.temperature_gradient_snapshots),
        (2, &result.heat_flux_snapshots),
    ]
    .into_iter()
    .filter(|(index, _)| *index != history_fields::INTERFACE || result.interface_side.is_some())
    .map(|(index, snapshots)| {
        RecoveredField::new(
            history_fields::snapshot_definition(index, last, result.interface_side.as_ref())
                .unwrap(),
            RecoveredFieldSample::Final,
            snapshots[last].clone(),
        )
        .unwrap()
    })
    .collect::<Vec<_>>();
    let definitions = fields
        .iter()
        .map(|field| field.definition().clone())
        .collect::<Vec<_>>();
    let projection = AnalysisProjection::derive(mesh).unwrap();
    step.procedure = AnalysisProcedure::Static;
    step.independent_domain = IndependentDomain::Static;
    let plan = resolve_observation_plan(
        &step,
        &projection,
        &definitions,
        ObservationLimits::default(),
    )
    .unwrap();
    assert_stored_blocks_cover(&plan, &projection, &fields);
    let catalog = RecoveredFieldCatalog::new(&projection, fields).unwrap();
    evaluate_observations(&plan, &projection, &catalog).unwrap()
}

/// A study evaluates outputs on stored blocks of the field, chosen by mesh node before any value
/// is read.
fn assert_stored_blocks_cover(
    plan: &ResolvedObservationPlan,
    projection: &AnalysisProjection,
    fields: &[RecoveredField],
) {
    let selection = SolidObservationSourceSelection::new(plan, projection).unwrap();
    for observation in &plan.observations {
        let partitions = ObservationPartitionPlan::derive(
            plan,
            &observation.spec.observation_id,
            ObservationExecutionPolicy::serial(),
        )
        .unwrap();
        for partition in &partitions.partitions {
            let definition = observation.partition_source_definition(&partition.target);
            let field = fields
                .iter()
                .find(|field| field.definition().identity() == definition)
                .unwrap();
            let entry = RecoveredFieldArtifactEntry {
                field: field.identity(),
                definition: field.definition().clone(),
                sample: field.sample(),
                partitions: canonical_field_partition_descriptors(field).unwrap(),
            };
            let nodes = selection
                .partition_source_indices(&partitions, partition, field.definition())
                .unwrap();
            select_canonical_field_partitions(&entry, &nodes).unwrap();
        }
    }
}

/// Evaluates an output as the workers of a study do, from the stored blocks of its fields. The
/// history names these blocks as its evidence.
fn read_stored_blocks(
    plan: &ResolvedObservationPlan,
    id: &ObservationId,
    projection: &AnalysisProjection,
    fields: &[RecoveredField],
) -> ObservationResult {
    let observation = plan
        .observations
        .iter()
        .find(|observation| &observation.spec.observation_id == id)
        .unwrap();
    let partitions =
        ObservationPartitionPlan::derive(plan, id, ObservationExecutionPolicy::serial()).unwrap();
    let contributions = partitions
        .partitions
        .iter()
        .map(|partition| {
            let definition = observation.partition_source_definition(&partition.target);
            let field = fields
                .iter()
                .find(|field| field.definition().identity() == definition)
                .unwrap();
            let blocks =
                RecoveredFieldPartitionSet::new(canonical_field_partitions(field).unwrap())
                    .unwrap();
            evaluate_solid_observation_partition(
                plan,
                &partitions,
                partition,
                projection,
                &blocks,
                None,
            )
            .unwrap()
        })
        .collect();
    reduce_observation_partitions(plan, &partitions, contributions).unwrap()
}

pub(crate) fn close(result: &ObservationResult, expected: f64, tolerance: f64) {
    let values = result.field.as_host_f64().unwrap();
    assert_eq!(values.len(), 1);
    assert!(
        (values[0] - expected).abs() < tolerance,
        "{}: {} vs {expected}",
        result.observation_id.0,
        values[0]
    );
}

fn point(position: [f64; 3]) -> ObservationTarget {
    ObservationTarget::Point {
        position: Position::new(position),
    }
}

fn outputs([bottom, top]: [&str; 2]) -> Vec<ObservationRequest> {
    let point = |y| point([0.2, y, 0.2]);
    vec![
        temperature("bottom_min", body(bottom), Some(SpatialReduction::Minimum)),
        temperature("bottom_mean", body(bottom), Some(SpatialReduction::Average)),
        temperature("top_max", body(top), Some(SpatialReduction::Maximum)),
        temperature("top_mean", body(top), Some(SpatialReduction::Average)),
        temperature("below", point(SPLIT - 0.03), None),
        temperature("above", point(SPLIT + 0.03), None),
        temperature("on_joint", point(SPLIT), None),
    ]
}

#[test]
fn steady_outputs_read_each_body_on_its_own_side_in_either_order() {
    for transfer in [
        ThermalInterfaceTransfer::Conductance(HeatTransferCoefficient::new(H)),
        ThermalInterfaceTransfer::Resistance(ThermalContactResistance::new(1.0 / H)),
    ] {
        for order in [["lower", "upper"], ["upper", "lower"]] {
            let (mesh, input) = stack(order, transfer);
            let [k_bottom, k_top] = order.map(conductivity);
            let q = (HOT - COLD) / (SPLIT / k_bottom + 1.0 / H + (1.0 - SPLIT) / k_top);
            let bottom = |y: f64| HOT - q * y / k_bottom;
            let top = |y: f64| COLD + q * (1.0 - y) / k_top;
            // The jump is much larger than the tolerance, so a wrong side cannot pass.
            assert!(bottom(SPLIT) - top(SPLIT) > 2.5);
            let results = observe(&mesh, &input, outputs(order));
            for (result, expected) in results.iter().zip([
                bottom(SPLIT),
                bottom(SPLIT / 2.0),
                top(SPLIT),
                top((1.0 + SPLIT) / 2.0),
                bottom(SPLIT - 0.03),
                top(SPLIT + 0.03),
                // The first side: the body whose region sorts first, `lower`.
                if order[0] == "lower" {
                    bottom(SPLIT)
                } else {
                    top(SPLIT)
                },
            ]) {
                close(result, expected, 1e-7 * HOT);
            }
        }
    }
}

#[test]
fn a_mesh_node_on_the_joint_reads_the_first_side() {
    let transfer = ThermalInterfaceTransfer::Conductance(HeatTransferCoefficient::new(H));
    for order in [["lower", "upper"], ["upper", "lower"]] {
        let (mesh, input) = stack(order, transfer);
        let nodes = AnalysisProjection::derive(&mesh).unwrap().nodes;
        let position = nodes
            .iter()
            .map(|node| node.coordinates_m)
            .find(|position| (position.canonical_value()[1] - SPLIT).abs() < 1e-12)
            .unwrap();
        // Nodal output at the point, not an interpolation in the element that holds it.
        let ObservationRequest::Field(mut spec) = temperature("node", body(order[0]), None) else {
            unreachable!()
        };
        spec.target = ObservationTarget::Point { position };
        let results = observe(&mesh, &input, vec![ObservationRequest::Probe(spec)]);
        let [k_bottom, k_top] = order.map(conductivity);
        let q = (HOT - COLD) / (SPLIT / k_bottom + 1.0 / H + (1.0 - SPLIT) / k_top);
        let expected = if order[0] == "lower" {
            HOT - q * SPLIT / k_bottom
        } else {
            COLD + q * (1.0 - SPLIT) / k_top
        };
        close(&results[0], expected, 1e-7 * HOT);
    }
}

#[test]
fn a_path_through_the_joint_reads_each_body_on_its_own_side() {
    let transfer = ThermalInterfaceTransfer::Conductance(HeatTransferCoefficient::new(H));
    for order in [["lower", "upper"], ["upper", "lower"]] {
        let (mesh, input) = stack(order, transfer);
        let position = |y: f64| Position::new([0.2, y, 0.2]);
        let alone = [SPLIT + 0.03, SPLIT - 0.03, SPLIT, 0.9];
        let mut requests = alone
            .map(|y| {
                let position = position(y);
                temperature(&format!("{y}"), ObservationTarget::Point { position }, None)
            })
            .to_vec();
        let ObservationRequest::Field(mut spec) = requests[0].clone() else {
            unreachable!()
        };
        spec.observation_id.0 = "path".into();
        spec.target = ObservationTarget::Path {
            positions: [0, 1, 2, 0, 3, 1].map(|at| position(alone[at])).to_vec(),
        };
        requests.push(ObservationRequest::Field(spec));
        let results = observe(&mesh, &input, requests);
        let value = |index: usize| results[index].field.as_host_f64().unwrap();
        let [above, below, on, far] = [0, 1, 2, 3].map(|index| value(index)[0]);
        assert!(below - above > 2.5);
        assert_eq!(value(4), [above, below, on, above, far, below]);
    }
}

#[test]
fn a_mean_over_both_bodies_reads_each_element_in_its_own_body() {
    let transfer = ThermalInterfaceTransfer::Conductance(HeatTransferCoefficient::new(H));
    for order in [["lower", "upper"], ["upper", "lower"]] {
        let (mesh, input) = stack(order, transfer);
        let whole = ObservationTarget::Spatial(ExcitationTarget::WholeModel);
        let average = Some(SpatialReduction::Average);
        let results = observe(&mesh, &input, vec![temperature("overall", whole, average)]);
        let [k_bottom, k_top] = order.map(conductivity);
        let q = (HOT - COLD) / (SPLIT / k_bottom + 1.0 / H + (1.0 - SPLIT) / k_top);
        let bottom = HOT - q * SPLIT / 2.0 / k_bottom;
        let top = COLD + q * (1.0 - SPLIT) / 2.0 / k_top;
        close(
            &results[0],
            bottom * SPLIT + top * (1.0 - SPLIT),
            1e-7 * HOT,
        );
    }
}

#[test]
fn transient_outputs_follow_a_block_charging_through_the_joint() {
    // The bottom block is held at HOT and the top one is insulated, both nearly isothermal, so
    // the top block follows rho c L dT/dt = h (HOT - T). Backward Euler multiplies the remaining
    // difference by 1 / (1 + dt / tau) every step.
    const INITIAL: f64 = 350.0;
    const STEPS: i32 = 5;
    let (dt, tau) = (100.0, 1000.0 * 500.0 * (1.0 - SPLIT) / H);
    for transfer in [
        ThermalInterfaceTransfer::Conductance(HeatTransferCoefficient::new(H)),
        ThermalInterfaceTransfer::Resistance(ThermalContactResistance::new(1.0 / H)),
    ] {
        for order in [["lower", "upper"], ["upper", "lower"]] {
            let (mesh, mut input) = stack(order, transfer);
            input.model.constraints.truncate(1);
            for material in &mut input.model.materials {
                material.thermal.as_mut().unwrap().conductivity_w_per_mk =
                    runmat_types::physical::Quantity::new(1.0e7);
            }
            let mut step = ProcedureStep::thermal_transient("heat");
            step.independent_domain = IndependentDomain::TimeSeconds {
                origin: 0.0,
                start: 0.0,
                end: dt * f64::from(STEPS),
                interval_count: STEPS as usize,
            };
            input.model.sequence = AnalysisSequence::from_steps("contact", vec![step]);
            input.procedure = ThermalProcedureControl::BackwardEuler {
                snapshot_count: STEPS as usize + 1,
            };
            let results = observe(&mesh, &input, outputs(order));
            let top = HOT - (HOT - INITIAL) * (1.0 + dt / tau).powi(-STEPS);
            assert!(HOT - top > 10.0);
            let on_joint = if order[0] == "lower" { HOT } else { top };
            for (result, expected) in results.iter().zip([HOT, HOT, top, top, HOT, top, on_joint]) {
                close(result, expected, 0.05);
            }
        }
    }
}

#[test]
fn a_path_history_through_the_joint_is_published_from_both_fields() {
    use crate::{
        execution::{
            ObservationHistoryFinalizationRequest, ObservationHistorySourceContext,
            ThermalSolverResultManifest,
        },
        results::observation::{
            evaluate_observation_sample, BoundedObservationHistory, ObservationFieldCatalog,
            ObservationHistoryPublication, ObservationPublicationCatalog,
            ObservationPublicationEntry,
        },
    };
    let transfer = ThermalInterfaceTransfer::Conductance(HeatTransferCoefficient::new(H));
    for order in [["lower", "upper"], ["upper", "lower"]] {
        let (mesh, mut input) = stack(order, transfer);
        let mut step = ProcedureStep::thermal_transient("heat");
        step.independent_domain = IndependentDomain::TimeSeconds {
            origin: 0.0,
            start: 0.0,
            // Long enough for the heat to reach the joint 0.4 m away in both materials.
            end: 2000.0,
            interval_count: 2,
        };
        step.accuracy.resources.maximum_samples = 3;
        let position = |y: f64| Position::new([0.2, y, 0.2]);
        let heights = [SPLIT + 0.03, SPLIT, SPLIT - 0.03, 0.9];
        let history = |id: &str, target: ObservationTarget| {
            let ObservationRequest::Field(mut spec) = temperature(
                id,
                ObservationTarget::Point {
                    position: position(heights[0]),
                },
                None,
            ) else {
                unreachable!()
            };
            spec.target = target;
            spec.sampling = SamplingPolicy::EveryAcceptedIncrement;
            ObservationRequest::History(spec)
        };
        step.observations = vec![history(
            "path",
            ObservationTarget::Path {
                positions: heights.map(position).to_vec(),
            },
        )];
        step.observations
            .extend(heights.iter().enumerate().map(|(index, &y)| {
                history(
                    &format!("point_{index}"),
                    ObservationTarget::Point {
                        position: position(y),
                    },
                )
            }));
        input.model.sequence = AnalysisSequence::from_steps("contact", vec![step]);
        input.procedure = ThermalProcedureControl::BackwardEuler { snapshot_count: 3 };
        let step = &input.model.sequence.steps[0];
        // Workers solve the fields; the outputs are read from what they publish.
        let result = input
            .prepare_primary_fields(&mesh)
            .unwrap()
            .execute_primary_fields()
            .unwrap();
        let manifest = ThermalSolverResultManifest::from_result(&result).unwrap();
        let producer = manifest.producer;
        let projection = AnalysisProjection::derive(&mesh).unwrap();
        let definitions = manifest.fields[0]
            .iter()
            .map(|entry| entry.definition.clone())
            .collect::<Vec<_>>();
        let plan =
            resolve_observation_plan(step, &projection, &definitions, Default::default()).unwrap();
        let samples = manifest
            .fields
            .iter()
            .enumerate()
            .map(|(ordinal, entries)| {
                let fields = entries
                    .iter()
                    .filter(|entry| entry.definition.quantity() == ObservationQuantity::Temperature)
                    .map(|entry| {
                        let snapshots = if entry.definition.support().is_interface_side() {
                            &result.interface_temperature_snapshots
                        } else {
                            &result.temperature_snapshots
                        };
                        RecoveredField::new(
                            entry.definition.clone(),
                            entry.sample,
                            snapshots[ordinal].clone(),
                        )
                        .unwrap()
                    })
                    .collect::<Vec<_>>();
                assert_eq!(fields.len(), 2);
                (
                    entries[0].sample,
                    RecoveredFieldCatalog::new(&projection, fields).unwrap(),
                )
            })
            .collect::<Vec<_>>();
        assert_eq!(samples.len(), 3);
        let source = ObservationFieldCatalog::thermal(manifest).unwrap();
        let context = ObservationHistorySourceContext::Thermal {
            workload: &input,
            mesh: &mesh,
        };
        let mut values = Vec::new();
        let mut entries = Vec::new();
        for observation in &plan.observations {
            let id = &observation.spec.observation_id;
            let mut history = BoundedObservationHistory::new(&plan, id).unwrap();
            for (sample, fields) in &samples {
                let result =
                    evaluate_observation_sample(&plan, id, &projection, fields, *sample).unwrap();
                let stored = read_stored_blocks(&plan, id, &projection, fields.fields());
                assert_eq!(stored.field, result.field);
                let result = stored;
                assert_eq!(
                    result.partition_evidence.second_source_field.is_some(),
                    id.0 == "path"
                );
                history.push(*sample, result).unwrap();
            }
            let checkpoint = history.checkpoint(None).unwrap();
            values.push(
                checkpoint
                    .samples()
                    .iter()
                    .map(|sample| sample.result.field.as_host_f64().unwrap().to_vec())
                    .collect::<Vec<_>>(),
            );
            let request = ObservationHistoryFinalizationRequest::new(
                plan.clone(),
                producer,
                id.clone(),
                &checkpoint,
                &source,
                context,
            )
            .unwrap();
            let finalized = request
                .finalize(checkpoint.clone(), &source, context)
                .unwrap();
            entries.push(ObservationPublicationEntry::History(Box::new(
                ObservationHistoryPublication::new(
                    request,
                    &checkpoint,
                    &source,
                    context,
                    &finalized.history,
                    finalized.series_reduction.as_ref(),
                )
                .unwrap(),
            )));
        }
        let [path, points @ ..] = &values[..] else {
            unreachable!()
        };
        for (sample, path) in path.iter().enumerate() {
            let alone = points
                .iter()
                .map(|point| point[sample][0])
                .collect::<Vec<_>>();
            assert_eq!(path, &alone);
        }
        // Heated from below: the body beside the joint's hot side leads the other one. A slab
        // calculated by hand gives 8.0 K and, with the materials exchanged, 7.6 K.
        assert!(path[2][2] - path[2][0] > 5.0);
        // What was read for each point is checked again from the mesh when the study is opened.
        let catalog =
            ObservationPublicationCatalog::new(producer, plan, source, step, entries, context)
                .unwrap();
        let opened = ObservationPublicationCatalog::from_canonical_bytes(
            &catalog.canonical_bytes().unwrap(),
        )
        .unwrap();
        assert_eq!(opened, catalog);
        opened.validate_for(step, context).unwrap();
        assert!(opened.execution_workspace_bytes_estimate().unwrap() > 0);
    }
}

#[test]
fn outputs_without_one_side_are_refused_before_the_solve_and_name_both_bodies() {
    let transfer = ThermalInterfaceTransfer::Conductance(HeatTransferCoefficient::new(H));
    let (mesh, input) = stack(["lower", "upper"], transfer);
    let refusal = |request: ObservationRequest| {
        let mut step = input.model.sequence.steps[0].clone();
        step.observations = vec![request];
        ThermalObservationResourceFacts::derive(&mesh, &step, &input.model)
            .unwrap_err()
            .to_string()
    };
    let average = Some(SpatialReduction::Average);
    let joint = || face(&mesh, "interface_lower_upper");
    let mut flux = temperature("joint_flux", joint(), Some(SpatialReduction::NormalFlux));
    let ObservationRequest::Reduction(spec) = &mut flux else {
        unreachable!()
    };
    spec.quantity = ObservationQuantity::HeatFlux;
    spec.value_shape = spec.quantity.canonical_value_shape();
    spec.source_location = FieldLocation::Element;
    for (request, says) in [
        (
            temperature("joint_mean", joint(), average),
            "the joint itself",
        ),
        (flux, "the joint itself"),
    ] {
        let id = request.observation_id().0.clone();
        let message = refusal(request);
        for part in [id.as_str(), says, "lower", "upper"] {
            assert!(message.contains(part), "{part:?} missing from {message}");
        }
    }
    // The side walls of one body touch the joint along an edge and still read that body.
    let mut step = input.model.sequence.steps[0].clone();
    step.observations = vec![temperature("wall", face(&mesh, "upper_x_min"), average)];
    ThermalObservationResourceFacts::derive(&mesh, &step, &input.model).unwrap();
    // Perfect contact has one temperature at the joint.
    let mut perfect = input.model.clone();
    perfect.interfaces[0].kind =
        AnalysisInterfaceKind::ConjugateHeatTransfer(ConjugateHeatTransferInterfaceModel {
            transfer: ThermalInterfaceTransfer::Perfect,
        });
    step.observations = vec![temperature("joint_mean", joint(), average)];
    ThermalObservationResourceFacts::derive(&mesh, &step, &perfect).unwrap();
}

/// A probe of the element field `quantity` at `position`, as `interpolate` writes it.
fn element_probe(
    id: &str,
    quantity: ObservationQuantity,
    position: [f64; 3],
) -> ObservationRequest {
    let ObservationRequest::Probe(mut spec) = temperature(id, point(position), None) else {
        unreachable!()
    };
    spec.quantity = quantity;
    spec.value_shape = quantity.canonical_value_shape();
    spec.source_location = FieldLocation::Element;
    spec.output_location = FieldLocation::Element;
    spec.recovery = RecoveryPolicy::Native;
    ObservationRequest::Probe(spec)
}

/// Two layers in perfect contact: the temperature is linear in each and has a kink between them,
/// so linear and quadratic elements hold it exactly at every point.
#[test]
fn points_read_the_exact_steady_temperature_in_linear_and_quadratic_elements() {
    let (linear, input) = stack(["lower", "upper"], ThermalInterfaceTransfer::Perfect);
    let q = (HOT - COLD) / (SPLIT / conductivity("lower") + (1.0 - SPLIT) / conductivity("upper"));
    let exact = |[_, y, _]: [f64; 3]| {
        if y < SPLIT {
            HOT - q * y / conductivity("lower")
        } else {
            COLD + q * (1.0 - y) / conductivity("upper")
        }
    };
    let positions = [
        // Inside an element, on a mesh node, between two nodes, on the face between two layers of
        // elements, on the border of the bodies, on the surface and at a corner.
        [0.11, 0.23, 0.07],
        [0.25, 0.6, 0.25],
        [0.25, 0.7, 0.25],
        [0.13, 0.8, 0.31],
        [0.2, SPLIT, 0.2],
        [0.0, 0.33, 0.1],
        [0.5, 1.0, 0.5],
    ];
    for mesh in [linear.clone(), elevate_planar_tet4_fixture(linear)] {
        let mut requests = positions
            .iter()
            .enumerate()
            .map(|(index, &position)| temperature(&format!("p{index}"), point(position), None))
            .collect::<Vec<_>>();
        let path = ObservationTarget::Path {
            positions: positions.map(Position::new).to_vec(),
        };
        requests.push(temperature("path", path, None));
        let inside = [0.2, 0.15, 0.2];
        for (id, quantity) in [
            ("gradient", ObservationQuantity::TemperatureGradient),
            ("flux", ObservationQuantity::HeatFlux),
        ] {
            requests.push(element_probe(id, quantity, inside));
        }
        let results = observe(&mesh, &input, requests);
        let (points, rest) = results.split_at(positions.len());
        for (result, position) in points.iter().zip(positions) {
            close(result, exact(position), 1e-7 * HOT);
        }
        let values = rest[0].field.as_host_f64().unwrap();
        assert_eq!(values.len(), positions.len());
        for (value, position) in values.iter().zip(positions) {
            assert!((value - exact(position)).abs() < 1e-7 * HOT, "{position:?}");
        }
        for (result, along) in rest[1..].iter().zip([-q / conductivity("lower"), q]) {
            let values = result.field.as_host_f64().unwrap();
            assert_eq!(values.len(), 3);
            for (value, expected) in values.iter().zip([0.0, along, 0.0]) {
                assert!((value - expected).abs() < 1e-5 * q, "{value} {expected}");
            }
        }
    }
}

#[test]
fn a_point_outside_the_bodies_is_refused_before_the_solve() {
    let (mesh, input) = stack(["lower", "upper"], ThermalInterfaceTransfer::Perfect);
    let mut step = input.model.sequence.steps[0].clone();
    step.observations = vec![temperature("beside", point([0.2, 1.1, 0.2]), None)];
    let message = ThermalObservationResourceFacts::derive(&mesh, &step, &input.model)
        .unwrap_err()
        .to_string();
    for part in ["beside", "point lies outside the admitted solid topology"] {
        assert!(message.contains(part), "{part:?} missing from {message}");
    }
}

/// The one notice about the joint of a run with these outputs.
fn joint_notice(observations: Vec<ObservationRequest>) -> crate::diagnostics::FeaDiagnostic {
    let transfer = ThermalInterfaceTransfer::Conductance(HeatTransferCoefficient::new(H));
    let (mesh, mut input) = stack(["upper", "lower"], transfer);
    input.model.sequence.steps[0].observations = observations;
    let mut notices = input.execute(&mesh).unwrap().run.diagnostics;
    notices.retain(|diagnostic| diagnostic.code == crate::diagnostics::THERMAL_JOINT_SIDE_CODE);
    assert_eq!(notices.len(), 1);
    notices.remove(0)
}

#[test]
fn a_run_warns_which_body_an_output_at_a_point_on_a_joint_reads() {
    use crate::diagnostics::FeaDiagnosticSeverity::{Info, Warning};
    let on = [0.2, SPLIT, 0.3];
    let beside = |distance: f64| [0.2, SPLIT + distance, 0.3];
    let position = |at: [f64; 3]| {
        let ObservationTarget::Point { position } = point(at) else {
            unreachable!()
        };
        position
    };
    for (observations, severity, outputs) in [
        (vec![], Info, ""),
        (
            vec![
                temperature("whole", ObservationTarget::WholeModel, None),
                temperature("above", point(beside(1.0e-4)), None),
                temperature("below", point(beside(-1.0e-4)), None),
                element_probe("flux", ObservationQuantity::HeatFlux, on),
            ],
            Info,
            "",
        ),
        (
            vec![
                temperature("above", point(beside(1.0e-4)), None),
                temperature("contact", point(on), None),
                temperature(
                    "line",
                    ObservationTarget::Path {
                        positions: [beside(0.1), on].map(position).to_vec(),
                    },
                    None,
                ),
            ],
            Warning,
            " (`contact`, `line`)",
        ),
    ] {
        let notice = joint_notice(observations);
        assert_eq!(notice.severity, severity, "{}", notice.message);
        let end = format!("An output at a point exactly on the joint{outputs} gives the temperature of `lower`; for `upper`, use `interpolate` with a point just inside that body.");
        assert!(notice.message.ends_with(&end), "{}", notice.message);
    }
}

/// The limit of "on the joint" is a billionth of the element's height; the value and the warning
/// change there together.
#[test]
fn a_point_is_on_a_joint_within_a_billionth_of_the_element_height() {
    use crate::diagnostics::FeaDiagnosticSeverity::{Info, Warning};
    const ELEMENT_HEIGHT: f64 = 0.2;
    let transfer = ThermalInterfaceTransfer::Conductance(HeatTransferCoefficient::new(H));
    // `upper`, below the joint, is the second side: a point on the joint reads `lower`.
    let (mesh, input) = stack(["upper", "lower"], transfer);
    let at = |id: &str, heights: f64| {
        let y = SPLIT + heights * ELEMENT_HEIGHT;
        temperature(id, point([0.2, y, 0.3]), None)
    };
    let values = observe(
        &mesh,
        &input,
        vec![
            at("second", -1.0e-4),
            at("outside", -2.0e-9),
            at("inside", -0.5e-9),
            at("on", 0.0),
        ],
    )
    .iter()
    .map(|result| result.field.as_host_f64().unwrap()[0])
    .collect::<Vec<_>>();
    let jump = (values[3] - values[0]).abs();
    assert!(jump > 1.0, "{values:?}");
    assert!((values[1] - values[0]).abs() < 1.0e-3 * jump, "{values:?}");
    assert!((values[2] - values[3]).abs() < 1.0e-3 * jump, "{values:?}");
    for (heights, severity) in [
        (-2.0e-9, Info),
        (-0.5e-9, Warning),
        (0.5e-9, Warning),
        (2.0e-9, Info),
    ] {
        let notice = joint_notice(vec![at("near", heights)]);
        assert_eq!(notice.severity, severity, "{heights}");
    }
}
