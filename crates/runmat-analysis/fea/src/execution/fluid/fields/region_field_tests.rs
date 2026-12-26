//! Outputs of a field that exists only on the fluid of a coupled mesh.
//!
//! Every cell and face holds a known function of its position, so each output has a hand value.
//! Each output is read twice: from the field in memory and from its stored partitions.
use super::*;
use crate::{
    execution::fluid::workload::FluidCoupling,
    physics::conjugate_heat::tests::{boundary, case, prepare, Case, PLATE},
    results::{
        field::{
            canonical_field_partition_descriptors, canonical_field_partitions,
            select_canonical_field_partitions, RecoveredFieldArtifactEntry, RecoveredFieldCatalog,
            RecoveredFieldPartitionSet, RecoveredFieldSample,
            RECOVERED_FIELD_PARTITION_ENTITY_COUNT,
        },
        observation::{
            evaluate_observations, evaluate_solid_observation_partition,
            prepare_solid_observation_field_partition, reduce_observation_partitions,
            resolve_observation_plan, solid_observation_partition_source_indices,
            verify_observation_plan, ObservationExecutionPolicy, ObservationLimits,
            ObservationPartition, ObservationPartitionPlan, ObservationResult,
        },
    },
};
use runmat_analysis_core::*;
use runmat_meshing_core::{fixtures::fixture_region, PersistentEntityId, PersistentEntityKind};

const TIMES: [f64; 2] = [0.1, 0.2];

/// Pressure in Pa at one position. Velocity is this value times [1, 2, 3].
fn hand(sample: RecoveredFieldSample, [x, y, z]: [f64; 3]) -> f64 {
    let state = match sample {
        RecoveredFieldSample::TimeSeconds(time) => 1000.0 * time,
        _ => 0.0,
    };
    500.0 + 100.0 * x + 10.0 * y + z + state
}

fn region(body: &str) -> PersistentEntityId {
    PersistentEntityId::new(
        PersistentEntityKind::Region,
        body.into(),
        vec!["root".into()],
    )
}

struct Fluid {
    counts: RecoveredFieldEntityCounts,
    case: Case,
    projection: AnalysisProjection,
    definitions: Vec<RecoveredFieldDefinition>,
    cells: Vec<[f64; 3]>,
    faces: Vec<[f64; 3]>,
}

/// The two-body box with the named bodies as the fluid.
fn fluid(cells: [usize; 3], bodies: &[&str], coupling: FluidCoupling) -> Fluid {
    let case = case(cells, ThermalInterfaceTransfer::Perfect);
    let projection = prepare(&case).projection;
    let derive = |selection| {
        FiniteVolumeTopology::derive_selected(
            &projection,
            FiniteVolumeProjectionPolicy::covering(&projection),
            selection,
        )
        .unwrap()
    };
    let regions = bodies.iter().map(|body| region(body)).collect::<Vec<_>>();
    let complete = derive(FiniteVolumeCellSelection::AllElements);
    let selected = derive(FiniteVolumeCellSelection::regions(regions.clone()).unwrap());
    let definitions = VolumeMeshLayout::source_definitions(
        &projection,
        &selected,
        &case.model.interfaces,
        coupling,
    )
    .unwrap();
    let inside = |cell: usize| {
        let element = complete.cells[cell].source_element_index;
        regions.contains(&projection.elements[element].region_id)
    };
    let cells = projection
        .elements
        .iter()
        .filter(|element| regions.contains(&element.region_id))
        .map(|element| element.centroid_m)
        .collect();
    let faces = complete
        .faces
        .iter()
        .filter(|face| inside(face.owner) || face.neighbor.is_some_and(inside))
        .map(|face| face.centroid_m)
        .collect();
    Fluid {
        counts: counts(&projection, complete.faces.len()),
        case,
        projection,
        definitions,
        cells,
        faces,
    }
}

impl Fluid {
    fn definition(
        &self,
        quantity: ObservationQuantity,
        location: FieldLocation,
    ) -> &RecoveredFieldDefinition {
        self.definitions
            .iter()
            .find(|d| d.quantity() == quantity && d.location() == location)
            .unwrap()
    }

    fn field(
        &self,
        definition: &RecoveredFieldDefinition,
        sample: RecoveredFieldSample,
    ) -> RecoveredField {
        let positions = match definition.location() {
            FieldLocation::Face => &self.faces,
            _ => &self.cells,
        };
        let components = definition.value_shape().component_count().unwrap();
        let values = positions
            .iter()
            .flat_map(|&at| (1..=components).map(move |k| k as f64 * hand(sample, at)))
            .collect();
        let storage = AnalysisField::host_f64(
            definition.field_id(),
            definition.layout(),
            definition.storage_shape(positions.len()).unwrap(),
            values,
        );
        RecoveredField::new(definition.clone(), sample, storage).unwrap()
    }

    /// How often consecutive mesh cells change between the fluid and the rest.
    fn changes(&self, bodies: &[&str]) -> usize {
        let regions = bodies.iter().map(|body| region(body)).collect::<Vec<_>>();
        let inside =
            |element: &crate::topology::ProjectedElement| regions.contains(&element.region_id);
        let elements = &self.projection.elements;
        elements
            .windows(2)
            .filter(|pair| inside(&pair[0]) != inside(&pair[1]))
            .count()
    }

    fn body(&self, name: &str) -> ObservationTarget {
        let mut target = RegionTarget::volume(fixture_region(name));
        target.cardinality = TargetCardinality::OneOrMore;
        target.bind_resolved_entities(vec![region(name)]).unwrap();
        ObservationTarget::Spatial(ExcitationTarget::Region(target))
    }

    /// Fluid cell positions of one body, in stored order.
    fn body_cells(&self, name: &str) -> Vec<[f64; 3]> {
        self.projection
            .elements
            .iter()
            .filter(|element| element.region_id == region(name))
            .map(|element| element.centroid_m)
            .collect()
    }
}

fn request(
    id: &str,
    definition: &RecoveredFieldDefinition,
    target: ObservationTarget,
    spatial: Option<SpatialReduction>,
    transient: bool,
) -> ObservationRequest {
    let sampling = if transient {
        SamplingPolicy::TimeSeconds(TIMES.to_vec())
    } else {
        SamplingPolicy::Final
    };
    let ObservationRequest::History(mut spec) =
        crate::tests::nodal_history_observation(id, definition.quantity(), sampling)
    else {
        unreachable!()
    };
    let point = matches!(target, ObservationTarget::Point { .. });
    spec.target = target;
    spec.source_location = definition.location();
    spec.output_location = if spatial.is_some_and(SpatialReduction::is_paired) {
        FieldLocation::Global
    } else {
        definition.location()
    };
    spec.reduction = spatial.map(|spatial| ReductionPolicy {
        spatial,
        series: SeriesReduction::None,
        extrema_ties: ExtremaTiePolicy::FirstCanonical,
    });
    match (transient, spatial, point) {
        (true, ..) => ObservationRequest::History(spec),
        (_, Some(_), _) => ObservationRequest::Reduction(spec),
        (_, _, true) => ObservationRequest::Probe(spec),
        _ => ObservationRequest::Field(spec),
    }
}

/// One output of one sample, from the field in memory and from its stored partitions as an
/// execution worker reads them.
fn both_paths(
    plan: &crate::results::observation::ResolvedObservationPlan,
    projection: &AnalysisProjection,
    id: &ObservationId,
    field: &RecoveredField,
) -> [(&'static str, ObservationResult); 2] {
    let entry = RecoveredFieldArtifactEntry {
        field: field.identity(),
        definition: field.definition().clone(),
        sample: field.sample(),
        partitions: canonical_field_partition_descriptors(field).unwrap(),
    };
    let blocks = canonical_field_partitions(field).unwrap();
    let partitions = ObservationPartitionPlan::derive(
        plan,
        id,
        ObservationExecutionPolicy::canonical(std::num::NonZeroU32::new(3).unwrap()),
    )
    .unwrap();
    let evaluate = |read: &dyn Fn(&ObservationPartition) -> RecoveredFieldPartitionSet| {
        let contributions = partitions
            .partitions
            .iter()
            .map(|partition| {
                evaluate_solid_observation_partition(
                    plan,
                    &partitions,
                    partition,
                    projection,
                    &read(partition),
                    None,
                )
                .unwrap()
            })
            .collect();
        reduce_observation_partitions(plan, &partitions, contributions).unwrap()
    };
    let memory = evaluate(&|partition| {
        prepare_solid_observation_field_partition(plan, &partitions, partition, projection, field)
            .unwrap()
    });
    let stored = evaluate(&|partition| {
        let positions = solid_observation_partition_source_indices(
            plan,
            &partitions,
            partition,
            projection,
            &entry.definition,
        )
        .unwrap();
        let selected = select_canonical_field_partitions(&entry, &positions).unwrap();
        let wanted = |identity| {
            let mut descriptors = selected.descriptors.iter();
            descriptors.any(|descriptor| descriptor.partition == identity)
        };
        let read = RecoveredFieldPartitionSet::new(
            blocks
                .iter()
                .filter(|block| wanted(block.identity))
                .cloned()
                .collect(),
        )
        .unwrap();
        assert_eq!(read.identity, selected.identity);
        read
    });
    [("memory", memory), ("storage", stored)]
}

fn assert_outputs_read_the_fluid(fluid: &Fluid, bodies: &[&str], transient: bool) {
    assert_outputs(fluid, bodies, transient, true);
}

fn assert_outputs(fluid: &Fluid, bodies: &[&str], transient: bool, faces: bool) {
    let mut step = ProcedureStep::coupled(
        "operating_point",
        CoupledPhysicsFamily::ConjugateHeatTransfer,
        if transient {
            AnalysisProcedure::TransientResponse
        } else {
            AnalysisProcedure::Static
        },
    );
    let mut fields = Vec::new();
    // Output id -> positions of the values it reads; two positions mean their difference.
    let mut expected: Vec<(ObservationId, RecoveredFieldDefinition, Vec<[f64; 3]>)> = Vec::new();
    let samples = if transient {
        TIMES.map(RecoveredFieldSample::TimeSeconds).to_vec()
    } else {
        vec![RecoveredFieldSample::Final]
    };
    let low_high = |cells: &[[f64; 3]]| {
        let at = |p: &[f64; 3]| hand(RecoveredFieldSample::Final, *p);
        let order = |a: &&[f64; 3], b: &&[f64; 3]| at(a).total_cmp(&at(b));
        [
            *cells.iter().min_by(order).unwrap(),
            *cells.iter().max_by(order).unwrap(),
        ]
    };
    for (quantity, location) in [
        (ObservationQuantity::FluidPressure, FieldLocation::Cell),
        (ObservationQuantity::FluidVelocity, FieldLocation::Cell),
        (ObservationQuantity::FluidPressure, FieldLocation::Face),
    ] {
        if location == FieldLocation::Face && !faces {
            continue;
        }
        let definition = fluid.definition(quantity, location);
        fields.extend(samples.iter().map(|&s| fluid.field(definition, s)));
        let mut add = |name: String, target, spatial, positions| {
            let id = format!("{quantity:?}-{location:?}-{name}");
            step.observations
                .push(request(&id, definition, target, spatial, transient));
            expected.push((ObservationId(id), definition.clone(), positions));
        };
        if location == FieldLocation::Face {
            add(
                "whole".into(),
                ObservationTarget::WholeModel,
                None,
                fluid.faces.clone(),
            );
            // Faces x = 0 and x = 2 m: 100 Pa/m over 2 m.
            add(
                "drop".into(),
                ObservationTarget::RegionPair {
                    first: boundary(&fluid.case.mesh, &format!("{}_x_max", bodies[0])),
                    second: boundary(&fluid.case.mesh, &format!("{}_x_min", bodies[0])),
                },
                Some(SpatialReduction::MeanDifference),
                Vec::new(),
            );
            continue;
        }
        add(
            "whole".into(),
            ObservationTarget::WholeModel,
            None,
            fluid.cells.clone(),
        );
        for body in bodies {
            let cells = fluid.body_cells(body);
            add(body.to_string(), fluid.body(body), None, cells.clone());
            for at in [0, cells.len() / 3, cells.len() / 2, cells.len() - 1] {
                add(
                    format!("{body}-point-{at}"),
                    ObservationTarget::Point {
                        position: runmat_types::physical::Quantity::new(cells[at]),
                    },
                    None,
                    vec![cells[at]],
                );
            }
            if quantity == ObservationQuantity::FluidPressure {
                let [low, high] = low_high(&cells);
                for (name, spatial, at) in [
                    ("min", SpatialReduction::Minimum, low),
                    ("max", SpatialReduction::Maximum, high),
                ] {
                    add(
                        format!("{body}-{name}"),
                        fluid.body(body),
                        Some(spatial),
                        vec![at],
                    );
                }
            }
        }
    }
    let plan = resolve_observation_plan(
        &step,
        &fluid.projection,
        &fluid.definitions,
        Default::default(),
    )
    .unwrap();
    // A study resolves its outputs again on its mesh before it publishes them.
    let definitions = fluid.definitions.iter();
    verify_observation_plan(&step, &fluid.projection, definitions, &plan).unwrap();
    // The evaluator of a whole catalog takes final outputs only.
    let catalog = (!transient).then(|| {
        evaluate_observations(
            &plan,
            &fluid.projection,
            &RecoveredFieldCatalog::new_for_topology(
                fluid.projection.projection_digest,
                fluid.counts,
                fields.clone(),
            )
            .unwrap(),
        )
        .unwrap()
    });
    for (id, definition, positions) in &expected {
        let components = definition.value_shape().component_count().unwrap();
        for sample in &samples {
            let hand = if positions.is_empty() {
                vec![200.0]
            } else {
                positions
                    .iter()
                    .flat_map(|&at| (1..=components).map(move |k| k as f64 * hand(*sample, at)))
                    .collect::<Vec<_>>()
            };
            let field = fields
                .iter()
                .find(|field| field.definition() == definition && field.sample() == *sample)
                .unwrap();
            let mut results = both_paths(&plan, &fluid.projection, id, field).to_vec();
            if let Some(catalog) = &catalog {
                assert_eq!(catalog.len(), expected.len());
                let mut results_of_id = catalog.iter().filter(|r| r.observation_id == *id);
                results.push(("catalog", results_of_id.next().unwrap().clone()));
            }
            for (path, result) in &results {
                let values = result.field.as_host_f64().unwrap();
                assert_eq!(values.len(), hand.len(), "{} from {path}", id.0);
                for (value, hand) in values.iter().zip(&hand) {
                    assert!(
                        (value - hand).abs() < 1e-9 * hand,
                        "{} from {path} at {sample:?}: {value}, by hand {hand}",
                        id.0
                    );
                }
            }
        }
    }
}

const COUPLINGS: [FluidCoupling; 2] = [FluidCoupling::ConjugateHeat, FluidCoupling::FluidStructure];

/// The fluid is each body in turn, so the solid comes first in the mesh once and last once.
/// Solid and fluid cells alternate along the mesh: no fixed shift relates a cell's mesh index to
/// its stored position.
#[test]
fn fluid_only_outputs_match_hand_values_from_memory_and_from_storage() {
    let mut first = Vec::new();
    for body in ["plate", "channel"] {
        for coupling in COUPLINGS {
            let fluid = fluid([4, 10, 2], &[body], coupling);
            assert!(!fluid
                .definition(ObservationQuantity::FluidPressure, FieldLocation::Cell)
                .support()
                .is_complete());
            assert_eq!(fluid.changes(&[body]), 7);
            for transient in [false, true] {
                assert_outputs_read_the_fluid(&fluid, &[body], transient);
            }
            first.push(fluid.projection.elements[0].region_id == region(body));
        }
    }
    assert!(first.contains(&true) && first.contains(&false));
}

/// Enough fluid cells for several stored blocks.
#[test]
fn fluid_only_outputs_read_the_right_stored_block() {
    let fluid = fluid([20, 10, 20], &["channel"], FluidCoupling::ConjugateHeat);
    assert!(fluid.cells.len() > RECOVERED_FIELD_PARTITION_ENTITY_COUNT);
    assert_eq!(fluid.changes(&["channel"]), 39);
    assert_outputs(&fluid, &["channel"], false, false);
}

/// Without a solid the field covers the mesh and its storage positions are the mesh's own.
#[test]
fn a_flow_without_a_solid_reads_the_mesh_positions_unchanged() {
    let fluid = fluid([4, 10, 2], &["plate", "channel"], FluidCoupling::Standalone);
    let pressure = fluid.definition(ObservationQuantity::FluidPressure, FieldLocation::Cell);
    assert!(pressure.support().is_complete());
    let stored = pressure.stored_positions(None).unwrap();
    let entities = vec![0, 7, fluid.cells.len() - 1];
    assert_eq!(stored.positions(entities.clone()).unwrap(), entities);
    assert_outputs_read_the_fluid(&fluid, &["plate", "channel"], false);
}

/// A solid cell has no pressure: the conversion refuses it.
#[test]
fn an_entity_outside_the_fluid_has_no_stored_position() {
    let fluid = fluid([4, 10, 2], &["channel"], FluidCoupling::ConjugateHeat);
    let pressure = fluid.definition(ObservationQuantity::FluidPressure, FieldLocation::Cell);
    assert!(pressure.stored_positions(None).is_err());
    let stored = pressure
        .stored_positions(Some(crate::results::field::SupportTopology {
            projection: &fluid.projection,
            face_elements: None,
        }))
        .unwrap();
    let solid = fluid
        .projection
        .elements
        .iter()
        .position(|element| element.region_id == region("plate"))
        .unwrap();
    assert_eq!(stored.position(solid), None);
    assert!(stored.positions(vec![solid]).is_err());
}

/// Every cell whose mesh index is also a stored position of another cell: reading the store at
/// the mesh index gives a plausible number from the wrong place, with no error.
#[test]
fn a_point_reads_its_own_cell_and_not_the_cell_stored_at_its_mesh_index() {
    let fluid = fluid([4, 10, 2], &["channel"], FluidCoupling::ConjugateHeat);
    let definition = fluid.definition(ObservationQuantity::FluidPressure, FieldLocation::Cell);
    let elements = &fluid.projection.elements;
    let points = (0..fluid.cells.len())
        .filter(|&index| elements[index].region_id == region("channel"))
        .map(|index| elements[index].centroid_m)
        .collect::<Vec<_>>();
    assert!(points.len() > 50);
    let mut step = ProcedureStep::coupled(
        "operating_point",
        CoupledPhysicsFamily::ConjugateHeatTransfer,
        AnalysisProcedure::Static,
    );
    for (index, &at) in points.iter().enumerate() {
        let target = ObservationTarget::Point {
            position: runmat_types::physical::Quantity::new(at),
        };
        let id = format!("point-{index}");
        step.observations
            .push(request(&id, definition, target, None, false));
    }
    let plan = resolve_observation_plan(
        &step,
        &fluid.projection,
        &fluid.definitions,
        Default::default(),
    )
    .unwrap();
    let field = fluid.field(definition, RecoveredFieldSample::Final);
    let mut wrong = Vec::new();
    for (index, &at) in points.iter().enumerate() {
        let id = ObservationId(format!("point-{index}"));
        let hand = hand(RecoveredFieldSample::Final, at);
        for (path, result) in both_paths(&plan, &fluid.projection, &id, &field) {
            let value = result.field.as_host_f64().unwrap()[0];
            if (value - hand).abs() > 1e-9 * hand {
                wrong.push(format!("{path} at {at:?}: {value} Pa, by hand {hand} Pa"));
            }
        }
    }
    assert!(
        wrong.is_empty(),
        "{} wrong values, first {}",
        wrong.len(),
        wrong[0]
    );
}

/// Wall shear over a wall of the fluid, on the outside and where it touches the solid: every
/// face value and the peak magnitude.
#[test]
fn wall_shear_over_a_face_reads_the_faces_of_that_wall() {
    let final_value = |at| hand(RecoveredFieldSample::Final, at);
    for (body, coupling) in [
        ("plate", COUPLINGS[0]),
        ("channel", COUPLINGS[0]),
        ("channel", COUPLINGS[1]),
    ] {
        let fluid = fluid([4, 10, 2], &[body], coupling);
        let definition =
            fluid.definition(ObservationQuantity::WallShearStress, FieldLocation::Face);
        assert!(!definition.support().is_complete());
        let on = |axis: usize, bound: f64| {
            let faces = fluid.faces.iter().copied();
            faces
                .filter(|at| (at[axis] - bound).abs() < 1e-12)
                .collect::<Vec<_>>()
        };
        let walls = [
            (format!("{body}_z_min"), on(2, 0.0)),
            ("interface_channel_plate".to_string(), on(1, PLATE)),
        ];
        let mut step = ProcedureStep::coupled(
            "operating_point",
            CoupledPhysicsFamily::ConjugateHeatTransfer,
            AnalysisProcedure::Static,
        );
        for (wall, _) in &walls {
            let region = boundary(&fluid.case.mesh, wall);
            let target = ObservationTarget::Spatial(ExcitationTarget::Region(region));
            step.observations
                .push(request(wall, definition, target.clone(), None, false));
            let largest = Some(SpatialReduction::Maximum);
            let mut peak = request(&format!("{wall}-peak"), definition, target, largest, false);
            if let ObservationRequest::Reduction(spec) = &mut peak {
                spec.component = ObservationComponent::Magnitude;
            }
            step.observations.push(peak);
        }
        let plan = resolve_observation_plan(
            &step,
            &fluid.projection,
            &fluid.definitions,
            Default::default(),
        )
        .unwrap();
        let field = fluid.field(definition, RecoveredFieldSample::Final);
        for (wall, faces) in &walls {
            assert!(!faces.is_empty());
            let each = faces
                .iter()
                .flat_map(|&at| [1.0, 2.0, 3.0].map(|k| k * final_value(at)))
                .collect::<Vec<_>>();
            let peak = faces
                .iter()
                .map(|&at| 14_f64.sqrt() * final_value(at))
                .fold(0.0, f64::max);
            for (id, hand) in [(wall.clone(), each), (format!("{wall}-peak"), vec![peak])] {
                let id = ObservationId(id);
                for (path, result) in both_paths(&plan, &fluid.projection, &id, &field) {
                    let values = result.field.as_host_f64().unwrap();
                    assert_eq!(values.len(), hand.len(), "{} from {path}", id.0);
                    for (value, hand) in values.iter().zip(&hand) {
                        assert!(
                            (value - hand).abs() < 1e-9 * hand,
                            "{} from {path}: {value}, by hand {hand}",
                            id.0
                        );
                    }
                }
            }
        }
    }
}

/// The limit on selected entities counts the fluid's cells, not the mesh's.
#[test]
fn the_whole_fluid_field_is_limited_by_its_own_cell_count() {
    let fluid = fluid([4, 10, 2], &["channel"], FluidCoupling::ConjugateHeat);
    assert!(fluid.cells.len() < fluid.projection.elements.len());
    let definition = fluid.definition(ObservationQuantity::FluidPressure, FieldLocation::Cell);
    let mut step = ProcedureStep::coupled(
        "operating_point",
        CoupledPhysicsFamily::ConjugateHeatTransfer,
        AnalysisProcedure::Static,
    );
    let whole = ObservationTarget::WholeModel;
    step.observations = vec![
        request("whole", definition, whole, None, false),
        request("body", definition, fluid.body("channel"), None, false),
    ];
    for observation in step.observations.clone() {
        step.observations = vec![observation];
        let resolve = |maximum_selected_entities| {
            let limits = ObservationLimits {
                maximum_selected_entities,
                ..Default::default()
            };
            resolve_observation_plan(&step, &fluid.projection, &fluid.definitions, limits)
        };
        assert!(resolve(fluid.cells.len()).is_ok());
        let error = resolve(fluid.cells.len() - 1).unwrap_err().to_string();
        let output = &step.observations[0].observation_id().0;
        assert_eq!(
            error,
            format!("Output `{output}`: observation resource limit exceeded: selected topology entities")
        );
    }
}
