//! Every kind of output finds its rows in every kind of field of a study with two bodies.
//!
//! The mesh stacks a solid plate and a fluid channel, in either order, so the elements of the
//! two bodies alternate in the mesh. Every stored value follows from its position (and body), so
//! an output that takes a row from another numbering gives a wrong number. Values are read from
//! stored field blocks, as studies read them.
use super::*;
use crate::{
    execution::fluid::workload::FluidCoupling,
    physics::conjugate_heat::tests::boundary,
    results::{
        field::{
            canonical_field_partition_descriptors, canonical_field_partitions,
            select_canonical_field_partitions, RecoveredFieldArtifactEntry,
            RecoveredFieldPartitionSet, RecoveredFieldSample,
        },
        observation::{
            evaluate_solid_observation_partition, reduce_observation_partitions,
            resolve_observation_plan, solid_observation_partition_source_indices,
            ObservationExecutionPolicy, ObservationPartitionPlan,
        },
    },
    topology::ProjectedElement,
};
use runmat_analysis_core::*;
use runmat_meshing_core::{
    fixtures::{fixture_region, layered_box_mesh},
    PersistentEntityId, PersistentEntityKind,
};

const SIZE: [f64; 3] = [2.0, 1.0, 0.5];
const CELLS: [usize; 3] = [3, 10, 2];
const SPLIT: f64 = 0.3;

fn region(body: &str) -> PersistentEntityId {
    PersistentEntityId::new(
        PersistentEntityKind::Region,
        body.into(),
        vec!["root".into()],
    )
}

/// A value continuous across the bodies, for fields at nodes and faces.
fn shared([x, y, z]: [f64; 3]) -> f64 {
    500.0 + 100.0 * x + 10.0 * y + z
}

/// A value that jumps between the bodies, for fields with one value per element.
fn of_body(body: &str, at: [f64; 3]) -> f64 {
    match body {
        "plate" => 3000.0 - 2.0 * shared(at),
        _ => shared(at),
    }
}

struct Study {
    mesh: SolverMeshArtifact,
    projection: AnalysisProjection,
    definitions: Vec<RecoveredFieldDefinition>,
    fields: Vec<RecoveredField>,
}

fn store(definition: &RecoveredFieldDefinition, values: Vec<f64>) -> RecoveredField {
    let shape = definition.storage_shape(values.len()).unwrap();
    let storage =
        AnalysisField::host_f64(definition.field_id(), definition.layout(), shape, values);
    RecoveredField::new(definition.clone(), RecoveredFieldSample::Final, storage).unwrap()
}

impl Study {
    fn new([lower, upper]: [&str; 2]) -> Self {
        let mesh = layered_box_mesh(CELLS, SIZE, &[(SPLIT, lower), (SIZE[1] + 1.0, upper)]);
        let projection = AnalysisProjection::derive(&mesh).unwrap();
        let derive = |selection| {
            FiniteVolumeTopology::derive_selected(
                &projection,
                FiniteVolumeProjectionPolicy::covering(&projection),
                selection,
            )
            .unwrap()
        };
        let channel = region("channel");
        let complete = derive(FiniteVolumeCellSelection::AllElements);
        let fluid = derive(FiniteVolumeCellSelection::regions(vec![channel.clone()]).unwrap());
        let mut definitions = VolumeMeshLayout::source_definitions(
            &projection,
            &fluid,
            &[],
            FluidCoupling::ConjugateHeat,
        )
        .unwrap();
        definitions.push(
            RecoveredFieldDefinition::new(
                "solid.von_mises",
                ObservationQuantity::VonMisesStress,
                FieldLocation::Element,
                RecoveredFieldEntityDomain::VolumeElements,
                ObservationQuantity::VonMisesStress.canonical_value_shape(),
                RecoveredFieldNumericRepresentation::Real,
            )
            .unwrap(),
        );
        let in_fluid = |cell: usize| {
            projection.elements[complete.cells[cell].source_element_index].region_id == channel
        };
        let values = |definition: &RecoveredFieldDefinition| -> Option<Vec<f64>> {
            let elements = projection.elements.iter();
            Some(match (definition.quantity(), definition.location()) {
                (ObservationQuantity::Temperature, _) => projection
                    .nodes
                    .iter()
                    .map(|node| shared(node.coordinates_m.canonical_value()))
                    .collect(),
                (ObservationQuantity::VonMisesStress, _) => elements
                    .map(|e| of_body(&e.region_id.source_topology_id, e.centroid_m))
                    .collect(),
                (ObservationQuantity::FluidPressure, FieldLocation::Cell) => elements
                    .filter(|e| e.region_id == channel)
                    .map(|e| shared(e.centroid_m))
                    .collect(),
                (ObservationQuantity::FluidPressure, _) => complete
                    .faces
                    .iter()
                    .filter(|f| in_fluid(f.owner) || f.neighbor.is_some_and(in_fluid))
                    .map(|f| shared(f.centroid_m))
                    .collect(),
                _ => return None,
            })
        };
        let fields = definitions
            .iter()
            .filter_map(|definition| Some(store(definition, values(definition)?)))
            .collect();
        Self {
            mesh,
            projection,
            definitions,
            fields,
        }
    }

    fn elements(&self, body: &str) -> Vec<&ProjectedElement> {
        let named = region(body);
        self.projection
            .elements
            .iter()
            .filter(|element| element.region_id == named)
            .collect()
    }

    fn position(&self, node: usize) -> [f64; 3] {
        self.projection.nodes[node].coordinates_m.canonical_value()
    }

    fn body(&self, name: &str) -> ObservationTarget {
        let mut target = RegionTarget::volume(fixture_region(name));
        target.cardinality = TargetCardinality::OneOrMore;
        target.bind_resolved_entities(vec![region(name)]).unwrap();
        ObservationTarget::Spatial(ExcitationTarget::Region(target))
    }

    /// One output read from the stored blocks of its field.
    fn read(
        &self,
        id: &str,
        request: ObservationRequest,
        field: &RecoveredField,
    ) -> Result<f64, String> {
        fn text(error: impl std::fmt::Display) -> String {
            error.to_string()
        }
        let id = ObservationId(id.into());
        let family = match field.definition().quantity() {
            ObservationQuantity::VonMisesStress => CoupledPhysicsFamily::FluidStructureInteraction,
            _ => CoupledPhysicsFamily::ConjugateHeatTransfer,
        };
        let mut step = ProcedureStep::coupled("operating_point", family, AnalysisProcedure::Static);
        step.observations = vec![request];
        let mesh = &self.projection;
        let plan = resolve_observation_plan(&step, mesh, &self.definitions, Default::default())
            .map_err(text)?;
        let entry = RecoveredFieldArtifactEntry {
            field: field.identity(),
            definition: field.definition().clone(),
            sample: field.sample(),
            partitions: canonical_field_partition_descriptors(field).map_err(text)?,
        };
        let blocks = canonical_field_partitions(field).map_err(text)?;
        let partitions =
            ObservationPartitionPlan::derive(&plan, &id, ObservationExecutionPolicy::serial())
                .map_err(text)?;
        let mut contributions = Vec::new();
        for partition in &partitions.partitions {
            let rows = solid_observation_partition_source_indices(
                &plan,
                &partitions,
                partition,
                mesh,
                &entry.definition,
            )
            .map_err(text)?;
            let selected = select_canonical_field_partitions(&entry, &rows).map_err(text)?;
            let read = blocks
                .iter()
                .filter(|block| {
                    let mut wanted = selected.descriptors.iter();
                    wanted.any(|descriptor| descriptor.partition == block.identity)
                })
                .cloned()
                .collect();
            let read = RecoveredFieldPartitionSet::new(read).map_err(text)?;
            contributions.push(
                evaluate_solid_observation_partition(
                    &plan,
                    &partitions,
                    partition,
                    mesh,
                    &read,
                    None,
                )
                .map_err(text)?,
            );
        }
        let result =
            reduce_observation_partitions(&plan, &partitions, contributions).map_err(text)?;
        match result.field.as_host_f64() {
            Some([value]) => Ok(*value),
            other => Err(format!("one value expected, got {other:?}")),
        }
    }
}

fn request(
    id: &str,
    definition: &RecoveredFieldDefinition,
    target: ObservationTarget,
    spatial: Option<SpatialReduction>,
) -> ObservationRequest {
    let ObservationRequest::History(mut spec) =
        crate::tests::nodal_history_observation(id, definition.quantity(), SamplingPolicy::Final)
    else {
        unreachable!()
    };
    let node = definition.location() == FieldLocation::Node;
    spec.target = target;
    spec.source_location = definition.location();
    spec.output_location = match spatial {
        Some(SpatialReduction::Average | SpatialReduction::MeanDifference) => FieldLocation::Global,
        None if node => FieldLocation::Point,
        _ => definition.location(),
    };
    if spec.output_location == FieldLocation::Point {
        spec.recovery = RecoveryPolicy::ShapeFunctionInterpolation;
    }
    spec.reduction = spatial.map(|spatial| ReductionPolicy {
        spatial,
        series: SeriesReduction::None,
        extrema_ties: ExtremaTiePolicy::FirstCanonical,
    });
    match spatial {
        Some(_) => ObservationRequest::Reduction(spec),
        None => ObservationRequest::Probe(spec),
    }
}

fn low_high(values: impl Iterator<Item = f64>) -> [f64; 2] {
    values.fold([f64::INFINITY, f64::NEG_INFINITY], |[low, high], value| {
        [low.min(value), high.max(value)]
    })
}

/// Reads every output of the stack `[lower, upper]` and lists those that differ from their
/// value by hand.
fn assert_outputs(layers: [&str; 2]) {
    use SpatialReduction::{Average, Maximum, MeanDifference, Minimum};
    let study = Study::new(layers);
    let changes = study
        .projection
        .elements
        .windows(2)
        .filter(|pair| pair[0].region_id != pair[1].region_id)
        .count();
    assert!(changes > 2, "the bodies alternate in the mesh: {changes}");
    // Output, field, target, reduction, value from positions alone.
    let mut rows = Vec::new();
    for field in &study.fields {
        let definition = field.definition();
        let mut add = |name: String, target, spatial, value: f64| {
            let id = format!("{}, {name}", definition.field_id());
            rows.push((id, field, target, spatial, value));
        };
        if definition.location() == FieldLocation::Face {
            // 100 per metre over the 2 m between the ends.
            let ends = ObservationTarget::RegionPair {
                first: boundary(&study.mesh, "channel_x_max"),
                second: boundary(&study.mesh, "channel_x_min"),
            };
            add("end to end".into(), ends, Some(MeanDifference), 200.0);
            continue;
        }
        let node = definition.location() == FieldLocation::Node;
        let fluid_only = definition.quantity() == ObservationQuantity::FluidPressure;
        for body in layers {
            if fluid_only && body == "plate" {
                continue;
            }
            let elements = study.elements(body);
            let value = |at| if node { shared(at) } else { of_body(body, at) };
            for k in [
                0,
                elements.len() / 3,
                elements.len() / 2,
                elements.len() - 1,
            ] {
                let at = elements[k].centroid_m;
                let position = runmat_types::physical::Quantity::new(at);
                let target = ObservationTarget::Point { position };
                add(format!("point {k} in {body}"), target, None, value(at));
            }
            let [low, high] = if node {
                let nodes = elements.iter().flat_map(|e| &e.node_indices);
                low_high(nodes.map(|&n| value(study.position(n))))
            } else {
                low_high(elements.iter().map(|e| value(e.centroid_m)))
            };
            let over = || study.body(body);
            add(format!("min over {body}"), over(), Some(Minimum), low);
            add(format!("max over {body}"), over(), Some(Maximum), high);
            if !fluid_only {
                // A linear value's mean over a body is its value at the body's centre.
                let y = if body == layers[0] {
                    SPLIT / 2.0
                } else {
                    (SPLIT + SIZE[1]) / 2.0
                };
                let mean = value([SIZE[0] / 2.0, y, SIZE[2] / 2.0]);
                add(format!("mean over {body}"), over(), Some(Average), mean);
            }
        }
        let upper = layers[1];
        let top = || {
            let face = boundary(&study.mesh, &format!("{upper}_y_max"));
            ObservationTarget::Spatial(ExcitationTarget::Region(face))
        };
        if node {
            let centre = shared([SIZE[0] / 2.0, SIZE[1], SIZE[2] / 2.0]);
            add("mean over top".into(), top(), Some(Average), centre);
            add("max over top".into(), top(), Some(Maximum), shared(SIZE));
        } else if !fluid_only {
            let elements = study.elements(upper);
            let owners = elements.iter().filter(|e| {
                let nodes = e.node_indices.iter();
                nodes.filter(|&&n| study.position(n)[1] == SIZE[1]).count() == 3
            });
            let [_, high] = low_high(owners.map(|e| of_body(upper, e.centroid_m)));
            add("max over top".into(), top(), Some(Maximum), high);
        }
    }
    let total = rows.len();
    let mut wrong = Vec::new();
    for (id, field, target, spatial, hand) in rows {
        let request = request(&id, field.definition(), target, spatial);
        match study.read(&id, request, field) {
            Ok(value) if (value - hand).abs() <= 1e-9 * hand.abs() => {}
            Ok(value) => wrong.push(format!("WRONG {id}: {value}, by hand {hand}")),
            Err(error) => wrong.push(format!("STOPS {id}: {error}")),
        }
    }
    assert!(
        wrong.is_empty(),
        "{} of {total} outputs:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}

#[test]
fn outputs_of_a_solid_under_a_fluid_read_their_own_rows() {
    assert_outputs(["plate", "channel"]);
}

#[test]
fn outputs_of_a_fluid_under_a_solid_read_their_own_rows() {
    assert_outputs(["channel", "plate"]);
}
