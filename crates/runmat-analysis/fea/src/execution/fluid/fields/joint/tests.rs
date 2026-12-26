//! Each side of a resistive wall read through published outputs, against series conduction.
use super::super::body_output_tests::body;
use super::*;
use crate::{
    physics::conjugate_heat::{
        tests::{
            boundary, case, exact, input, prepare, prescribe, Case, Prepared, FLUX, HEIGHT, PLATE,
            TOP,
        },
        ConjugateHeatProblem,
    },
    pipeline::thermal::physical::interface_side_tests::{close, temperature},
    results::{
        field::{RecoveredFieldCatalog, RecoveredFieldSample},
        observation::{
            evaluate_observations, evaluate_partitioned_observation, resolve_observation_plan,
            verify_observation_plan, ObservationError, ObservationExecutionPolicy,
            ObservationPartitionPlan, ObservationPartitionTarget, ObservationResult,
            ObservationTopology, ResolvedObservationPlan,
        },
    },
};
use runmat_analysis_core::*;
use runmat_meshing_core::fixtures::{fixture_region, fixture_solid, layered_box_mesh};

/// 5000 W/m^2 through 2e-3 K m^2/W: a 10 K jump at the wall.
const RESISTANCE: f64 = 2e-3;

/// A solved study with the fields and definitions it publishes.
struct Solved {
    case: Case,
    prepared: Prepared,
    definitions: Vec<RecoveredFieldDefinition>,
    fields: Vec<RecoveredField>,
}

fn solve(mut case: Case) -> Solved {
    prescribe(&mut case, "channel_y_max", TOP);
    solve_prescribed(case)
}

fn solve_prescribed(case: Case) -> Solved {
    let prepared = prepare(&case);
    let flux = vec![0.0; prepared.topology.faces.len()];
    let energy = ConjugateHeatProblem::prepare(input(&case, &prepared, &flux))
        .unwrap()
        .solve()
        .unwrap();
    // The definitions the study publishes: cell fields place its outputs on the mesh with faces.
    let definitions = VolumeMeshLayout::source_definitions(
        &prepared.projection,
        &prepared.topology,
        &case.model.interfaces,
        FluidCoupling::ConjugateHeat,
    )
    .unwrap();
    let field = |definition: &RecoveredFieldDefinition, values: Vec<f64>| {
        let storage = AnalysisField::host_f64(
            definition.field_id(),
            definition.layout(),
            definition.storage_shape(values.len()).unwrap(),
            values,
        );
        RecoveredField::new(definition.clone(), RecoveredFieldSample::Final, storage).unwrap()
    };
    let mut fields = vec![field(&definitions[6], energy.temperature_k.clone())];
    if let Some(side) = SecondSideField::derive(
        &prepared.projection,
        &prepared.topology,
        &case.model.interfaces,
        FluidCoupling::ConjugateHeat,
    )
    .unwrap()
    {
        // Observation planning reads stored values by mesh node.
        let values = side.values(&energy).collect::<Vec<_>>();
        assert_eq!(values.len(), prepared.projection.nodes.len());
        fields.push(field(&side.definition, values));
    }
    Solved {
        case,
        prepared,
        definitions,
        fields,
    }
}

impl Solved {
    fn outputs(
        &self,
        requests: Vec<ObservationRequest>,
    ) -> Result<Vec<ObservationResult>, ObservationError> {
        let mut step = self.case.model.sequence.steps[0].clone();
        step.observations = requests;
        let projection = &self.prepared.projection;
        let plan =
            resolve_observation_plan(&step, projection, &self.definitions, Default::default())?;
        let catalog = RecoveredFieldCatalog::new(projection, self.fields.clone()).unwrap();
        Ok(evaluate_observations(&plan, projection, &catalog).unwrap())
    }

    fn step(&self, requests: Vec<ObservationRequest>) -> ProcedureStep {
        let mut step = self.case.model.sequence.steps[0].clone();
        step.observations = requests;
        step
    }

    fn plan(&self, step: &ProcedureStep) -> ResolvedObservationPlan {
        let projection = &self.prepared.projection;
        resolve_observation_plan(step, projection, &self.definitions, Default::default()).unwrap()
    }

    /// Reads `heights` as one path and requires, bit for bit, what each point reads alone.
    fn assert_path_reads_its_points(&self, heights: &[f64]) -> ObservationResult {
        let values = |result: &ObservationResult| {
            let values = result.field.as_host_f64().unwrap();
            values
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        };
        let mut requests = vec![path("path", heights)];
        requests.extend(heights.iter().enumerate().map(|(index, &y)| {
            let position = Position::new([0.31, y, 0.107]);
            temperature(
                &format!("alone_{index}"),
                ObservationTarget::Point { position },
                None,
            )
        }));
        let mut results = self.outputs(requests).unwrap();
        let alone = results[1..].iter().flat_map(values).collect::<Vec<_>>();
        assert_eq!(values(&results[0]), alone, "{heights:?}");
        results.swap_remove(0)
    }

    fn assert_outputs(&self, expected: &[(&str, ObservationTarget, SpatialReduction, f64)]) {
        let requests = expected
            .iter()
            .map(|(id, target, reduction, _)| temperature(id, target.clone(), Some(*reduction)));
        let results = self.outputs(requests.collect()).unwrap();
        assert_eq!(results.len(), expected.len());
        for (result, (_, _, _, value)) in results.iter().zip(expected) {
            close(result, *value, 1e-7 * value);
        }
    }

    /// The temperature at heights above one point of the floor, away from every cell face.
    fn assert_points(&self, expected: &[(&str, f64, f64)]) {
        let requests = expected.iter().map(|&(id, y, _)| {
            let position = Position::new([0.31, y, 0.107]);
            temperature(id, ObservationTarget::Point { position }, None)
        });
        let results = self.outputs(requests.collect()).unwrap();
        assert_eq!(results.len(), expected.len());
        for (result, &(_, _, value)) in results.iter().zip(expected) {
            close(result, value, 1e-7 * value);
        }
    }

    /// The bodies as the study names them.
    fn names<const N: usize>(&self, bodies: [&str; N]) -> [String; N] {
        bodies.map(|body| {
            let mut elements = self.prepared.projection.elements.iter();
            let element = elements
                .find(|element| element.region_id.source_topology_id == body)
                .unwrap();
            joint_side::body_name(&self.case.model, &element.region_id, &element.provenance)
        })
    }

    fn face(&self, name: &str) -> ObservationTarget {
        region(boundary(&self.case.mesh, name))
    }

    fn solid(&self, name: &str) -> ObservationTarget {
        region(body(&self.prepared.projection, fixture_solid(name)))
    }

    fn channel(&self) -> ObservationTarget {
        region(body(&self.prepared.projection, fixture_region("channel")))
    }

    /// What the run says about its joints. The fluid is known by its velocity field.
    fn statements(&self) -> Vec<String> {
        let definition = self.definitions[0].clone();
        assert_eq!(definition.field_id(), "cfd.velocity");
        let cells = definition.support().stored_entities(0);
        let storage = AnalysisField::host_f64(
            definition.field_id(),
            definition.layout(),
            definition.storage_shape(cells).unwrap(),
            vec![0.0; 3 * cells],
        );
        let velocity =
            RecoveredField::new(definition, RecoveredFieldSample::Final, storage).unwrap();
        let mut fields = vec![velocity];
        fields.extend(self.fields.iter().cloned());
        joint_side_statements(&self.case.model, &self.case.mesh, &fields)
            .unwrap()
            .into_iter()
            .map(|diagnostic| {
                assert_eq!(diagnostic.code, crate::diagnostics::THERMAL_JOINT_SIDE_CODE);
                assert_eq!(diagnostic.severity, FeaDiagnosticSeverity::Warning);
                diagnostic.message
            })
            .collect()
    }
}

fn region(target: RegionTarget) -> ObservationTarget {
    ObservationTarget::Spatial(ExcitationTarget::Region(target))
}

fn whole_model() -> ObservationTarget {
    ObservationTarget::Spatial(ExcitationTarget::WholeModel)
}

fn resistive() -> ThermalInterfaceTransfer {
    ThermalInterfaceTransfer::Resistance(ThermalContactResistance::new(RESISTANCE))
}

#[test]
fn faces_of_the_fluid_read_the_fluid_and_the_wall_reads_the_solid() {
    use SpatialReduction::{Average, Maximum, Minimum};
    let solved = solve(case([3, 10, 2], resistive()));
    let wall = exact(PLATE - 1e-15, RESISTANCE);
    let bulk = exact((PLATE + HEIGHT) / 2.0, 0.0);
    solved.assert_outputs(&[
        // Both ends of the channel share an edge with the wall.
        (
            "outlet_peak",
            solved.face("channel_x_max"),
            Maximum,
            exact(PLATE, 0.0),
        ),
        ("outlet_mean", solved.face("channel_x_max"), Average, bulk),
        (
            "inlet_peak",
            solved.face("channel_x_min"),
            Maximum,
            exact(PLATE, 0.0),
        ),
        ("coolant_peak", solved.channel(), Maximum, exact(PLATE, 0.0)),
        ("coolant_mean", solved.channel(), Average, bulk),
        (
            "wall_mean",
            solved.face("interface_channel_plate"),
            Average,
            wall,
        ),
        (
            "wall_peak",
            solved.face("interface_channel_plate"),
            Maximum,
            wall,
        ),
        ("plate_end", solved.face("plate_x_max"), Minimum, wall),
        ("plate_coldest", solved.solid("plate"), Minimum, wall),
        (
            "plate_mean",
            solved.solid("plate"),
            Average,
            exact(PLATE / 2.0, RESISTANCE),
        ),
        ("hottest", whole_model(), Maximum, exact(0.0, RESISTANCE)),
        ("coldest", whole_model(), Minimum, TOP),
    ]);
    let [statement] = &solved.statements()[..] else {
        panic!("one pair of bodies");
    };
    let [plate, coolant] = solved.names(["plate", "channel"]);
    assert_eq!(
        statement,
        &format!(
            "At walls with a thermal resistance, temperature outputs give the temperature of \
             `{plate}`. The temperature of `{coolant}` there differs by up to 10.0 K. Outputs over \
             faces of `{coolant}` alone, such as an outlet, give the temperature of `{coolant}`. \
             For the temperature of `{coolant}` at the wall, use `interpolate` with a point just \
             inside `{coolant}`."
        )
    );
}

#[test]
fn a_point_beside_a_resistive_wall_reads_the_body_it_lies_in() {
    let solved = solve(case([3, 10, 2], resistive()));
    solved.assert_points(&[
        ("in_coolant", PLATE + 1e-6, exact(PLATE + 1e-6, 0.0)),
        ("mid_cell", PLATE + 0.04, exact(PLATE + 0.04, 0.0)),
        ("at_wall", PLATE, exact(PLATE - 1e-15, RESISTANCE)),
        ("in_plate", PLATE - 1e-6, exact(PLATE - 1e-6, RESISTANCE)),
    ]);
}

/// The temperature at heights above one point of the floor, as one output.
fn path(id: &str, heights: &[f64]) -> ObservationRequest {
    let at = |&y: &f64| Position::new([0.31, y, 0.107]);
    let first = ObservationTarget::Point {
        position: at(&heights[0]),
    };
    let ObservationRequest::Field(mut spec) = temperature(id, first, None) else {
        unreachable!()
    };
    spec.target = ObservationTarget::Path {
        positions: heights.iter().map(at).collect(),
    };
    ObservationRequest::Field(spec)
}

/// In the plate, on the wall, in the coolant's cell at the wall and in one away from it.
const ACROSS: [f64; 4] = [PLATE - 0.01, PLATE, PLATE + 0.01, PLATE + 0.15];

#[test]
fn a_path_across_a_resistive_wall_reads_each_point_as_it_reads_alone() {
    let solved = solve(case([3, 10, 2], resistive()));
    let [plate, wall, coolant, away] = ACROSS;
    let [first, second] = [&solved.fields[0], &solved.fields[1]];
    for heights in [
        &[plate, wall, coolant][..],
        &[plate, coolant, wall],
        &[wall, plate, coolant],
        &[wall, coolant, plate],
        &[coolant, plate, wall],
        &[coolant, wall, plate],
        &[wall, coolant],
        &[coolant, wall],
        &[plate, coolant],
        &[coolant, plate],
        &[away, coolant, wall, plate],
        &[coolant, plate, coolant, wall, coolant, coolant],
    ] {
        let result = solved.assert_path_reads_its_points(heights);
        // The result names the first side, wherever the path starts.
        assert_eq!(
            result.source_field_id.as_deref(),
            Some(first.definition().field_id())
        );
        let evidence = &result.partition_evidence;
        assert_eq!(evidence.source_field, first.identity());
        assert_eq!(evidence.second_source_field, Some(second.identity()));
    }
    // The coolant's point is a jump away from what the plate's values would give there.
    let result = solved.assert_path_reads_its_points(&[plate, wall, coolant]);
    let values = result.field.as_host_f64().unwrap();
    for (value, exact) in values.iter().zip([
        exact(plate, RESISTANCE),
        exact(PLATE - 1e-15, RESISTANCE),
        exact(coolant, 0.0),
    ]) {
        assert!((value - exact).abs() < 1e-7 * exact, "{value} vs {exact}");
    }
}

#[test]
fn a_path_with_one_side_is_planned_and_stored_without_a_second_field() {
    let solved = solve(case([3, 10, 2], resistive()));
    let perfect = solve(case([3, 10, 2], ThermalInterfaceTransfer::Perfect));
    let [plate, wall, coolant, away] = ACROSS;
    for (solved, heights) in [
        (&solved, &[plate, PLATE / 4.0][..]),
        (&solved, &[plate, wall]),
        (&solved, &[wall]),
        (&solved, &[wall, away]),
        (&solved, &[coolant, 0.75]),
        (&perfect, &[plate, wall, coolant]),
    ] {
        let step = solved.step(vec![path("path", heights)]);
        let plan = serde_json::to_string(&solved.plan(&step)).unwrap();
        assert!(plan.contains("\"source_field_definition_identity\""));
        assert!(!plan.contains("second_source"), "{heights:?}");
        let result = solved.assert_path_reads_its_points(heights);
        assert!(result.partition_evidence.second_source_field.is_none());
        assert!(!serde_json::to_string(&result)
            .unwrap()
            .contains("second_source"));
    }
}

#[test]
fn a_path_across_a_wall_is_split_where_the_side_changes_and_joined_in_order() {
    let solved = solve(case([3, 10, 2], resistive()));
    let projection = &solved.prepared.projection;
    let [plate, wall, coolant, _] = ACROSS;
    let heights = [
        coolant, coolant, plate, wall, plate, plate, plate, coolant, plate,
    ];
    let step = solved.step(vec![path("path", &heights)]);
    let plan = solved.plan(&step);
    let observation = &plan.observations[0];
    let topology = ObservationTopology::from_projection(projection).unwrap();
    let topology = topology.with_projection_faces().unwrap();
    let fields = solved.fields.iter().collect::<Vec<_>>();
    let mut serial = None;
    for (parts, sizes) in [
        (1, &[2, 5, 1, 1][..]),
        (4, &[2, 5, 1, 1]),
        (5, &[2, 2, 3, 1, 1]),
        (7, &[1, 1, 2, 1, 2, 1, 1]),
        (64, &[1; 9]),
    ] {
        let policy =
            ObservationExecutionPolicy::canonical(std::num::NonZeroU32::new(parts).unwrap());
        let id = &observation.spec.observation_id;
        let partitions = ObservationPartitionPlan::derive(&plan, id, policy).unwrap();
        partitions.validate_for(&plan).unwrap();
        let mut next = 0;
        for (partition, &size) in partitions.partitions.iter().zip(sizes) {
            let ObservationPartitionTarget::Points {
                sample_ordinals, ..
            } = &partition.target
            else {
                panic!("a path is split by point")
            };
            assert!(sample_ordinals.iter().copied().eq(next..next + size));
            next += size;
            let second = heights[sample_ordinals[0]] == coolant;
            assert_eq!(
                observation.partition_source_definition(&partition.target),
                solved.fields[usize::from(second)].definition().identity()
            );
            assert!(sample_ordinals
                .iter()
                .all(|&point| (heights[point] == coolant) == second));
        }
        assert_eq!(partitions.partitions.len(), sizes.len());
        assert_eq!(next, heights.len());
        let result =
            evaluate_partitioned_observation(&plan, observation, &fields, &topology, policy, None)
                .unwrap();
        let bytes = serde_json::to_vec(&result.partition_evidence).unwrap();
        assert_eq!(
            serde_json::from_slice::<crate::results::observation::ObservationPartitionEvidence>(
                &bytes
            )
            .unwrap(),
            result.partition_evidence
        );
        let values = result.field.as_host_f64().unwrap().to_vec();
        assert_eq!(serial.get_or_insert_with(|| values.clone()), &values);
    }
    assert!(evaluate_partitioned_observation(
        &plan,
        observation,
        &fields[..1],
        &topology,
        ObservationExecutionPolicy::serial(),
        None
    )
    .is_err());
}

#[test]
fn a_saved_plan_that_read_a_path_from_one_side_stays_valid_and_no_other_does() {
    let solved = solve(case([3, 10, 2], resistive()));
    let step = solved.step(vec![path("path", &ACROSS)]);
    let plan = solved.plan(&step);
    let verify = |plan: &ResolvedObservationPlan| {
        verify_observation_plan(
            &step,
            &solved.prepared.projection,
            &solved.definitions,
            plan,
        )
    };
    let changed = |change: &dyn Fn(&mut crate::results::observation::ResolvedObservation)| {
        let mut contents = plan.clone().into_contents();
        change(&mut contents.observations[0]);
        contents.identity = contents.derive_identity().unwrap();
        ResolvedObservationPlan::try_from(contents)
    };
    verify(&plan).unwrap();
    let one_side = changed(&|observation| observation.second_source = None).unwrap();
    assert_ne!(one_side.identity, plan.identity);
    verify(&one_side).unwrap();
    let second = plan.observations[0].second_source.clone().unwrap();
    // The one side a saved plan may name is the first.
    let other_side = changed(&|observation| {
        observation.source_field_definition_identity = second.field_definition_identity;
        observation.second_source = None;
    });
    assert!(verify(&other_side.unwrap()).is_err());
    let entities = |entities: &[usize]| {
        let entities = entities.to_vec();
        changed(&move |observation| {
            observation.second_source.as_mut().unwrap().entities = entities.clone()
        })
    };
    assert_eq!(second.entities, [2, 3]);
    assert!(verify(&entities(&[1, 2]).unwrap()).is_err());
    for malformed in [&[][..], &[3, 2], &[2, 2], &[2, 4], &[0, 1, 2, 3]] {
        assert!(entities(malformed).is_err(), "{malformed:?}");
    }
}

#[test]
fn a_path_across_two_resistive_walls_reads_the_solid_or_the_fluid_of_each() {
    // A second plate closes the channel from above.
    let ceiling = 0.8;
    let mut c = case([3, 10, 2], resistive());
    c.mesh = layered_box_mesh(
        [3, 10, 2],
        [2.0, HEIGHT, 0.5],
        &[
            (PLATE, "plate"),
            (ceiling, "channel"),
            (HEIGHT + 1.0, "cover"),
        ],
    );
    let mut cover = c.model.material_assignments[0].clone();
    cover.target = PropertyRegionTarget::solid(fixture_solid("cover"));
    c.model.material_assignments.push(cover);
    c.model.boundaries[0].target = boundary(&c.mesh, "plate_y_min");
    let joint = |name: &str| AnalysisInterface {
        interface_id: name.into(),
        primary: boundary(&c.mesh, name),
        secondary: boundary(&c.mesh, name),
        kind: AnalysisInterfaceKind::ConjugateHeatTransfer(ConjugateHeatTransferInterfaceModel {
            transfer: resistive(),
        }),
    };
    c.model.interfaces = vec![
        joint("interface_channel_plate"),
        joint("interface_channel_cover"),
    ];
    prescribe(&mut c, "cover_y_max", TOP);
    let solved = solve_prescribed(c);
    let up = [
        PLATE - 0.01,
        PLATE,
        PLATE + 0.01,
        0.5,
        ceiling - 0.01,
        ceiling,
        ceiling + 0.01,
    ];
    let mut down = up;
    down.reverse();
    let result = solved.assert_path_reads_its_points(&up);
    solved.assert_path_reads_its_points(&down);
    let values = result.field.as_host_f64().unwrap();
    // Each wall drops by the flux times its resistance, beside slopes far smaller in the solids.
    let drop = FLUX * RESISTANCE;
    let slope = |a: usize, b: usize| (values[a] - values[b]) / (up[b] - up[a]);
    let in_channel = slope(2, 3);
    assert!((slope(3, 4) - in_channel).abs() < 1e-5 * in_channel);
    let at_plate = values[1] - (values[2] + 0.01 * in_channel);
    let at_cover = (values[4] - 0.01 * in_channel) - values[5];
    for jump in [at_plate, at_cover] {
        assert!((jump - drop).abs() < 1e-4, "{jump} K, exact {drop} K");
    }
}

#[test]
fn a_mean_over_the_solid_and_the_fluid_reads_each_element_in_its_own_body() {
    let solved = solve(case([3, 10, 2], resistive()));
    let plate = exact(PLATE / 2.0, RESISTANCE);
    let fluid = exact((PLATE + HEIGHT) / 2.0, 0.0);
    let mean = (plate * PLATE + fluid * (HEIGHT - PLATE)) / HEIGHT;
    solved.assert_outputs(&[("overall", whole_model(), SpatialReduction::Average, mean)]);
    let request = temperature("overall", whole_model(), Some(SpatialReduction::Average));
    let results = solved.outputs(vec![request]).unwrap();
    let evidence = &results[0].partition_evidence;
    assert_eq!(evidence.source_field, solved.fields[0].identity());
    assert_eq!(
        evidence.second_source_field,
        Some(solved.fields[1].identity())
    );
    assert_eq!(evidence.contributions.len(), 2);
}

#[test]
fn a_mean_over_the_wall_and_another_face_reads_each_face_in_its_own_body() {
    let solved = solve(case([3, 10, 2], resistive()));
    let both = |names: [&str; 2]| {
        let faces = names.map(|name| boundary(&solved.case.mesh, name));
        let mut target = faces[0].clone();
        target.cardinality = TargetCardinality::OneOrMore;
        target
            .bind_resolved_entities(
                faces
                    .iter()
                    .flat_map(|face| face.resolved_entities().iter().cloned())
                    .collect::<std::collections::BTreeSet<_>>()
                    .into_iter()
                    .collect(),
            )
            .unwrap();
        region(target)
    };
    let wall = exact(PLATE - 1e-15, RESISTANCE);
    // The channel is 2 m long, 0.5 m wide and 0.8 m high; its outlet reads the coolant.
    let (wall_area, outlet_area, end_area) = (1.0, 0.5 * (HEIGHT - PLATE), 0.5 * PLATE);
    let outlet = exact((PLATE + HEIGHT) / 2.0, 0.0);
    let end = exact(PLATE / 2.0, RESISTANCE);
    let mean = |other: f64, area: f64| (wall * wall_area + other * area) / (wall_area + area);
    solved.assert_outputs(&[
        (
            "wall_and_outlet",
            both(["channel_x_max", "interface_channel_plate"]),
            SpatialReduction::Average,
            mean(outlet, outlet_area),
        ),
        (
            "wall_and_plate_end",
            both(["plate_x_max", "interface_channel_plate"]),
            SpatialReduction::Average,
            mean(end, end_area),
        ),
    ]);
}

#[test]
fn only_outputs_with_a_point_on_the_wall_name_both_bodies() {
    let mut solved = solve(case([3, 10, 2], resistive()));
    let position = |y: f64| Position::new([1.03, y, 0.21]);
    let point = |y: f64| ObservationTarget::Point {
        position: position(y),
    };
    let path = |heights: &[f64]| ObservationTarget::Path {
        positions: heights.iter().copied().map(position).collect(),
    };
    solved.case.model.sequence.steps[0].observations = [
        ("on", point(PLATE)),
        ("above", point(PLATE + 0.01)),
        ("below", point(PLATE - 0.01)),
        ("through", path(&[PLATE + 0.01, PLATE, PLATE - 0.01])),
        ("beside", path(&[PLATE + 0.01, PLATE - 0.01])),
    ]
    .map(|(id, target)| {
        // A path is read like the points on it.
        let ObservationRequest::Field(mut spec) = temperature(id, point(PLATE), None) else {
            unreachable!()
        };
        spec.target = target;
        ObservationRequest::Field(spec)
    })
    .to_vec();
    let points =
        joint_point_outputs(&solved.case.model, &solved.case.mesh, &solved.fields).unwrap();
    let named = points.keys().map(|id| id.0.as_str()).collect::<Vec<_>>();
    assert_eq!(named, ["on", "through"]);
    for point in points.values() {
        assert_eq!((point.shown.len(), point.other.len()), (1, 1));
        assert_ne!(point.shown, point.other);
        // The names are those of the statement about the wall: the solid is shown.
        let statement = solved.statements().remove(0);
        assert!(statement.contains(&format!("give the temperature of `{}`", point.shown[0])));
    }
}

#[test]
fn the_wall_shear_stress_is_read_over_a_resistive_wall() {
    let solved = solve(case([3, 10, 2], resistive()));
    let ObservationRequest::Reduction(mut spec) = temperature(
        "shear",
        solved.face("interface_channel_plate"),
        Some(SpatialReduction::Maximum),
    ) else {
        unreachable!()
    };
    spec.quantity = ObservationQuantity::WallShearStress;
    spec.output_location = FieldLocation::Face;
    let mut step = solved.case.model.sequence.steps[0].clone();
    step.observations = vec![ObservationRequest::Reduction(spec)];
    let plan = resolve_observation_plan(
        &step,
        &solved.prepared.projection,
        &solved.definitions,
        Default::default(),
    );
    assert!(!matches!(plan, Err(ObservationError::JointSide(_))));
}

#[test]
fn perfect_contact_publishes_one_temperature_and_says_nothing() {
    let solved = solve(case([3, 10, 2], ThermalInterfaceTransfer::Perfect));
    assert_eq!(solved.definitions.len(), 7);
    assert!(solved.statements().is_empty());
    let mean = temperature("overall", whole_model(), Some(SpatialReduction::Average));
    assert_eq!(solved.outputs(vec![mean]).unwrap().len(), 1);
}

#[test]
fn a_joint_between_two_solids_of_a_conjugate_study_reads_the_body_the_run_names() {
    use SpatialReduction::{Average, Maximum};
    // The lower half of the plate is a body of its own, joined through the resistance.
    let split = PLATE / 2.0;
    let mut c = case([3, 10, 2], ThermalInterfaceTransfer::Perfect);
    c.mesh = layered_box_mesh(
        [3, 10, 2],
        [2.0, HEIGHT, 0.5],
        &[(split, "base"), (PLATE, "plate"), (HEIGHT + 1.0, "channel")],
    );
    let mut base = c.model.material_assignments[0].clone();
    base.target = PropertyRegionTarget::solid(fixture_solid("base"));
    c.model.material_assignments.push(base);
    c.model.boundaries[0].target = boundary(&c.mesh, "base_y_min");
    let joint = |name: &str, transfer| AnalysisInterface {
        interface_id: name.into(),
        primary: boundary(&c.mesh, name),
        secondary: boundary(&c.mesh, name),
        kind: AnalysisInterfaceKind::ConjugateHeatTransfer(ConjugateHeatTransferInterfaceModel {
            transfer,
        }),
    };
    c.model.interfaces = vec![
        joint("interface_channel_plate", ThermalInterfaceTransfer::Perfect),
        joint("interface_base_plate", resistive()),
    ];
    let solved = solve(c);
    let plate_side = exact(split, 0.0);
    let base_side = plate_side + FLUX * RESISTANCE;
    solved.assert_outputs(&[
        (
            "joint",
            solved.face("interface_base_plate"),
            Average,
            base_side,
        ),
        ("plate_peak", solved.solid("plate"), Maximum, plate_side),
        (
            "outlet_peak",
            solved.face("channel_x_max"),
            Maximum,
            exact(PLATE, 0.0),
        ),
    ]);
    let [statement] = &solved.statements()[..] else {
        panic!("one pair of bodies");
    };
    let [base, plate] = solved.names(["base", "plate"]);
    assert_eq!(
        statement,
        &format!(
            "At joints with a thermal resistance, temperature outputs give the temperature of \
             `{base}`. The temperature of `{plate}` there differs by up to 10.0 K. For the \
             temperature of `{plate}` at the joint, use `interpolate` with a point just inside \
             `{plate}`."
        )
    );
    // Within the plate, and within the base at the resistance's drop above it.
    let step = |y| FLUX * RESISTANCE + exact(y, 0.0);
    solved.assert_points(&[
        ("in_plate", split + 1e-6, exact(split + 1e-6, 0.0)),
        ("mid_plate_cell", split + 0.04, exact(split + 0.04, 0.0)),
        ("at_joint", split, base_side),
        ("in_base", split - 1e-6, step(split - 1e-6)),
        ("mid_base_cell", split - 0.04, step(split - 0.04)),
    ]);
}
