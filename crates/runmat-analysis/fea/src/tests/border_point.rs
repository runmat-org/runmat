//! Point outputs of stress on the border of bonded parts name the part they were read from.
//!
//! A box of layers along y is stretched along x by prescribed end displacements. All layers take
//! the same strain, so the axial stress of a layer is its Young's modulus times that strain. With
//! a Poisson ratio of zero linear elements hold this exactly on every mesh.
use super::*;
use crate::{diagnostics::FeaDiagnostic, results::observation::POINT_ON_PART_BORDER_CODE};
use runmat_analysis_core::*;
use runmat_meshing_core::fixtures::{
    fixture_boundary_selection, fixture_entity, fixture_solid, layered_box_mesh,
};

const SIZE_M: [f64; 3] = [0.02, 0.02, 0.02];
const BORDER_M: f64 = 0.01;
const STRAIN: f64 = 1.0e-3;
const STEEL_PA: f64 = 200.0e9;
const COPPER_PA: f64 = 110.0e9;
const PULL: &str = "pull";

/// One body: its upper bound along y, its name, the name the study gives it, and its material.
#[derive(Clone, Copy)]
struct Body {
    top_m: f64,
    name: &'static str,
    material: &'static str,
    youngs_modulus_pa: f64,
}

const STEEL: Body = Body {
    top_m: BORDER_M,
    name: "steel",
    material: "steel",
    youngs_modulus_pa: STEEL_PA,
};
const COPPER: Body = Body {
    top_m: 1.0,
    name: "copper",
    material: "copper",
    youngs_modulus_pa: COPPER_PA,
};

fn mesh_of(bodies: &[Body], cells: [usize; 3]) -> SolverMeshArtifact {
    let layers: Vec<_> = bodies.iter().map(|body| (body.top_m, body.name)).collect();
    layered_box_mesh(cells, SIZE_M, &layers)
}

fn faces(mesh: &SolverMeshArtifact, names: &[String]) -> RegionTarget {
    let selected: Vec<_> = names
        .iter()
        .map(|name| RegionTarget::boundary(fixture_boundary_selection(name)))
        .collect();
    let entities: Vec<_> = mesh
        .topology
        .boundary_faces
        .iter()
        .flat_map(|face| face.provenance.iter())
        .filter(|entity| {
            selected
                .iter()
                .any(|target| target.matches_persistent_entity(entity))
        })
        .cloned()
        .collect();
    let mut target = selected[0].clone();
    target.bind_resolved_entities(entities).unwrap();
    target
}

fn held(
    id: &str,
    target: RegionTarget,
    dof: StructuralTranslationDof,
    value: PrescribedValue<Displacement>,
) -> AnalysisConstraint {
    AnalysisConstraint::Structural(StructuralConstraint {
        constraint_id: id.into(),
        frame: CoordinateFrame::Global,
        kind: StructuralConstraintKind::Prescribed(PrescribedStructuralDofs {
            target,
            translations: vec![TranslationDofValue { dof, value }],
            rotations: Vec::new(),
        }),
    })
}

fn stretched(mesh: &SolverMeshArtifact, bodies: &[Body], poisson_ratio: f64) -> AnalysisModel {
    let mut model = fixture_model(FixtureId::CantileverLinearStatic);
    model.thermal = None;
    model.thermo_mechanical = None;
    model.electro_thermal = None;
    model.electromagnetic = None;
    model.excitations.clear();
    model.excitation_cases.clear();
    model.boundaries.clear();
    model.initial_conditions.clear();
    model.connectors.clear();
    model.response_spectra.clear();
    model.random_excitations.clear();
    model.frame = CoordinateFrame::Global;
    model.sequence.steps = vec![ProcedureStep::structural_static("pull")];
    let template = model.materials[0].clone();
    model.materials.clear();
    let assignment = model.material_assignments[0].clone();
    model.material_assignments.clear();
    for body in bodies {
        if !model
            .materials
            .iter()
            .any(|material| material.material_id == body.material)
        {
            let mut material = template.clone();
            material.material_id = body.material.into();
            material.name = body.material.into();
            material.elasticity = Some(MaterialElasticityModel::IsotropicLinear(
                MaterialMechanicalModel {
                    youngs_modulus_pa: runmat_types::physical::Quantity::new(
                        body.youngs_modulus_pa,
                    ),
                    poisson_ratio: runmat_types::physical::Quantity::new(poisson_ratio),
                },
            ));
            model.materials.push(material);
        }
        let mut assignment = assignment.clone();
        assignment.target = PropertyRegionTarget::solid(fixture_solid(body.name));
        assignment.expected_material_id = body.material.into();
        assignment.assigned_material_id = body.material.into();
        model.material_assignments.push(assignment);
    }
    let sides = |side: &str| {
        let names: Vec<_> = bodies
            .iter()
            .map(|body| format!("{}_{side}", body.name))
            .collect();
        faces(mesh, &names)
    };
    let zero = || PrescribedValue::Constant(Displacement::new(0.0));
    model.constraints = vec![
        held("x0", sides("x_min"), StructuralTranslationDof::Ux, zero()),
        held(
            PULL,
            sides("x_max"),
            StructuralTranslationDof::Ux,
            PrescribedValue::Constant(Displacement::new(STRAIN * SIZE_M[0])),
        ),
        held(
            "y0",
            faces(mesh, &[format!("{}_y_min", bodies[0].name)]),
            StructuralTranslationDof::Uy,
            zero(),
        ),
        held("z0", sides("z_min"), StructuralTranslationDof::Uz, zero()),
    ];
    model
}

fn output(
    id: &str,
    component: ObservationComponent,
    at: [f64; 3],
    sampling: SamplingPolicy,
    series: SeriesReduction,
) -> ObservationRequest {
    let quantity = match component {
        ObservationComponent::All => ObservationQuantity::VonMisesStress,
        _ => ObservationQuantity::Stress,
    };
    let ObservationRequest::History(mut spec) =
        history_observation(id, quantity, sampling, FieldLocation::Element)
    else {
        unreachable!()
    };
    spec.component = component;
    spec.target = ObservationTarget::Point {
        position: Position::new(at),
    };
    spec.cost = ObservationCostPolicy::Automatic;
    if series == SeriesReduction::None {
        return match &spec.sampling {
            SamplingPolicy::Final => ObservationRequest::Probe(spec),
            _ => ObservationRequest::History(spec),
        };
    }
    spec.reduction = Some(ReductionPolicy {
        spatial: SpatialReduction::None,
        series,
        extrema_ties: ExtremaTiePolicy::FirstCanonical,
    });
    ObservationRequest::History(spec)
}

fn von_mises(id: &str, at: [f64; 3]) -> ObservationRequest {
    output(
        id,
        ObservationComponent::VonMises,
        at,
        SamplingPolicy::Final,
        SeriesReduction::None,
    )
}

fn border_warnings(diagnostics: &[FeaDiagnostic]) -> Vec<&str> {
    diagnostics
        .iter()
        .filter(|diagnostic| diagnostic.code == POINT_ON_PART_BORDER_CODE)
        .inspect(|diagnostic| {
            assert_eq!(
                diagnostic.severity,
                crate::diagnostics::FeaDiagnosticSeverity::Warning
            )
        })
        .map(|diagnostic| diagnostic.message.as_str())
        .collect()
}

fn solve(model: &AnalysisModel, mesh: &SolverMeshArtifact) -> FeaRunResult {
    crate::run_linear_static_with_options(
        model,
        ComputeBackend::Cpu,
        LinearStaticSolveOptions {
            solver_mesh: Some(mesh.clone()),
            require_solver_mesh_for_solid: true,
            ..baseline_linear_static_options()
        },
    )
    .unwrap()
}

fn read(run: &FeaRunResult, id: &str) -> f64 {
    run.observations
        .iter()
        .find(|observation| observation.observation_id.0 == id)
        .unwrap()
        .field
        .as_host_f64()
        .unwrap()[0]
}

fn sentence(output: &str, read: &str, others: &str) -> String {
    format!(
        "Output `{output}` is on the border between parts. Its value comes from {read}; {others} \
         there. For the value of one part, use a point just inside it."
    )
}

#[test]
fn a_border_point_names_the_part_its_stress_was_read_from() {
    let bodies = [STEEL, COPPER];
    let mut read_parts = std::collections::BTreeSet::new();
    for cells in [2, 4, 6] {
        let mesh = mesh_of(&bodies, [cells; 3]);
        let mut model = stretched(&mesh, &bodies, 0.0);
        // Mesh nodes and points inside shared faces and edges alike.
        let points = [
            [0.01, BORDER_M, 0.01],
            [0.005, BORDER_M, 0.01],
            [0.0123, BORDER_M, 0.0071],
            [0.0171, BORDER_M, 0.0123],
        ];
        let ids = ["p0", "p1", "p2", "p3"];
        model.sequence.steps[0].observations = ids
            .iter()
            .zip(points)
            .map(|(id, at)| von_mises(id, at))
            .collect();
        let run = solve(&model, &mesh);
        let expected: Vec<_> = ids
            .iter()
            .map(|id| {
                let value = read(&run, id);
                let steel = (value - STEEL_PA * STRAIN).abs() < 1.0;
                assert!(steel || (value - COPPER_PA * STRAIN).abs() < 1.0, "{value}");
                let (part, other) = if steel {
                    ("steel", "copper")
                } else {
                    ("copper", "steel")
                };
                read_parts.insert(part);
                sentence(
                    id,
                    &format!("`{part}`"),
                    &format!("`{other}` has another value"),
                )
            })
            .collect();
        assert_eq!(border_warnings(&run.diagnostics), expected);
    }
    assert_eq!(read_parts.len(), 2, "each part must be read on some mesh");
}

#[test]
fn points_of_one_part_and_parts_with_one_value_give_no_warning() {
    let bodies = [STEEL, COPPER];
    let mesh = mesh_of(&bodies, [4; 3]);
    let mut model = stretched(&mesh, &bodies, 0.0);
    model.sequence.steps[0].observations = vec![
        von_mises("inside_steel", [0.0101, 0.0099, 0.0103]),
        von_mises("inside_copper", [0.0101, 0.0101, 0.0103]),
        von_mises("steel_node", [0.01, 0.005, 0.01]),
        von_mises("outer_face", [0.02, 0.005, 0.01]),
    ];
    let run = solve(&model, &mesh);
    assert_eq!(border_warnings(&run.diagnostics), Vec::<&str>::new());
    assert!((read(&run, "inside_steel") - STEEL_PA * STRAIN).abs() < 1.0);
    assert!((read(&run, "inside_copper") - COPPER_PA * STRAIN).abs() < 1.0);

    let same = [
        STEEL,
        Body {
            material: "steel",
            youngs_modulus_pa: STEEL_PA,
            ..COPPER
        },
    ];
    let mut model = stretched(&mesh, &same, 0.0);
    model.sequence.steps[0].observations = vec![von_mises("border", [0.01, BORDER_M, 0.01])];
    let run = solve(&model, &mesh);
    assert_eq!(border_warnings(&run.diagnostics), Vec::<&str>::new());
}

#[test]
fn the_warning_changes_no_value_of_the_run() {
    let bodies = [STEEL, COPPER];
    let mesh = mesh_of(&bodies, [4; 3]);
    let mut model = stretched(&mesh, &bodies, 0.0);
    let plain = solve(&model, &mesh);
    model.sequence.steps[0].observations = vec![von_mises("border", [0.01, BORDER_M, 0.01])];
    let mut run = solve(&model, &mesh);
    assert_eq!(border_warnings(&run.diagnostics).len(), 1);
    // A run with outputs keeps other fields than one without; those of both are the same.
    let shared: Vec<_> = run
        .fields
        .iter()
        .filter_map(|field| Some((field, plain.field(&field.field_id)?)))
        .collect();
    assert!(shared.len() > 3, "{}", shared.len());
    for (field, same) in shared {
        assert_eq!(
            field.as_host_f64(),
            same.as_host_f64(),
            "{}",
            field.field_id
        );
    }
    run.diagnostics
        .retain(|diagnostic| diagnostic.code != POINT_ON_PART_BORDER_CODE);
    let named = |run: &FeaRunResult| {
        run.diagnostics
            .iter()
            .map(|diagnostic| (diagnostic.code.clone(), diagnostic.severity.clone()))
            .collect::<Vec<_>>()
    };
    assert_eq!(named(&run), named(&plain));
}

/// The upper layer split along x into two bodies, so three parts meet on the edge `x = 10 mm`,
/// `y = 10 mm`.
fn three_part_mesh(bodies: &[Body; 3]) -> SolverMeshArtifact {
    let mut mesh = mesh_of(&bodies[..2], [4; 3]);
    let coordinates: Vec<_> = mesh
        .topology
        .nodes
        .iter()
        .map(|node| node.coordinates_m.canonical_value())
        .collect();
    let region = fixture_entity(PersistentEntityKind::Region, bodies[2].name);
    let solid = fixture_entity(PersistentEntityKind::Solid, bodies[2].name);
    let mut moved = Vec::new();
    for element in &mut mesh.topology.volume_elements {
        let centroid = |axis: usize| {
            element
                .node_ids
                .iter()
                .map(|node| coordinates[*node as usize - 1][axis])
                .sum::<f64>()
                / element.node_ids.len() as f64
        };
        if centroid(0) > 0.01 && centroid(1) > BORDER_M {
            element.region_id = region.clone();
            element.provenance = vec![solid.clone()];
            moved.push(element.element_id);
        }
    }
    for entry in &mut mesh.topology.regions {
        entry.element_ids.retain(|element| !moved.contains(element));
    }
    mesh.topology.regions.push(runmat_meshing_core::MeshRegion {
        region_id: region,
        element_ids: moved,
    });
    mesh.topology
        .regions
        .sort_by(|left, right| left.region_id.cmp(&right.region_id));
    mesh.seal_canonical_digest().unwrap();
    mesh
}

const EPOXY: Body = Body {
    top_m: 1.0,
    name: "epoxy",
    material: "epoxy",
    youngs_modulus_pa: 4.0e9,
};

#[test]
fn an_edge_of_three_parts_names_every_other_part() {
    let bodies = [STEEL, COPPER, EPOXY];
    let mesh = three_part_mesh(&bodies);
    let mut model = stretched(&mesh, &bodies[..2], 0.0);
    let mut epoxy = model.materials[1].clone();
    epoxy.material_id = "epoxy".into();
    epoxy.name = "epoxy".into();
    if let Some(MaterialElasticityModel::IsotropicLinear(elastic)) = &mut epoxy.elasticity {
        elastic.youngs_modulus_pa = runmat_types::physical::Quantity::new(EPOXY.youngs_modulus_pa);
    }
    model.materials.push(epoxy);
    let mut assignment = model.material_assignments[1].clone();
    assignment.target = PropertyRegionTarget::solid(fixture_solid("epoxy"));
    assignment.expected_material_id = "epoxy".into();
    assignment.assigned_material_id = "epoxy".into();
    model.material_assignments.push(assignment);
    model.sequence.steps[0].observations = vec![
        von_mises("edge", [0.01, BORDER_M, 0.01]),
        von_mises("face", [0.0171, BORDER_M, 0.0123]),
    ];
    let run = solve(&model, &mesh);
    let warnings = border_warnings(&run.diagnostics);
    assert_eq!(warnings.len(), 2, "{warnings:?}");
    assert!(
        [
            ("steel", "`copper` and `epoxy`"),
            ("copper", "`epoxy` and `steel`"),
            ("epoxy", "`copper` and `steel`"),
        ]
        .iter()
        .any(|(part, others)| warnings[0]
            == sentence(
                "edge",
                &format!("`{part}`"),
                &format!("{others} have other values")
            )),
        "{warnings:?}"
    );
    assert!(warnings[1].contains("has another value"), "{warnings:?}");
}

/// One face pull that rises to its peak, is back at zero after 0.6 ms and stays there. The step
/// ends at 1 ms, when damping has taken the motion out of the box.
fn pulsed(mesh: &SolverMeshArtifact, bodies: &[Body]) -> AnalysisModel {
    let mut model = stretched(mesh, bodies, 0.0);
    model.constraints.retain(|constraint| {
        !matches!(constraint, AnalysisConstraint::Structural(held) if held.constraint_id == PULL)
    });
    for material in &mut model.materials {
        material.damping = Some(MechanicalDampingModel::Rayleigh {
            mass_coefficient: RayleighMassCoefficient::new(0.0),
            stiffness_coefficient: RayleighStiffnessCoefficient::new(2.0e-6),
        });
    }
    let ends: Vec<_> = bodies
        .iter()
        .map(|body| format!("{}_x_max", body.name))
        .collect();
    replace_fixture_excitations(
        &mut model,
        vec![FixtureExcitation {
            id: "pulse".into(),
            region_id: ends[0].clone(),
            kind: FixtureExcitationKind::Traction([1.0e8, 0.0, 0.0]),
        }],
    );
    let [ExcitationAction::Traction(action)] = model.excitations.as_mut_slice() else {
        panic!("the box takes one traction");
    };
    action.target = ExcitationTarget::Region(faces(mesh, &ends));
    let knot = |time: f64, share: f64| {
        SignalKnot::continuous(
            time,
            SignalOrdinate::Real(SignalValue::Vector3(
                [1.0e8 * share, 0.0, 0.0].map(Traction::new),
            )),
        )
    };
    let Some(PhysicalSignal::Traction(signal)) = model.signals.last_mut() else {
        panic!("the traction has its own signal");
    };
    signal.representation = SignalRepresentation::Tabulated(TabulatedSignal {
        domain: TabulatedSignalDomain::TimeSeconds,
        knots: vec![knot(0.0, 0.0), knot(3.0e-4, 1.0), knot(6.0e-4, 0.0)],
        interpolation: SignalInterpolation::Linear,
        extrapolation: SignalExtrapolation::HoldEndpoint,
    });
    signal.evidence.sample_count = 3;
    let mut step = ProcedureStep::structural_transient("pull");
    step.independent_domain = IndependentDomain::TimeSeconds {
        origin: 0.0,
        start: 0.0,
        end: 1.0e-3,
        interval_count: 200,
    };
    model.sequence.steps = vec![step];
    model
}

fn clamp_left_end(model: &mut AnalysisModel, mesh: &SolverMeshArtifact) {
    let AnalysisConstraint::Structural(end) = &mut model.constraints[0] else {
        unreachable!()
    };
    end.kind = StructuralConstraintKind::Fixed {
        target: faces(mesh, &["steel_x_min".into(), "copper_x_min".into()]),
    };
}

/// Near a clamped end the elements of one part disagree at a node, so the element read is
/// often not the one closest to the other part. The text names the part of the element read.
#[test]
fn the_part_named_is_that_of_the_element_read_not_of_the_closest_one() {
    let bodies = [STEEL, COPPER];
    let mesh = mesh_of(&bodies, [4; 3]);
    let mut model = stretched(&mesh, &bodies, 0.3);
    clamp_left_end(&mut model, &mesh);
    model.constraints.truncate(2);
    let elements = &mesh.topology.volume_elements;
    let nodes: Vec<_> = mesh
        .topology
        .nodes
        .iter()
        .filter(|node| (node.coordinates_m.canonical_value()[1] - BORDER_M).abs() < 1.0e-9)
        .collect();
    model.sequence.steps[0].observations = nodes
        .iter()
        .map(|node| {
            von_mises(
                &format!("n{}", node.node_id),
                node.coordinates_m.canonical_value(),
            )
        })
        .collect();
    let run = solve(&model, &mesh);
    let warnings = border_warnings(&run.diagnostics);
    let stress = host_field(&run, FEA_FIELD_STRUCTURAL_VON_MISES);
    let mut read_is_not_closest = 0;
    for node in nodes {
        let id = format!("n{}", node.node_id);
        let touching: Vec<_> = (0..elements.len())
            .filter(|element| elements[*element].node_ids.contains(&node.node_id))
            .collect();
        let read_element = *touching
            .iter()
            .min_by_key(|element| elements[**element].stable_identity)
            .unwrap();
        let value = read(&run, &id);
        assert!((value - stress[read_element]).abs() <= 1.0e-9 * value);
        let part = &elements[read_element].region_id;
        let distance = |element: usize| {
            touching
                .iter()
                .filter(|other| &elements[**other].region_id != part)
                .map(|other| (stress[element] - stress[*other]).abs())
                .fold(f64::INFINITY, f64::min)
        };
        let closest = touching
            .iter()
            .filter(|element| &elements[**element].region_id == part)
            .map(|element| distance(*element))
            .fold(f64::INFINITY, f64::min);
        read_is_not_closest += usize::from(distance(read_element) > 1.001 * closest);
        let other = if part.source_topology_id == "steel" {
            "copper"
        } else {
            "steel"
        };
        let expected = sentence(
            &id,
            &format!("`{}`", part.source_topology_id),
            &format!("`{other}` has another value"),
        );
        assert!(warnings.contains(&expected.as_str()), "{expected}");
    }
    assert!(read_is_not_closest > 0);
}

#[test]
fn a_pulse_that_ends_at_zero_warns_for_the_moment_that_was_judged() {
    let bodies = [STEEL, COPPER];
    let mesh = mesh_of(&bodies, [2; 3]);
    let mut model = pulsed(&mesh, &bodies);
    let at = [0.01, BORDER_M, 0.01];
    let every = || SamplingPolicy::EveryAcceptedIncrement;
    let von_mises = ObservationComponent::VonMises;
    model.sequence.steps[0].observations = vec![
        output("largest", von_mises, at, every(), SeriesReduction::Maximum),
        output("smallest", von_mises, at, every(), SeriesReduction::Minimum),
        output("range", von_mises, at, every(), SeriesReduction::Envelope),
        output("samples", von_mises, at, every(), SeriesReduction::None),
        output(
            "last",
            von_mises,
            at,
            SamplingPolicy::Final,
            SeriesReduction::None,
        ),
    ];
    let result = crate::run_transient_with_options(
        &model,
        ComputeBackend::Cpu,
        TransientSolveOptions {
            time_step_policy: StructuralTimeStepPolicy::Fixed {
                interval_count: 200,
            },
            residual_target: 1.0e-10,
            solver_mesh: Some(mesh),
            ..baseline_transient_options()
        },
    )
    .unwrap();
    let last = read(&result.run, "last");
    assert!(last.abs() < 1.0e-3 * COPPER_PA * STRAIN, "{last}");
    let warnings = border_warnings(&result.run.diagnostics);
    let warned = |id: &str| {
        warnings
            .iter()
            .any(|warning| warning.starts_with(&format!("Output `{id}` ")))
    };
    assert!(warned("largest"), "{warnings:?}");
    assert!(warned("range"), "{warnings:?}");
    assert!(warned("samples"), "{warnings:?}");
    assert!(!warned("smallest"), "{warnings:?}");
}

/// Each mode is a state of its own, so an output of several modes warns when the parts differ in
/// one of them.
#[test]
fn an_output_per_mode_warns_like_an_output_over_time() {
    let bodies = [STEEL, COPPER];
    let mesh = mesh_of(&bodies, [4; 3]);
    let mut model = stretched(&mesh, &bodies, 0.3);
    clamp_left_end(&mut model, &mesh);
    model.constraints.truncate(1);
    let mut step = ProcedureStep::structural_modal("pull");
    let modes = || SamplingPolicy::ModeIndices(vec![1, 2]);
    let von_mises = ObservationComponent::VonMises;
    step.observations = [
        ("border", [0.005, BORDER_M, 0.01]),
        ("inside", [0.005, 0.0099, 0.0101]),
    ]
    .map(|(id, at)| output(id, von_mises, at, modes(), SeriesReduction::None))
    .to_vec();
    model.sequence.steps = vec![step];
    let result = crate::run_modal_with_options(
        &model,
        ComputeBackend::Cpu,
        ModalSolveOptions {
            solver_mesh: Some(mesh),
            ..baseline_modal_options()
        },
    )
    .unwrap();
    let warnings = border_warnings(&result.run.diagnostics);
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    assert!(warnings[0].starts_with("Output `border` "), "{warnings:?}");
}
