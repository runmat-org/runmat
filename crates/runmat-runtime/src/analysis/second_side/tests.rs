//! A box of two bodies that meet at y = 1 m, where a resistance lets the temperature jump from
//! 310 K on the lower side to 330 K on the upper. By hand: 300 K at y = 0, 350 K at y = 2 m,
//! linear in each body. Elements of the two bodies alternate in the mesh.
use super::super::*;
use super::*;
use crate::analysis::contracts::AnalysisStudyRegion;
use crate::analysis::field_scene::{
    build_scene, build_scene_view, extrema::field_extrema_counted, legend, regions, SceneShape,
};
use runmat_analysis_core::{
    attach_authored_outputs, AnalysisFieldLayout, AuthoredOutput, AuthoredOutputExpression,
    FieldLocation, ObservationId, ObservationQuantity,
};
use runmat_analysis_fea::results::observation::ObservationEntity;
use runmat_meshing_core::fixtures::{fixture_face, fixture_region, layered_box_mesh};
use runmat_meshing_core::{CanonicalMeshingContract, StableDigest};

const FIRST: &str = "cht.temperature";
const SECOND: &str = "cht.interface_second_side_temperature";
/// A study output that republishes the temperature field, under the study's own name.
const OUTPUT: &str = "plate_and_coolant";

struct Joint {
    _host: super::super::tests::AnalysisTestHost,
    _directory: tempfile::TempDir,
    mesh: SolverMeshArtifact,
    mesh_path: String,
    run: AnalysisRunResult,
}

/// The run with `second` ("lower" or "upper") on the second side; `marked` saves that.
fn joint(second: &str, marked: bool) -> Joint {
    let host = super::super::tests::analysis_test_guard();
    let directory = tempfile::tempdir().unwrap();
    let mesh = layered_box_mesh(
        [2, 2, 1],
        [1.0, 2.0, 1.0],
        &[(1.0, "lower"), (3.0, "upper")],
    );
    let mesh_path = directory.path().join("mesh.cbor");
    runmat_filesystem::write(mesh_path.clone(), mesh.canonical_encode().unwrap()).unwrap();
    let temperature = |joint_k: f64| -> Vec<f64> {
        let nodes = mesh.topology.nodes.iter();
        nodes
            .map(|node| match node.coordinates_m.canonical_value()[1] {
                0.0 => 300.0,
                1.0 => joint_k,
                _ => 350.0,
            })
            .collect()
    };
    let (first_k, second_k) = if second == "upper" {
        (310.0, 330.0)
    } else {
        (330.0, 310.0)
    };
    let field = |id: &str, values: Vec<f64>| {
        let layout =
            AnalysisFieldLayout::scalar(ObservationQuantity::Temperature, FieldLocation::Node);
        AnalysisField::host_f64(id, layout, vec![values.len()], values)
    };
    let mut run = run_with_a_field_output();
    run.run_id = format!("run_joint_{second}_{marked}");
    run.run.fields = vec![
        field(FIRST, temperature(first_k)),
        field(SECOND, temperature(second_k)),
        // The same values under a name that has no second side.
        field("probe.temperature", temperature(first_k)),
    ];
    let warmer = temperature(first_k).iter().map(|t| t + 1.0).collect();
    run.run.observations = vec![
        output_of(FIRST, field(OUTPUT, temperature(first_k))),
        // Read from the temperature field, but not that field's values.
        output_of(FIRST, field("warmer", warmer)),
    ];
    let entities = mesh.topology.volume_elements.iter();
    let body = entities
        .map(|element| &element.region_id)
        .find(|region| region.analysis_selection_id().unwrap() == fixture_region(second));
    let interface = mesh.topology.boundary_faces.iter();
    let interface = interface.flat_map(|face| &face.provenance).find(|face| {
        face.analysis_selection_id().unwrap() == fixture_face("interface_lower_upper")
    });
    let side = RecoveredFieldSupport::interface_side(
        vec![body.unwrap().clone()],
        vec![interface.unwrap().clone()],
    )
    .unwrap();
    let supports = [&RecoveredFieldSupport::Complete, &side];
    let supports = supports.into_iter().take(1 + usize::from(marked));
    let solved: Vec<_> = run.run.fields.iter().take(2).map(solved).collect();
    let fields = two_sided_fields(&solved, &run.run.observations);
    run.render_topology = surface_with_sides(&mesh, supports, fields);
    let store = storage::FilesystemAnalysisArtifactStore::new(directory.path().join("results"));
    storage::AnalysisArtifactStore::persist_run(&store, &run).unwrap();
    storage::configure_artifact_store(storage::AnalysisArtifactStoreConfig::Filesystem {
        root: directory.path().join("results"),
    })
    .unwrap();
    Joint {
        _host: host,
        mesh_path: mesh_path.display().to_string(),
        _directory: directory,
        mesh,
        run,
    }
}

/// `field` as the steady state of a solve gives it.
fn solved(field: &AnalysisField) -> SolvedField<'_> {
    SolvedField {
        field,
        source_id: &field.field_id,
        sample: RecoveredFieldSample::Final,
        second_side: field.field_id == SECOND,
    }
}

/// The study output `field`, read at every node from the steady state of `source`.
fn output_of(source: &str, field: AnalysisField) -> ObservationResult {
    let mut output = run_with_a_field_output().run.observations.pop().unwrap();
    output.observation_id = ObservationId(field.field_id.clone());
    output.source_field_id = Some(source.into());
    output.sample = RecoveredFieldSample::Final;
    output.quantity = field.layout.quantity;
    output.location = field.layout.location;
    output.entities = (0..field.shape[0])
        .map(|node| ObservationEntity::Node(StableDigest([node as u8 + 1; 32])))
        .collect();
    output.field = field;
    output
}

/// A solved run whose one output is a whole field.
fn run_with_a_field_output() -> AnalysisRunResult {
    let (_mesh_root, mesh_path) =
        super::super::tests::write_ready_minimal_analysis_mesh_artifact("joint-field-output");
    let mut model = super::super::tests::sample_solid_model();
    let outputs = [AuthoredOutput {
        output_id: "stress".into(),
        expression: AuthoredOutputExpression::AnalysisField {
            step_id: model.sequence.steps[0].step_id.0.clone(),
            quantity: ObservationQuantity::VonMisesStress,
            location: FieldLocation::Element,
        },
        policy: Default::default(),
    }];
    attach_authored_outputs(&outputs, &mut model.sequence).unwrap();
    let options = AnalysisRunOptions {
        solver_mesh_artifact_path: Some(mesh_path.display().to_string()),
        ..Default::default()
    };
    let context = OperationContext::new(None, None);
    analysis_run_linear_static_with_options(&model, ComputeBackend::Cpu, options, context)
        .unwrap()
        .data
}

impl Joint {
    /// (lowest, its y, highest, its y, nodes counted), alike from the saved run and the session.
    fn extremes(&self, field: &str, region: Option<String>) -> (f64, f64, f64, f64, usize) {
        let request = AnalysisResultsExtremaRequest {
            run_id: self.run.run_id.clone(),
            field_id: field.into(),
            solver_mesh_artifact_path: Some(self.mesh_path.clone()),
            component: None,
            mode: None,
            region,
        };
        let context = || OperationContext::new(None, None);
        let saved = analysis_results_extrema_by_run_id_op(request.clone(), context()).unwrap();
        let session = analysis_results_extrema_op(&self.run, request, context()).unwrap();
        assert_eq!(saved.data, session.data);
        let (min, max) = (saved.data.min, saved.data.max);
        (
            min.value,
            min.position_m[1],
            max.value,
            max.position_m[1],
            saved.data.count,
        )
    }

    /// The value just beside the joint inside a cell of `body`.
    fn beside_joint(&self, field: &str, body: &str) -> f64 {
        let nodes = &self.mesh.topology.nodes;
        let position = |id: u64| {
            let node = nodes.iter().find(|node| node.node_id == id).unwrap();
            node.coordinates_m.canonical_value()
        };
        let (element, corners) = self
            .mesh
            .topology
            .volume_elements
            .iter()
            .enumerate()
            .filter(|(_, element)| {
                element.region_id.analysis_selection_id().unwrap() == fixture_region(body)
            })
            .map(|(index, element)| {
                let corners: Vec<_> = element.node_ids.iter().map(|&id| position(id)).collect();
                (index, corners)
            })
            .find(|(_, corners)| corners.iter().filter(|p| p[1] == 1.0).count() == 3)
            .unwrap();
        // 0.1 % of the way from the joint face to the opposite corner.
        let weight = |p: &[f64; 3]| if p[1] == 1.0 { 0.999 / 3.0 } else { 0.001 };
        let point_m =
            [0, 1, 2].map(|axis| corners.iter().map(|p| weight(p) * p[axis]).sum::<f64>());
        self.value_at(field, element, point_m)
    }

    /// The value the probe gives at a point of `element`.
    fn value_at(&self, field: &str, element: usize, point_m: [f64; 3]) -> f64 {
        let request = AnalysisResultsProbeRequest {
            run_id: self.run.run_id.clone(),
            field_id: field.into(),
            solver_mesh_artifact_path: Some(self.mesh_path.clone()),
            component: None,
            mode: None,
            at: AnalysisResultsProbeTarget::One(AnalysisResultsProbeLocation::ElementPoint(
                AnalysisResultsProbeElementPoint { element, point_m },
            )),
        };
        let context = OperationContext::new(None, None);
        let probed = analysis_results_probe_by_run_id_op(request, context).unwrap();
        let AnalysisResultsProbeData::One(probed) = probed.data else {
            panic!("one probe gives one value");
        };
        serde_json::to_value(probed.value)
            .unwrap()
            .as_f64()
            .unwrap()
    }

    /// Extremes and legend of a view that draws only `body` in field colour.
    fn shown_alone(&self, field: &str, body: &str) -> [(f64, f64); 2] {
        let study_region = |name: &str| AnalysisStudyRegion {
            region_id: name.into(),
            entity_ids: self
                .mesh
                .topology
                .volume_elements
                .iter()
                .map(|element| element.region_id.clone())
                .filter(|id| id.analysis_selection_id().unwrap() == fixture_region(name))
                .take(1)
                .collect(),
        };
        let bodies = regions::BodyRegions::from_solver_mesh(
            &self.mesh,
            &[study_region("lower"), study_region("upper")],
        );
        let hidden = if body == "lower" { "upper" } else { "lower" };
        let view = regions::ViewRegions {
            bodies: Some(std::sync::Arc::new(bodies)),
            hide: vec![hidden.into()],
            context: Vec::new(),
        };
        let (nodes, elements) =
            field_scene::extrema::solver_mesh_entities(&self.mesh_path).unwrap();
        let selection = AnalysisFieldSelection::new(field, None);
        let extremes = field_extrema_counted(
            &self.run.run_id,
            &selection,
            Some(&nodes),
            Some(&elements),
            view.counted_entities(&elements).as_ref(),
            Some(&self.mesh_path),
        )
        .unwrap();
        let (scene, _, _) = build_scene(
            &self.run.run_id,
            Some(&self.mesh_path),
            Some(&selection),
            None,
            legend::ScalarScale::default(),
            SceneShape {
                mode: "undeformed",
                exaggeration: 1.0,
                deformation: None,
                show_undeformed_outline: false,
            },
            &view,
            SurfaceDetail::Full,
        )
        .unwrap();
        let legend = scene.overlay.unwrap().scalar_legend.unwrap();
        [
            (extremes.minimum.value, extremes.maximum.value),
            (legend.minimum, legend.maximum),
        ]
    }
}

/// The lower body spans 300 to 310 K and the upper 330 to 350 K, whichever is the second side,
/// in the solved field and in the study's output of it.
#[test]
fn each_body_reads_its_own_side_of_the_joint() {
    for second in ["upper", "lower"] {
        let joint = joint(second, true);
        for field in [FIRST, OUTPUT] {
            assert_eq!(joint.extremes(field, None), (300.0, 0.0, 350.0, 2.0, 18));
            let of = |name: &str| joint.extremes(field, Some(name.to_string()));
            assert_eq!(of(&fixture_region("lower")), (300.0, 0.0, 310.0, 1.0, 12));
            assert_eq!(of(&fixture_region("upper")), (330.0, 1.0, 350.0, 2.0, 12));
            // An exterior face of one body reads that body, down to the joint's own nodes.
            assert_eq!(
                of(&fixture_face("lower_x_max")),
                (300.0, 0.0, 310.0, 1.0, 4)
            );
            assert_eq!(
                of(&fixture_face("upper_x_max")),
                (330.0, 1.0, 350.0, 2.0, 4)
            );
            // The shared face itself reads the first side, as an output over it does.
            let first_k = if second == "upper" { 310.0 } else { 330.0 };
            let shared = of(&fixture_face("interface_lower_upper"));
            assert_eq!(shared, (first_k, 1.0, first_k, 1.0, 6));

            assert!((joint.beside_joint(field, "lower") - 309.99).abs() < 1e-6);
            assert!((joint.beside_joint(field, "upper") - 330.02).abs() < 1e-6);
            // A body drawn alone shows its own side of the joint, in extremes and legend.
            assert_eq!(joint.shown_alone(field, "upper"), [(330.0, 350.0); 2]);
            assert_eq!(joint.shown_alone(field, "lower"), [(300.0, 310.0); 2]);
        }
    }
}

/// A run that saved no second side, and a field that has none, read one value per node.
#[test]
fn a_run_without_a_second_side_reads_one_value_per_node() {
    let upper = fixture_region("upper");
    let unmarked = joint("upper", false);
    let expected = (310.0, 1.0, 350.0, 2.0, 12);
    assert_eq!(unmarked.extremes(FIRST, Some(upper.clone())), expected);
    let topology = serde_json::to_string(&unmarked.run.render_topology).unwrap();
    assert!(!topology.contains("second_side"));
    drop(unmarked);
    let marked = joint("upper", true);
    let probe = marked.extremes("probe.temperature", Some(upper.clone()));
    assert_eq!(probe, expected);
    let warmer = marked.extremes("warmer", Some(upper));
    assert_eq!(warmer, (311.0, 1.0, 351.0, 2.0, 12));
}

/// The marks survive the tiles: Desktop's view and the reopened surface agree with the run's.
#[test]
fn the_saved_surface_keeps_the_second_side() {
    let joint = joint("upper", true);
    let saved = storage::load_render_topology(&joint.run.run_id).unwrap();
    assert_eq!(saved, joint.run.render_topology);
    let surface = saved.unwrap().meshes.remove(0);
    let side = surface.second_side.unwrap();
    let two_sided = |field_id: &str| AnalysisTwoSidedField {
        field_id: field_id.into(),
        second_side_field_id: SECOND.into(),
    };
    assert_eq!(side.fields, [two_sided(FIRST), two_sided(OUTPUT)]);
    let upper = fixture_region("upper");
    for (triangle, owner) in surface.triangle_volume_element_indices.iter().enumerate() {
        let owner = &joint.mesh.topology.volume_elements[owner.unwrap()].region_id;
        let expected = owner.analysis_selection_id().unwrap() == upper;
        assert_eq!(
            side.holds_triangle(triangle),
            expected,
            "triangle {triangle}"
        );
    }
    let (scene, _, exact) = build_scene_view(
        &joint.run.run_id,
        Some(OUTPUT),
        "undeformed",
        1.0,
        false,
        None,
        &Default::default(),
    )
    .unwrap();
    assert!(exact);
    // Two colours at the joint: 310 K and 330 K.
    let mut colours = Vec::new();
    for chunk in &scene.chunks {
        if chunk.render_data.pipeline_type == runmat_plot::core::PipelineType::Triangles {
            for vertex in chunk.vertices.iter().filter(|v| v.position[1] == 1.0) {
                if !colours.contains(&vertex.color) {
                    colours.push(vertex.color);
                }
            }
        }
    }
    assert_eq!(colours.len(), 2);
}

/// What an output reads decides whether it has two sides. Equal values do not: at a uniform
/// temperature every field below holds the same numbers.
#[test]
fn an_output_has_two_sides_by_what_it_reads() {
    let _host = super::super::tests::analysis_test_guard();
    let field = |id: &str| {
        let layout =
            AnalysisFieldLayout::scalar(ObservationQuantity::Temperature, FieldLocation::Node);
        AnalysisField::host_f64(id, layout, vec![4], vec![300.0; 4])
    };
    let (first, second) = (field(FIRST), field(SECOND));
    let sides = |output: ObservationResult| {
        let fields = two_sided_fields(&[solved(&first), solved(&second)], &[output]);
        let ids: Vec<_> = fields.into_iter().map(|field| field.field_id).collect();
        assert_eq!(ids[0], FIRST);
        ids.len() == 2
    };
    let output = || output_of(FIRST, field("t"));
    assert!(sides(output()));
    type Change = fn(&mut ObservationResult);
    let changes: [(&str, Change); 6] = [
        ("another source", |o| {
            o.source_field_id = Some("wall".into())
        }),
        ("no source", |o| o.source_field_id = None),
        ("another time", |o| {
            o.sample = RecoveredFieldSample::TimeSeconds(1.0)
        }),
        ("another quantity", |o| {
            o.quantity = ObservationQuantity::ElectricPotential
        }),
        ("another location", |o| o.location = FieldLocation::Element),
        ("one body's nodes", |o| {
            o.entities.pop();
        }),
    ];
    for (change, apply) in changes {
        let mut changed = output();
        apply(&mut changed);
        assert!(!sides(changed), "{change}");
    }
    // The second side itself is a field of one side, and so is an output read from it.
    assert!(!sides(output_of(SECOND, field("t"))));
    // Each state is paired with the companion of its own time.
    let at = |field, time, second_side| SolvedField {
        field,
        source_id: "cht.temperature",
        sample: RecoveredFieldSample::TimeSeconds(time),
        second_side,
    };
    let (early, early_second) = (field("cht.temperature.time.1"), field("second.time.1"));
    let states = [
        at(&first, 2.0, false),
        at(&early, 1.0, false),
        at(&second, 2.0, true),
        at(&early_second, 1.0, true),
    ];
    let pairs: Vec<_> = two_sided_fields(&states, &[])
        .into_iter()
        .map(|field| (field.field_id, field.second_side_field_id))
        .collect();
    let pair = |a: &AnalysisField, b: &AnalysisField| (a.field_id.clone(), b.field_id.clone());
    assert_eq!(pairs, [pair(&first, &second), pair(&early, &early_second)]);
}

#[test]
fn the_second_side_is_shown_with_its_temperature_field() {
    assert_eq!(shown_field_id(SECOND), FIRST);
    let conduction = shown_field_id("thermal.interface_second_side_temperature.0");
    assert_eq!(conduction, "thermal.temperature.0");
    let earlier = shown_field_id("cht.interface_second_side_temperature.time.3");
    assert_eq!(earlier, "cht.temperature.time.3");
    for shown in [FIRST, OUTPUT, "thermal.temperature.0", "cfd.pressure"] {
        assert_eq!(shown_field_id(shown), shown);
    }
}

/// The value under the cursor is the one the face is coloured by. A pick gives the element of the
/// body that draws the face, also on the face between the two bodies.
#[test]
fn the_value_under_the_cursor_is_the_colour_of_the_face() {
    for second in ["upper", "lower"] {
        let joint = joint(second, true);
        for field in [FIRST, OUTPUT] {
            let corners = field_scene::drawn_corners(&joint.run.run_id, field).unwrap();
            let mut at_joint = Vec::new();
            for (element, point_m, drawn) in corners {
                let probed = joint.value_at(field, element, point_m);
                assert!((probed - drawn).abs() < 1e-6, "{probed} drawn {drawn}");
                if point_m[1] == 1.0 && !at_joint.contains(&drawn) {
                    at_joint.push(drawn);
                }
            }
            at_joint.sort_by(f64::total_cmp);
            assert_eq!(at_joint, [310.0, 330.0]);
        }
    }
}

/// An output over the second side is read from the companion field. The result still opens on
/// the temperature field, which shows both sides.
#[test]
fn an_output_of_the_second_side_opens_the_temperature_field() {
    let mut run = joint("upper", true).run;
    run.run.fields.rotate_right(1);
    run.run.observations.truncate(1);
    run.run.observations[0].source_field_id = Some(SECOND.into());
    let inventory = operations::result_field_inventory(&run);
    assert_eq!(inventory[0].field_id, FIRST);
}

/// A section through both bodies colours each cell from its own side.
#[test]
fn a_section_shows_the_jump_at_the_joint() {
    use field_scene::volume::*;
    let colours_at_joint = |marked: bool| {
        let joint = joint("upper", marked);
        let request = VolumeViewRequest {
            field: AnalysisFieldSelection::new(OUTPUT, None),
            kind: VolumeViewKind::Section,
            range: Some((300.0, 350.0)),
            legend: "Temperature".into(),
            unit: "K".into(),
            reduction: runmat_plot::field_volume::Reduction::Magnitude,
            cap_triangle_budget: 0,
            plane: Some(SectionPlaneChoice {
                axis: 0,
                fraction: 0.25,
            }),
        };
        let (scene, _) = build_volume_scene(&joint.run.run_id, &joint.mesh_path, &request).unwrap();
        let cap = scene.chunks.iter().find(|c| c.chunk_id == "section-cap");
        let mut colours = Vec::new();
        for vertex in &cap.unwrap().vertices {
            if (vertex.position[1] - 1.0).abs() < 1e-6 && !colours.contains(&vertex.color) {
                colours.push(vertex.color);
            }
        }
        colours.len()
    };
    assert_eq!(colours_at_joint(false), 1);
    assert_eq!(colours_at_joint(true), 2);
}
