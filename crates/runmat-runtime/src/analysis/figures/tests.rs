use super::*;
use runmat_analysis_core::{
    AnalysisConstraint, AnalysisExcitation, AnalysisModelId, AnalysisSequence, BodyForceDensity,
    CoordinateFrame, ExcitationCase, ExcitationCaseActivation, ExcitationCaseId,
    ExcitationDistribution, ExcitationId, ExcitationKinematics, ExcitationTarget, Force, Moment,
    PhysicalSignal, ProcedureStep, ProjectionRequirement, RegionTarget, Signal,
    SignalApproximationEvidence, SignalId, SignalPrecision, SignalProvenance, SignalShape,
    StructuralConstraint, StructuralConstraintKind,
};
use runmat_analysis_core::{AnalysisFieldLayout, FieldLocation, ObservationQuantity};

fn test_run_identity() -> AnalysisRunIdentity {
    let assembly = runmat_analysis_core::StructuralFormulationRealization::new(
        runmat_analysis_core::StructuralOperatorImplementation::Tet4LinearElasticity,
        Some(runmat_analysis_core::StructuralRecoveryImplementation::Tet4ConstantStrain),
    );
    let realization = runmat_analysis_fea::admission::structural_exact_realization(
        runmat_analysis_fea::admission::StructuralRealizationInput {
            assemblies: vec![assembly],
            procedure: runmat_analysis_core::AnalysisProcedure::Static,
            kinematics: runmat_analysis_core::StructuralKinematics::SmallStrain,
            coupling: runmat_analysis_core::CouplingImplementation::Uncoupled,
            sources: vec![runmat_analysis_core::SourceImplementation::NotApplicable],
            boundary_transfers: vec![
                runmat_analysis_core::BoundaryTransferImplementation::NotApplicable,
            ],
        },
    )
    .expect("test structural formulation must be valid");
    runmat_analysis_fea::admission::admit_formulation(
        runmat_analysis_fea::admission::FormulationAdmissionRequest {
            family: runmat_analysis_core::PhysicsFamily::Structural,
            procedure: runmat_analysis_core::AnalysisProcedure::Static,
            solution_space: runmat_analysis_core::SolutionSpace::Direct,
            realization,
        },
    )
    .expect("test structural formulation must be admitted")
    .into_identity()
}

mod result_fixture;
use result_fixture::simple_run_result;

fn simple_geometry_asset() -> runmat_geometry_core::GeometryAsset {
    simple_geometry_asset_with_units(runmat_geometry_core::LengthUnit::Meter)
}

fn simple_geometry_asset_with_units(
    units: runmat_geometry_core::LengthUnit,
) -> runmat_geometry_core::GeometryAsset {
    runmat_geometry_core::GeometryAsset {
        geometry_id: "geometry".to_string(),
        source: runmat_geometry_core::GeometrySource {
            unit_evidence: runmat_geometry_core::physical::LengthUnitEvidence::explicit_fallback(
                units,
                "explicit fixture source scale",
            ),
            path: "/tmp/generic.step".to_string(),
            sha256: "hash".to_string(),
            importer_version: "test/v1".to_string(),
        },
        source_geometry: runmat_geometry_core::SourceGeometry {
            kind: runmat_geometry_core::SourceGeometryKind::Mesh,
            assembly: None,
            material_evidence: Vec::new(),
            exchange: None,
            cad_evaluators: Vec::new(),
        },
        tessellation_profile: runmat_geometry_core::TessellationProfile::default(),
        coordinate_units: Some(runmat_geometry_core::physical::CoordinateUnits::new(units)),
        revision: 1,
        meshes: vec![runmat_geometry_core::MeshDescriptor {
            mesh_id: "cad_surface".to_string(),
            kind: runmat_geometry_core::MeshKind::Surface,
            vertex_count: 3,
            element_count: 1,
        }],
        surface_meshes: vec![runmat_geometry_core::SurfaceMesh::new(
            "cad_surface",
            vec![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]],
            vec![[0, 1, 2]],
        )],
        regions: Vec::new(),
        region_entity_mappings: Vec::new(),
        diagnostics: Vec::new(),
    }
}

fn simple_boundary_region_model() -> AnalysisModel {
    AnalysisModel {
        model_id: AnalysisModelId("model".to_string()),
        geometry_id: "geometry".to_string(),
        geometry_revision: 1,
        units: runmat_types::physical::CoordinateUnits::canonical(),
        frame: CoordinateFrame::Global,
        materials: Vec::new(),
        material_assignments: Vec::new(),
        structural: None,
        thermal: None,
        thermo_mechanical: None,
        electro_thermal: None,
        electromagnetic: None,
        cfd: None,
        interfaces: Vec::new(),
        constraints: vec![AnalysisConstraint::Structural(StructuralConstraint {
            constraint_id: "fixed_bc".to_string(),
            frame: CoordinateFrame::Global,
            kind: StructuralConstraintKind::Fixed {
                target: RegionTarget::boundary(runmat_meshing_core::fixtures::fixture_face(
                    "fixed",
                )),
            },
        })],
        boundaries: Vec::new(),
        connectors: Vec::new(),
        signals: vec![
            PhysicalSignal::Force(test_vector_signal(
                "force_load.signal",
                [Force::new(0.0), Force::new(0.0), Force::new(-1.0)],
            )),
            PhysicalSignal::BodyForceDensity(test_vector_signal(
                "body_force.signal",
                [
                    BodyForceDensity::new(0.0),
                    BodyForceDensity::new(0.0),
                    BodyForceDensity::new(-9.81),
                ],
            )),
        ],
        excitations: vec![
            test_action(
                "force_load",
                "loaded",
                "force_load.signal",
                ExcitationDistribution::PreserveResultant,
                ExcitationAction::Force,
                None,
            ),
            test_action(
                "body_force",
                "volume_only",
                "body_force.signal",
                ExcitationDistribution::IntensityPerVolume,
                ExcitationAction::BodyForce,
                None,
            ),
        ],
        excitation_cases: vec![test_case("force_load"), test_case("body_force")],
        initial_conditions: Vec::new(),
        response_spectra: Vec::new(),
        random_excitations: Vec::new(),
        sequence: AnalysisSequence::from_steps(
            "figure_sequence",
            vec![ProcedureStep::structural_static("static_step")],
        ),
    }
}

fn simple_pressure_region_model() -> AnalysisModel {
    let mut model = simple_boundary_region_model();
    model.constraints.clear();
    replace_test_excitation(
        &mut model,
        PhysicalSignal::Pressure(test_scalar_signal(
            "pressure_load.signal",
            Pressure::new(5.0),
        )),
        test_action(
            "pressure_load",
            "pressurized",
            "pressure_load.signal",
            ExcitationDistribution::IntensityPerArea,
            ExcitationAction::Pressure,
            None,
        ),
    );
    model
}

fn simple_moment_region_model() -> AnalysisModel {
    let mut model = simple_boundary_region_model();
    model.constraints.clear();
    replace_test_excitation(
        &mut model,
        PhysicalSignal::Moment(test_vector_signal(
            "axis_load.signal",
            [Moment::new(0.0), Moment::new(2.0), Moment::new(0.0)],
        )),
        test_action(
            "axis_load",
            "axis_region",
            "axis_load.signal",
            ExcitationDistribution::PreserveResultant,
            ExcitationAction::Moment,
            None,
        ),
    );
    model
}

fn simple_wrench_moment_region_model() -> AnalysisModel {
    let mut model = simple_boundary_region_model();
    model.constraints.clear();
    model.signals.clear();
    model.excitations.clear();
    model.excitation_cases.clear();
    model.signals.push(PhysicalSignal::Force(test_vector_signal(
        "wrench_force.signal",
        [Force::new(0.0), Force::new(0.0), Force::new(0.0)],
    )));
    model
        .signals
        .push(PhysicalSignal::Moment(test_vector_signal(
            "wrench_moment.signal",
            [Moment::new(0.0), Moment::new(0.0), Moment::new(4.0)],
        )));
    let wrench_force = test_action(
        "wrench_force",
        "wrench_axis_region",
        "wrench_force.signal",
        ExcitationDistribution::PreserveResultant,
        ExcitationAction::Force,
        Some("wrench"),
    );
    let wrench_moment = test_action(
        "wrench_moment",
        "wrench_axis_region",
        "wrench_moment.signal",
        ExcitationDistribution::PreserveResultant,
        ExcitationAction::Moment,
        Some("wrench"),
    );
    model.excitations.extend([wrench_force, wrench_moment]);
    model.excitation_cases = vec![ExcitationCase {
        case_id: ExcitationCaseId("wrench.case".to_string()),
        action_ids: vec![
            ExcitationId("wrench_force".to_string()),
            ExcitationId("wrench_moment".to_string()),
        ],
        activation: ExcitationCaseActivation::Always,
    }];
    model
}

fn replace_test_excitation(
    model: &mut AnalysisModel,
    signal: PhysicalSignal,
    action: ExcitationAction,
) {
    let id = action.excitation().excitation_id.0.clone();
    model.signals = vec![signal];
    model.excitations = vec![action];
    model.excitation_cases = vec![test_case(&id)];
}

fn test_action(
    id: &str,
    region_id: &str,
    signal_id: &str,
    distribution: ExcitationDistribution,
    wrap: fn(AnalysisExcitation) -> ExcitationAction,
    combination_group: Option<&str>,
) -> ExcitationAction {
    let mut action = wrap(AnalysisExcitation {
        excitation_id: ExcitationId(id.to_string()),
        target: ExcitationTarget::Region(
            if matches!(distribution, ExcitationDistribution::IntensityPerVolume) {
                RegionTarget::volume(region_id)
            } else {
                RegionTarget::boundary(runmat_meshing_core::fixtures::fixture_boundary_selection(
                    region_id,
                ))
            },
        ),
        frame: CoordinateFrame::Global,
        direction: None,
        distribution,
        kinematics: ExcitationKinematics::FixedFrame,
        signal_id: SignalId(signal_id.to_string()),
        active_step_ids: Vec::new(),
        combination_group: combination_group.map(str::to_string),
        projection: ProjectionRequirement {
            preserve_resultant: true,
            preserve_moment: false,
            relative_tolerance: 1.0e-10,
        },
    });
    if matches!(action, ExcitationAction::Moment(_)) {
        action.excitation_mut().projection.preserve_moment = true;
    }
    action
}

fn test_case(id: &str) -> ExcitationCase {
    ExcitationCase {
        case_id: ExcitationCaseId(format!("{id}.case")),
        action_ids: vec![ExcitationId(id.to_string())],
        activation: ExcitationCaseActivation::Always,
    }
}

fn test_vector_signal<Q>(id: &str, values: [Q; 3]) -> Signal<Q> {
    test_signal(id, SignalShape::Vector3, SignalValue::Vector3(values))
}

fn test_scalar_signal<Q>(id: &str, value: Q) -> Signal<Q> {
    test_signal(id, SignalShape::Scalar, SignalValue::Scalar(value))
}

fn test_signal<Q>(id: &str, shape: SignalShape, value: SignalValue<Q>) -> Signal<Q> {
    Signal {
        signal_id: SignalId(id.to_string()),
        shape,
        frame: Some(CoordinateFrame::Global),
        representation: SignalRepresentation::Constant(value),
        precision: SignalPrecision::Real64,
        evidence: SignalApproximationEvidence {
            max_absolute_error: None,
            max_relative_error: None,
            derivative_max_absolute_error: None,
            sample_count: 1,
        },
        provenance: SignalProvenance::Authored,
    }
}

fn simple_render_topology() -> AnalysisRenderTopology {
    AnalysisRenderTopology {
        schema_version: "analysis_render_topology/v1".to_string(),
        source: crate::analysis::contracts::AnalysisRenderTopologySource::SolverPrep,
        volume_element_count: 1,
        meshes: vec![crate::analysis::contracts::AnalysisRenderMesh {
            mesh_id: "analysis_mesh".to_string(),
            vertices: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            triangles: vec![[0, 1, 2]],
            regions: Vec::new(),
            vertex_volume_node_indices: vec![Some(0), Some(1), Some(2)],
            triangle_volume_element_indices: Vec::new(),
            second_side: None,
        }],
    }
}

fn mapped_render_topology(
    vertex_volume_node_indices: Vec<Option<usize>>,
    triangle_volume_element_indices: Vec<Option<usize>>,
) -> AnalysisRenderTopology {
    AnalysisRenderTopology {
        schema_version: "analysis_render_topology/v1".to_string(),
        source: crate::analysis::contracts::AnalysisRenderTopologySource::AnalysisMesh,
        volume_element_count: 1,
        meshes: vec![crate::analysis::contracts::AnalysisRenderMesh {
            mesh_id: "analysis_mesh".to_string(),
            vertices: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            triangles: vec![[0, 1, 2], [0, 2, 3], [0, 3, 1]],
            regions: Vec::new(),
            vertex_volume_node_indices,
            triangle_volume_element_indices,
            second_side: None,
        }],
    }
}

fn first_mesh_plot(figure: &Figure) -> &MeshPlot {
    figure
        .plots()
        .find_map(|plot| match plot {
            PlotElement::Mesh(mesh) => Some(mesh),
            _ => None,
        })
        .expect("figure should include a mesh plot")
}

fn analysis_mesh_plot(figure: &Figure) -> &MeshPlot {
    figure
        .plots()
        .find_map(|plot| match plot {
            PlotElement::Mesh(mesh) if mesh.mesh_id() == Some("analysis_mesh") => Some(mesh),
            _ => None,
        })
        .expect("figure should include an analysis mesh plot")
}

fn analysis_mesh_plot_with_deformation(figure: &Figure) -> &MeshPlot {
    figure
        .plots()
        .find_map(|plot| match plot {
            PlotElement::Mesh(mesh)
                if mesh.mesh_id() == Some("analysis_mesh") && mesh.deformation().is_some() =>
            {
                Some(mesh)
            }
            _ => None,
        })
        .expect("figure should include a deformed analysis mesh plot")
}

#[test]
fn render_topology_edges_are_disabled_by_default() {
    let figure = render_topology_figure(
        &simple_render_topology(),
        "solver mesh",
        AnalysisFigureGenerationOptions::default(),
    )
    .expect("solver topology should render");

    let plot = first_mesh_plot(&figure);
    assert_eq!(plot.edge_mode(), MeshEdgeMode::None);
    assert_eq!(plot.edge_width(), 0.0);
}

#[test]
fn render_topology_figure_attaches_boundary_regions_to_solver_mesh() {
    let mut topology = mapped_render_topology(
        vec![Some(0), Some(1), Some(2), Some(3)],
        vec![Some(0), Some(0), Some(0)],
    );
    topology.meshes[0].regions = vec![
        crate::analysis::contracts::AnalysisRenderRegion {
            region_id: "fixed".to_string(),
            label: Some("Fixed".to_string()),
            tag: Some("boundary".to_string()),
            triangle_ranges: vec![
                crate::analysis::contracts::AnalysisRenderTriangleRange { start: 0, count: 1 },
                crate::analysis::contracts::AnalysisRenderTriangleRange { start: 2, count: 1 },
            ],
        },
        crate::analysis::contracts::AnalysisRenderRegion {
            region_id: "loaded".to_string(),
            label: None,
            tag: Some("boundary".to_string()),
            triangle_ranges: vec![crate::analysis::contracts::AnalysisRenderTriangleRange {
                start: 1,
                count: 1,
            }],
        },
    ];

    let figure = render_topology_figure(
        &topology,
        "solver mesh",
        AnalysisFigureGenerationOptions::default(),
    )
    .expect("solver topology should render");
    let plot = analysis_mesh_plot(&figure);

    let fixed = plot
        .regions()
        .iter()
        .find(|region| region.region_id == "fixed")
        .expect("fixed region should be attached to mesh plot");
    assert_eq!(fixed.label.as_deref(), Some("Fixed"));
    assert_eq!(fixed.tag.as_deref(), Some("boundary"));
    assert!(fixed.contains_triangle(0));
    assert!(!fixed.contains_triangle(1));
    assert!(fixed.contains_triangle(2));
    assert_eq!(
        plot.region_for_triangle(1)
            .map(|region| region.region_id.as_str()),
        Some("loaded")
    );
}

#[test]
fn render_topology_edges_can_be_enabled() {
    let figure = render_topology_figure(
        &simple_render_topology(),
        "solver mesh",
        AnalysisFigureGenerationOptions {
            show_solver_mesh_edges: true,
            ..AnalysisFigureGenerationOptions::default()
        },
    )
    .expect("solver topology should render");

    let plot = first_mesh_plot(&figure);
    assert_eq!(plot.edge_mode(), MeshEdgeMode::All);
    assert!(plot.edge_width() > 0.0);
}

#[test]
fn base_mesh_figure_can_force_solver_render_topology() {
    let geometry = simple_geometry_asset();
    let topology = simple_render_topology();
    let figure = base_mesh_figure_for_run_source(
        &geometry,
        Some(&topology),
        "solver source",
        AnalysisFigureGenerationOptions {
            mesh_source: AnalysisFigureMeshSource::Solver,
            ..AnalysisFigureGenerationOptions::default()
        },
    )
    .expect("solver source should render from topology");

    let plot = first_mesh_plot(&figure);
    assert_eq!(plot.mesh_id(), Some("analysis_mesh"));
}

#[test]
fn base_mesh_figure_can_force_cad_geometry_source() {
    let geometry = simple_geometry_asset();
    let topology = simple_render_topology();
    let figure = base_mesh_figure_for_run_source(
        &geometry,
        Some(&topology),
        "cad source",
        AnalysisFigureGenerationOptions {
            mesh_source: AnalysisFigureMeshSource::Cad,
            ..AnalysisFigureGenerationOptions::default()
        },
    )
    .expect("CAD source should render from geometry");

    let plot = first_mesh_plot(&figure);
    assert_eq!(plot.mesh_id(), Some("cad_surface"));
}

#[test]
fn base_mesh_figure_auto_layers_cad_context_and_solver_topology() {
    let geometry = simple_geometry_asset();
    let topology = simple_render_topology();
    let figure = base_mesh_figure_for_run_source(
        &geometry,
        Some(&topology),
        "layered result",
        AnalysisFigureGenerationOptions::default(),
    )
    .expect("auto source should render layered CAD and solver topology");

    let mesh_ids = figure
        .plots()
        .filter_map(|plot| match plot {
            PlotElement::Mesh(mesh) => mesh.mesh_id(),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(mesh_ids, vec!["cad_surface", "analysis_mesh"]);
}

#[test]
fn base_mesh_figure_can_force_cad_reference_with_solver_topology() {
    let geometry = simple_geometry_asset();
    let topology = simple_render_topology();
    let figure = base_mesh_figure_for_run_source(
        &geometry,
        Some(&topology),
        "CAD reference result",
        AnalysisFigureGenerationOptions {
            mesh_source: AnalysisFigureMeshSource::CadReference,
            ..AnalysisFigureGenerationOptions::default()
        },
    )
    .expect("CAD reference source should layer CAD and solver topology");

    let mesh_ids = figure
        .plots()
        .filter_map(|plot| match plot {
            PlotElement::Mesh(mesh) => mesh.mesh_id(),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(mesh_ids, vec!["cad_surface", "analysis_mesh"]);
}

#[test]
fn auto_layered_result_scales_geometry_context_to_solver_meters() {
    let mut geometry =
        simple_geometry_asset_with_units(runmat_geometry_core::LengthUnit::Millimeter);
    geometry.surface_meshes[0].vertices =
        vec![[0.0, 0.0, 0.0], [1000.0, 0.0, 0.0], [0.0, 1000.0, 0.0]];
    let topology = simple_render_topology();

    let figure = base_mesh_figure_for_run_source(
        &geometry,
        Some(&topology),
        "layered result",
        AnalysisFigureGenerationOptions::default(),
    )
    .expect("auto source should render layered CAD and solver topology");

    let cad = figure
        .plots()
        .find_map(|plot| match plot {
            PlotElement::Mesh(mesh) if mesh.mesh_id() == Some("cad_surface") => Some(mesh),
            _ => None,
        })
        .expect("CAD context mesh should be present");
    assert_eq!(cad.vertices()[1], Vec3::new(1.0, 0.0, 0.0));
    assert_eq!(cad.vertices()[2], Vec3::new(0.0, 1.0, 0.0));
}

#[test]
fn topology_mesh_counts_ignore_cad_context_meshes() {
    let geometry = simple_geometry_asset();
    let topology = simple_render_topology();
    let figure = base_mesh_figure_for_run_source(
        &geometry,
        Some(&topology),
        "layered result",
        AnalysisFigureGenerationOptions::default(),
    )
    .expect("auto source should render layered CAD and solver topology");

    let counts = collect_mesh_counts_with_topology(&figure, Some(&topology));

    assert_eq!(counts.len(), 1);
    assert_eq!(counts[0].vertices, topology.meshes[0].vertices.len());
    assert_eq!(counts[0].triangles, topology.meshes[0].triangles.len());
}

#[test]
fn mesh_result_figures_apply_mapped_solver_element_scalar_fields() {
    let run = simple_run_result(
        vec![AnalysisField::host_f64(
            "structural.von_mises",
            AnalysisFieldLayout::scalar(
                ObservationQuantity::VonMisesStress,
                FieldLocation::Element,
            ),
            vec![3],
            vec![10.0, 20.0, 30.0],
        )],
        mapped_render_topology(
            vec![Some(0), Some(1), Some(2), Some(3)],
            vec![Some(2), Some(0), Some(1)],
        ),
    );
    let options = AnalysisFigureGenerationOptions {
        apply_deformation_overlay: false,
        max_mesh_result_figures: 1,
        ..AnalysisFigureGenerationOptions::default()
    };

    let figures = mesh_result_figures(&simple_geometry_asset(), None, &run, options);

    assert_eq!(figures.len(), 1);
    assert_eq!(figures[0].title, "FEA scalar field: structural.von_mises");
    let scalar = analysis_mesh_plot(&figures[0].figure)
        .scalar_field()
        .expect("scalar field should be attached to solver mesh");
    assert_eq!(scalar.location, MeshFieldLocation::Triangle);
    assert_eq!(scalar.values, vec![30.0, 10.0, 20.0]);
    assert!(scalar
        .label
        .as_deref()
        .is_some_and(|label| label.contains("boundary projection")));
    assert!(figures[0].warnings.is_empty());
}

#[test]
fn cad_reference_result_overlay_maps_fields_only_to_solver_mesh() {
    let run = simple_run_result(
        vec![AnalysisField::host_f64(
            "structural.von_mises",
            AnalysisFieldLayout::scalar(
                ObservationQuantity::VonMisesStress,
                FieldLocation::Element,
            ),
            vec![3],
            vec![10.0, 20.0, 30.0],
        )],
        mapped_render_topology(
            vec![Some(0), Some(1), Some(2), Some(3)],
            vec![Some(2), Some(0), Some(1)],
        ),
    );
    let options = AnalysisFigureGenerationOptions {
        apply_deformation_overlay: false,
        max_mesh_result_figures: 1,
        mesh_source: AnalysisFigureMeshSource::CadReference,
        ..AnalysisFigureGenerationOptions::default()
    };

    let figures = mesh_result_figures(&simple_geometry_asset(), None, &run, options);

    assert_eq!(figures.len(), 1);
    let mesh_ids = figures[0]
        .figure
        .plots()
        .filter_map(|plot| match plot {
            PlotElement::Mesh(mesh) => mesh.mesh_id(),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(mesh_ids, vec!["cad_surface", "analysis_mesh"]);

    let cad_plot = figures[0]
        .figure
        .plots()
        .find_map(|plot| match plot {
            PlotElement::Mesh(mesh) if mesh.mesh_id() == Some("cad_surface") => Some(mesh),
            _ => None,
        })
        .expect("CAD context mesh should be present");
    assert!(cad_plot.scalar_field().is_none());

    let scalar = analysis_mesh_plot(&figures[0].figure)
        .scalar_field()
        .expect("scalar field should be attached to solver mesh");
    assert_eq!(scalar.location, MeshFieldLocation::Triangle);
    assert_eq!(scalar.values, vec![30.0, 10.0, 20.0]);
}

#[test]
fn mesh_result_figures_apply_mapped_solver_node_vector_and_deformation_fields() {
    let run = simple_run_result(
        vec![AnalysisField::host_f64(
            "structural.displacement",
            AnalysisFieldLayout::vector3(ObservationQuantity::Displacement, FieldLocation::Node),
            vec![4, 3],
            vec![
                1.0, 0.0, 0.0, //
                0.0, 2.0, 0.0, //
                0.0, 0.0, 3.0, //
                4.0, 0.0, 0.0,
            ],
        )],
        mapped_render_topology(
            vec![Some(2), Some(0), Some(3), Some(1)],
            vec![Some(0), Some(0), Some(0)],
        ),
    );
    let options = AnalysisFigureGenerationOptions {
        max_mesh_result_figures: 3,
        ..AnalysisFigureGenerationOptions::default()
    };

    let figures = mesh_result_figures(&simple_geometry_asset(), None, &run, options);

    let deformed = figures
        .iter()
        .find(|figure| figure.title == "FEA deformed shape: structural.displacement")
        .expect("deformed shape figure should be generated");
    let deformation = analysis_mesh_plot_with_deformation(&deformed.figure)
        .deformation()
        .expect("deformation should be attached to solver mesh");
    assert_eq!(
        deformation.displacements,
        vec![
            Vec3::new(0.0, 0.0, 3.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(4.0, 0.0, 0.0),
            Vec3::new(0.0, 2.0, 0.0)
        ]
    );

    let magnitude = figures
        .iter()
        .find(|figure| figure.title == "FEA scalar field: structural.displacement.magnitude")
        .expect("mapped displacement magnitude figure should be generated");
    let scalar = analysis_mesh_plot(&magnitude.figure)
        .scalar_field()
        .expect("magnitude field should be attached to solver mesh");
    assert_eq!(scalar.location, MeshFieldLocation::Vertex);
    assert_eq!(scalar.values, vec![3.0, 1.0, 4.0, 2.0]);

    let vector = figures
        .iter()
        .find(|figure| figure.title == "FEA vector field: structural.displacement")
        .expect("mapped displacement vector figure should be generated");
    let vector_field = analysis_mesh_plot(&vector.figure)
        .vector_field()
        .expect("vector field should be attached to solver mesh");
    assert_eq!(vector_field.location, MeshFieldLocation::Vertex);
    assert_eq!(
        vector_field.vectors,
        vec![
            Vec3::new(0.0, 0.0, 3.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(4.0, 0.0, 0.0),
            Vec3::new(0.0, 2.0, 0.0)
        ]
    );
}

#[test]
fn mesh_result_figures_report_unmapped_solver_element_fields() {
    let run = simple_run_result(
        vec![AnalysisField::host_f64(
            "structural.von_mises",
            AnalysisFieldLayout::scalar(
                ObservationQuantity::VonMisesStress,
                FieldLocation::Element,
            ),
            vec![3],
            vec![10.0, 20.0, 30.0],
        )],
        mapped_render_topology(vec![Some(0), Some(1), Some(2), Some(3)], Vec::new()),
    );
    let options = AnalysisFigureGenerationOptions {
        apply_deformation_overlay: false,
        max_mesh_result_figures: 1,
        ..AnalysisFigureGenerationOptions::default()
    };

    let figures = mesh_result_figures(&simple_geometry_asset(), None, &run, options);

    assert_eq!(figures.len(), 1);
    assert_eq!(figures[0].title, "FEA field topology mismatch");
    assert!(figures[0]
        .warnings
        .iter()
        .any(|warning| warning.contains("structural.von_mises")));
    assert!(figures[0]
        .warnings
        .iter()
        .any(|warning| warning.contains("render_triangle_count=3")));
}

#[test]
fn mesh_result_figures_include_authored_boundary_region_figure() {
    let loaded_region = runmat_meshing_core::fixtures::fixture_face("loaded");
    let fixed_region = runmat_meshing_core::fixtures::fixture_face("fixed");
    let run = simple_run_result(Vec::new(), {
        let mut topology = mapped_render_topology(
            vec![Some(0), Some(1), Some(2), Some(3)],
            vec![Some(0), Some(0), Some(0)],
        );
        topology.meshes[0].regions = vec![crate::analysis::contracts::AnalysisRenderRegion {
            region_id: loaded_region.clone(),
            label: None,
            tag: Some("boundary".to_string()),
            triangle_ranges: vec![crate::analysis::contracts::AnalysisRenderTriangleRange {
                start: 1,
                count: 1,
            }],
        }];
        topology
    });
    let model = simple_boundary_region_model();
    let options = AnalysisFigureGenerationOptions {
        max_mesh_result_figures: 1,
        ..AnalysisFigureGenerationOptions::default()
    };

    let figures = mesh_result_figures(&simple_geometry_asset(), Some(&model), &run, options);

    assert_eq!(figures.len(), 1);
    assert_eq!(figures[0].title, "FEA boundary regions");
    assert!(figures[0]
        .warnings
        .iter()
        .any(|warning| warning.contains(&format!("authored constraint region '{fixed_region}'"))));
    assert!(!figures[0]
        .warnings
        .iter()
        .any(|warning| warning.contains("volume_only")));
    let plot = analysis_mesh_plot(&figures[0].figure);
    assert_eq!(plot.highlighted_region_id(), Some(loaded_region.as_str()));
    assert_eq!(
        plot.region_for_triangle(1)
            .map(|region| region.region_id.as_str()),
        Some(loaded_region.as_str())
    );
    let vector_field = plot
        .vector_field()
        .expect("authored load direction should be attached");
    assert_eq!(vector_field.location, MeshFieldLocation::Triangle);
    assert_eq!(vector_field.field_id, "authored.boundary_load_direction");
    assert_eq!(
        vector_field.vectors,
        vec![Vec3::ZERO, Vec3::new(0.0, 0.0, -1.0), Vec3::ZERO]
    );
}

#[test]
fn mesh_result_figures_show_moment_load_axis() {
    let run = simple_run_result(Vec::new(), {
        let mut topology = mapped_render_topology(
            vec![Some(0), Some(1), Some(2), Some(3)],
            vec![Some(0), Some(0), Some(0)],
        );
        topology.meshes[0].regions = vec![crate::analysis::contracts::AnalysisRenderRegion {
            region_id: runmat_meshing_core::fixtures::fixture_face("axis_region"),
            label: None,
            tag: Some("boundary".to_string()),
            triangle_ranges: vec![crate::analysis::contracts::AnalysisRenderTriangleRange {
                start: 2,
                count: 1,
            }],
        }];
        topology
    });
    let model = simple_moment_region_model();
    let options = AnalysisFigureGenerationOptions {
        max_mesh_result_figures: 1,
        ..AnalysisFigureGenerationOptions::default()
    };

    let figures = mesh_result_figures(&simple_geometry_asset(), Some(&model), &run, options);

    assert_eq!(figures.len(), 1);
    assert_eq!(figures[0].title, "FEA boundary regions");
    let plot = analysis_mesh_plot(&figures[0].figure);
    let vector_field = plot
        .vector_field()
        .expect("moment load axis should be attached");
    assert_eq!(vector_field.location, MeshFieldLocation::Triangle);
    assert_eq!(
        vector_field.vectors,
        vec![Vec3::ZERO, Vec3::ZERO, Vec3::new(0.0, 1.0, 0.0)]
    );
}

#[test]
fn mesh_result_figures_show_wrench_moment_axis_when_force_is_zero() {
    let run = simple_run_result(Vec::new(), {
        let mut topology = mapped_render_topology(
            vec![Some(0), Some(1), Some(2), Some(3)],
            vec![Some(0), Some(0), Some(0)],
        );
        topology.meshes[0].regions = vec![crate::analysis::contracts::AnalysisRenderRegion {
            region_id: runmat_meshing_core::fixtures::fixture_face("wrench_axis_region"),
            label: None,
            tag: Some("boundary".to_string()),
            triangle_ranges: vec![crate::analysis::contracts::AnalysisRenderTriangleRange {
                start: 1,
                count: 1,
            }],
        }];
        topology
    });
    let model = simple_wrench_moment_region_model();
    let options = AnalysisFigureGenerationOptions {
        max_mesh_result_figures: 1,
        ..AnalysisFigureGenerationOptions::default()
    };

    let figures = mesh_result_figures(&simple_geometry_asset(), Some(&model), &run, options);

    assert_eq!(figures.len(), 1);
    assert_eq!(figures[0].title, "FEA boundary regions");
    let plot = analysis_mesh_plot(&figures[0].figure);
    let vector_field = plot
        .vector_field()
        .expect("wrench moment axis should be attached");
    assert_eq!(vector_field.location, MeshFieldLocation::Triangle);
    assert_eq!(
        vector_field.vectors,
        vec![Vec3::ZERO, Vec3::new(0.0, 0.0, 1.0), Vec3::ZERO]
    );
}

#[test]
fn mesh_result_figures_show_pressure_load_direction_from_triangle_normal() {
    let run = simple_run_result(Vec::new(), {
        let mut topology = mapped_render_topology(
            vec![Some(0), Some(1), Some(2), Some(3)],
            vec![Some(0), Some(0), Some(0)],
        );
        topology.meshes[0].regions = vec![crate::analysis::contracts::AnalysisRenderRegion {
            region_id: runmat_meshing_core::fixtures::fixture_face("pressurized"),
            label: None,
            tag: Some("boundary".to_string()),
            triangle_ranges: vec![crate::analysis::contracts::AnalysisRenderTriangleRange {
                start: 0,
                count: 1,
            }],
        }];
        topology
    });
    let model = simple_pressure_region_model();
    let options = AnalysisFigureGenerationOptions {
        max_mesh_result_figures: 1,
        ..AnalysisFigureGenerationOptions::default()
    };

    let figures = mesh_result_figures(&simple_geometry_asset(), Some(&model), &run, options);

    assert_eq!(figures.len(), 1);
    assert_eq!(figures[0].title, "FEA boundary regions");
    let plot = analysis_mesh_plot(&figures[0].figure);
    let vector_field = plot
        .vector_field()
        .expect("pressure load direction should be attached");
    assert_eq!(vector_field.location, MeshFieldLocation::Triangle);
    assert_eq!(
        vector_field.vectors,
        vec![Vec3::new(0.0, 0.0, -1.0), Vec3::ZERO, Vec3::ZERO]
    );
}

#[test]
fn field_topology_warning_reports_solver_mesh_mismatch() {
    let field = AnalysisField::host_f64(
        "structural.von_mises",
        AnalysisFieldLayout::scalar(ObservationQuantity::VonMisesStress, FieldLocation::Element),
        vec![1],
        vec![42.0],
    );
    let meshes = vec![MeshCounts {
        plot_index: 0,
        vertices: 4,
        triangles: 12,
        vertex_volume_node_indices: Vec::new(),
        triangle_volume_element_indices: Vec::new(),
    }];

    let warning = field_topology_mismatch_warning(&field, &meshes)
        .expect("mismatched Tetrahedron4 element field should produce a warning");

    assert!(warning.contains("structural.von_mises"));
    assert!(warning.contains("topology_id=analysis_mesh"));
    assert!(warning.contains("element_kind=tetrahedron4"));
    assert!(warning.contains("value_count=1"));
    assert!(warning.contains("render_triangle_count=12"));
}

#[test]
fn field_topology_warning_accepts_mapped_solver_element_fields() {
    let field = AnalysisField::host_f64(
        "structural.von_mises",
        AnalysisFieldLayout::scalar(ObservationQuantity::VonMisesStress, FieldLocation::Element),
        vec![2],
        vec![10.0, 42.0],
    );
    let meshes = vec![MeshCounts {
        plot_index: 0,
        vertices: 5,
        triangles: 3,
        vertex_volume_node_indices: Vec::new(),
        triangle_volume_element_indices: vec![Some(0), Some(1), Some(1)],
    }];

    assert_eq!(field_topology_mismatch_warning(&field, &meshes), None);
}

#[test]
fn field_topology_warning_accepts_mapped_solver_node_fields() {
    let field = AnalysisField::host_f64(
        "structural.displacement",
        AnalysisFieldLayout::vector3(ObservationQuantity::Displacement, FieldLocation::Node),
        vec![3, 3],
        vec![
            1.0, 0.0, 0.0, //
            0.0, 2.0, 0.0, //
            0.0, 0.0, 3.0,
        ],
    );
    let meshes = vec![MeshCounts {
        plot_index: 0,
        vertices: 2,
        triangles: 1,
        vertex_volume_node_indices: vec![Some(0), Some(2)],
        triangle_volume_element_indices: Vec::new(),
    }];

    assert_eq!(field_topology_mismatch_warning(&field, &meshes), None);
}

#[test]
fn field_topology_warning_rejects_unmapped_solver_vertices() {
    let field = AnalysisField::host_f64(
        "structural.displacement",
        AnalysisFieldLayout::vector3(ObservationQuantity::Displacement, FieldLocation::Node),
        vec![3, 3],
        vec![
            1.0, 0.0, 0.0, //
            0.0, 2.0, 0.0, //
            0.0, 0.0, 3.0,
        ],
    );
    let meshes = vec![MeshCounts {
        plot_index: 0,
        vertices: 3,
        triangles: 1,
        vertex_volume_node_indices: vec![Some(0), None, Some(2)],
        triangle_volume_element_indices: Vec::new(),
    }];

    let warning = field_topology_mismatch_warning(&field, &meshes)
        .expect("unmapped solver vertex should warn");

    assert!(warning.contains("structural.displacement"));
    assert!(warning.contains("render_vertex_count=3"));
}

#[test]
fn field_topology_warning_rejects_stale_solver_vertex_indices() {
    let field = AnalysisField::host_f64(
        "structural.displacement",
        AnalysisFieldLayout::vector3(ObservationQuantity::Displacement, FieldLocation::Node),
        vec![3, 3],
        vec![
            1.0, 0.0, 0.0, //
            0.0, 2.0, 0.0, //
            0.0, 0.0, 3.0,
        ],
    );
    let meshes = vec![MeshCounts {
        plot_index: 0,
        vertices: 3,
        triangles: 1,
        vertex_volume_node_indices: vec![Some(0), Some(3), Some(2)],
        triangle_volume_element_indices: Vec::new(),
    }];

    let warning = field_topology_mismatch_warning(&field, &meshes)
        .expect("stale solver vertex index should warn");

    assert!(warning.contains("structural.displacement"));
    assert!(warning.contains("render_vertex_count=3"));
}

#[test]
fn field_topology_warning_rejects_unmapped_solver_triangles() {
    let field = AnalysisField::host_f64(
        "structural.von_mises",
        AnalysisFieldLayout::scalar(ObservationQuantity::VonMisesStress, FieldLocation::Element),
        vec![2],
        vec![10.0, 42.0],
    );
    let meshes = vec![MeshCounts {
        plot_index: 0,
        vertices: 5,
        triangles: 3,
        vertex_volume_node_indices: Vec::new(),
        triangle_volume_element_indices: vec![Some(0), None, Some(1)],
    }];

    let warning = field_topology_mismatch_warning(&field, &meshes)
        .expect("unmapped solver triangle should warn");

    assert!(warning.contains("structural.von_mises"));
    assert!(warning.contains("render_triangle_count=3"));
}

#[test]
fn scalar_overlay_projects_element_values_to_boundary_triangles() {
    let field = AnalysisField::host_f64(
        "structural.von_mises",
        AnalysisFieldLayout::scalar(ObservationQuantity::VonMisesStress, FieldLocation::Element),
        vec![2],
        vec![10.0, 42.0],
    );
    let meshes = vec![MeshCounts {
        plot_index: 0,
        vertices: 5,
        triangles: 3,
        vertex_volume_node_indices: Vec::new(),
        triangle_volume_element_indices: vec![Some(0), Some(1), Some(1)],
    }];

    let overlay = scalar_overlay(&field, &meshes, AnalysisFigureGenerationOptions::default())
        .expect("element scalar field should project to boundary triangles");

    assert_eq!(overlay.location, MeshFieldLocation::Triangle);
    assert_eq!(overlay.chunks, vec![vec![10.0, 42.0, 42.0]]);
}

#[test]
fn scalar_overlay_prefers_solver_element_mapping_when_counts_match() {
    let field = AnalysisField::host_f64(
        "structural.von_mises",
        AnalysisFieldLayout::scalar(ObservationQuantity::VonMisesStress, FieldLocation::Element),
        vec![3],
        vec![10.0, 20.0, 30.0],
    );
    let meshes = vec![MeshCounts {
        plot_index: 0,
        vertices: 5,
        triangles: 3,
        vertex_volume_node_indices: Vec::new(),
        triangle_volume_element_indices: vec![Some(2), Some(0), Some(1)],
    }];

    let overlay = scalar_overlay(&field, &meshes, AnalysisFigureGenerationOptions::default())
        .expect("element scalar field should use explicit solver mapping");

    assert_eq!(overlay.location, MeshFieldLocation::Triangle);
    assert_eq!(overlay.chunks, vec![vec![30.0, 10.0, 20.0]]);
}

#[test]
fn structural_summary_figure_reports_reactions_and_metrics() {
    let fields = vec![
        AnalysisField::host_f64(
            FEA_FIELD_STRUCTURAL_REACTION_FORCE,
            AnalysisFieldLayout::vector3(ObservationQuantity::ReactionForce, FieldLocation::Node),
            vec![2, 3],
            vec![3.0, 4.0, 0.0, 0.0, 0.0, 12.0],
        ),
        AnalysisField::host_f64(
            FEA_FIELD_STRUCTURAL_REACTION_MOMENT,
            AnalysisFieldLayout::vector3(ObservationQuantity::ReactionMoment, FieldLocation::Node),
            vec![1, 3],
            vec![0.0, 0.0, 2.0],
        ),
        AnalysisField::host_f64(
            FEA_FIELD_STRUCTURAL_TOTAL_STRAIN_ENERGY,
            AnalysisFieldLayout::scalar(ObservationQuantity::StrainEnergy, FieldLocation::Global),
            vec![1],
            vec![7.5],
        ),
        AnalysisField::host_f64(
            FEA_FIELD_STRUCTURAL_RESIDUAL_NORM,
            AnalysisFieldLayout::scalar(ObservationQuantity::Residual, FieldLocation::Global),
            vec![1],
            vec![0.001],
        ),
    ];

    assert_eq!(
        vector_field_total_magnitude(&fields, FEA_FIELD_STRUCTURAL_REACTION_FORCE),
        Some(13.0)
    );
    let figure =
        structural_result_summary_figure(&fields).expect("structural summary should be generated");

    assert_eq!(figure.kind, AnalysisGeneratedFigureKind::Summary);
    assert_eq!(figure.title, "FEA structural result summary");
    assert!(figure
        .field_ids
        .iter()
        .any(|field_id| field_id == FEA_FIELD_STRUCTURAL_REACTION_FORCE));
    assert!(figure
        .field_ids
        .iter()
        .any(|field_id| field_id == FEA_FIELD_STRUCTURAL_TOTAL_STRAIN_ENERGY));
    assert!(figure
        .figure
        .plots()
        .any(|plot| matches!(plot, PlotElement::Bar(_))));
}

#[test]
fn scalar_overlay_projects_node_values_to_render_vertices() {
    let field = AnalysisField::host_f64(
        "structural.nodal_von_mises",
        AnalysisFieldLayout::scalar(ObservationQuantity::VonMisesStress, FieldLocation::Node),
        vec![4],
        vec![1.0, 2.0, 3.0, 4.0],
    );
    let meshes = vec![MeshCounts {
        plot_index: 0,
        vertices: 3,
        triangles: 1,
        vertex_volume_node_indices: vec![Some(0), Some(3), Some(1)],
        triangle_volume_element_indices: Vec::new(),
    }];

    let overlay = scalar_overlay(&field, &meshes, AnalysisFigureGenerationOptions::default())
        .expect("node scalar field should project to render vertices");

    assert_eq!(overlay.location, MeshFieldLocation::Vertex);
    assert_eq!(overlay.chunks, vec![vec![1.0, 4.0, 2.0]]);
}

#[test]
fn scalar_overlay_prefers_solver_node_mapping_when_counts_match() {
    let field = AnalysisField::host_f64(
        "structural.nodal_von_mises",
        AnalysisFieldLayout::scalar(ObservationQuantity::VonMisesStress, FieldLocation::Node),
        vec![3],
        vec![1.0, 2.0, 3.0],
    );
    let meshes = vec![MeshCounts {
        plot_index: 0,
        vertices: 3,
        triangles: 1,
        vertex_volume_node_indices: vec![Some(2), Some(0), Some(1)],
        triangle_volume_element_indices: Vec::new(),
    }];

    let overlay = scalar_overlay(&field, &meshes, AnalysisFigureGenerationOptions::default())
        .expect("node scalar field should use explicit solver mapping");

    assert_eq!(overlay.location, MeshFieldLocation::Vertex);
    assert_eq!(overlay.chunks, vec![vec![3.0, 1.0, 2.0]]);
}

#[test]
fn scalar_overlay_prefers_solver_node_mapping_for_vector_magnitude_when_counts_match() {
    let field = AnalysisField::host_f64(
        "structural.displacement",
        AnalysisFieldLayout::vector3(ObservationQuantity::Displacement, FieldLocation::Node),
        vec![3, 3],
        vec![
            1.0, 0.0, 0.0, //
            0.0, 2.0, 0.0, //
            0.0, 0.0, 3.0,
        ],
    );
    let meshes = vec![MeshCounts {
        plot_index: 0,
        vertices: 3,
        triangles: 1,
        vertex_volume_node_indices: vec![Some(2), Some(0), Some(1)],
        triangle_volume_element_indices: Vec::new(),
    }];

    let overlay = scalar_overlay(&field, &meshes, AnalysisFigureGenerationOptions::default())
        .expect("node vector magnitude should use explicit solver mapping");

    assert_eq!(overlay.location, MeshFieldLocation::Vertex);
    assert_eq!(overlay.chunks, vec![vec![3.0, 1.0, 2.0]]);
}

#[test]
fn vector_overlay_projects_node_values_to_render_vertices() {
    let field = AnalysisField::host_f64(
        "structural.displacement",
        AnalysisFieldLayout::vector3(ObservationQuantity::Displacement, FieldLocation::Node),
        vec![4, 3],
        vec![
            1.0, 0.0, 0.0, //
            0.0, 2.0, 0.0, //
            0.0, 0.0, 3.0, //
            4.0, 0.0, 0.0,
        ],
    );
    let meshes = vec![MeshCounts {
        plot_index: 0,
        vertices: 3,
        triangles: 1,
        vertex_volume_node_indices: vec![Some(0), Some(3), Some(1)],
        triangle_volume_element_indices: Vec::new(),
    }];

    let overlay = vector_overlay(&field, &meshes, AnalysisFigureGenerationOptions::default())
        .expect("node vector field should project to render vertices");

    assert_eq!(overlay.location, MeshFieldLocation::Vertex);
    assert_eq!(
        overlay.chunks,
        vec![vec![
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(4.0, 0.0, 0.0),
            Vec3::new(0.0, 2.0, 0.0)
        ]]
    );
}

#[test]
fn vector_overlay_prefers_solver_node_mapping_when_counts_match() {
    let field = AnalysisField::host_f64(
        "structural.displacement",
        AnalysisFieldLayout::vector3(ObservationQuantity::Displacement, FieldLocation::Node),
        vec![3, 3],
        vec![
            1.0, 0.0, 0.0, //
            0.0, 2.0, 0.0, //
            0.0, 0.0, 3.0,
        ],
    );
    let meshes = vec![MeshCounts {
        plot_index: 0,
        vertices: 3,
        triangles: 1,
        vertex_volume_node_indices: vec![Some(2), Some(0), Some(1)],
        triangle_volume_element_indices: Vec::new(),
    }];

    let overlay = vector_overlay(&field, &meshes, AnalysisFigureGenerationOptions::default())
        .expect("node vector field should use explicit solver mapping");

    assert_eq!(overlay.location, MeshFieldLocation::Vertex);
    assert_eq!(
        overlay.chunks,
        vec![vec![
            Vec3::new(0.0, 0.0, 3.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 2.0, 0.0)
        ]]
    );
}

#[test]
fn deformation_overlay_projects_node_values_to_render_vertices() {
    let field = AnalysisField::host_f64(
        "structural.displacement",
        AnalysisFieldLayout::vector3(ObservationQuantity::Displacement, FieldLocation::Node),
        vec![4, 3],
        vec![
            1.0, 0.0, 0.0, //
            0.0, 2.0, 0.0, //
            0.0, 0.0, 3.0, //
            4.0, 0.0, 0.0,
        ],
    );
    let meshes = vec![MeshCounts {
        plot_index: 0,
        vertices: 3,
        triangles: 1,
        vertex_volume_node_indices: vec![Some(0), Some(3), Some(1)],
        triangle_volume_element_indices: Vec::new(),
    }];
    let figure = render_topology_figure(
        &simple_render_topology(),
        "solver mesh",
        AnalysisFigureGenerationOptions::default(),
    )
    .expect("solver topology should render");

    let overlay = deformation_overlay(
        &field,
        &meshes,
        &figure,
        AnalysisFigureGenerationOptions::default(),
    )
    .expect("node vector field should project to render deformation");

    assert_eq!(
        overlay.chunks,
        vec![vec![
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(4.0, 0.0, 0.0),
            Vec3::new(0.0, 2.0, 0.0)
        ]]
    );
}

#[test]
fn deformation_overlay_prefers_solver_node_mapping_when_counts_match() {
    let field = AnalysisField::host_f64(
        "structural.displacement",
        AnalysisFieldLayout::vector3(ObservationQuantity::Displacement, FieldLocation::Node),
        vec![3, 3],
        vec![
            1.0, 0.0, 0.0, //
            0.0, 2.0, 0.0, //
            0.0, 0.0, 3.0,
        ],
    );
    let meshes = vec![MeshCounts {
        plot_index: 0,
        vertices: 3,
        triangles: 1,
        vertex_volume_node_indices: vec![Some(2), Some(0), Some(1)],
        triangle_volume_element_indices: Vec::new(),
    }];
    let figure = render_topology_figure(
        &simple_render_topology(),
        "solver mesh",
        AnalysisFigureGenerationOptions::default(),
    )
    .expect("solver topology should render");

    let overlay = deformation_overlay(
        &field,
        &meshes,
        &figure,
        AnalysisFigureGenerationOptions::default(),
    )
    .expect("node vector field should use explicit solver deformation mapping");

    assert_eq!(
        overlay.chunks,
        vec![vec![
            Vec3::new(0.0, 0.0, 3.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 2.0, 0.0)
        ]]
    );
}
