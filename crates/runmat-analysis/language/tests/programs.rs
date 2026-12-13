mod support;

use runmat_analysis_language::*;
use support::{source_module, TestHost};

// witness: FEA-AUTHORING-LANGUAGE-002/typed_expressions @
//   shared_infrastructure/mesh_independent/source_check;
//   boundary: Constructed geometry source with local/default quantity typing and one
//   node-displacement output; source checking only.
#[test]
fn compiler_checks_inputs_defaults_locals_and_outputs_as_one_program() {
    let source = r#"
geometry part {
    construct {
        feature body = box(width = 1 m, depth = 1 m, height = 1 m)
        result = feature.body
    }
}
mesh part on geometry.part {
    tetrahedra {
        order = linear
        target_size = 0.1 m
        maximum_deviation = 0.01 m
    }
}
model structure {
}
study load_study {
    geometry = geometry.part
    mesh = mesh.part
    model = model.structure
    input load : force {
        default = 1 kN
        minimum = 0 N
        maximum = 5 kN
    }
    let doubled = 2 * input.load
    analysis solve {
        structural static {
        }
    }
    output displacement = analysis.solve.field.node.displacement
}
"#;
    let host = TestHost::default().with_module(
        "project/library.module",
        "material library_material = {\n    mass_density = 1 kg/m^3\n}\n",
        2,
    );
    let program = FeaCompiler::new(&host).check(CheckRequest {
        modules: ModuleGraphRequest {
            source_root: LogicalSourcePath::new("project").unwrap(),
            root: source_module("project/main.fea", source, 1),
        },
    });

    assert!(
        program.is_valid(),
        "graph={:#?}\nbinding={:#?}\nsemantic={:#?}",
        program.bound.graph.diagnostics,
        program.bound.diagnostics,
        program.diagnostics
    );
    let declaration = program
        .declarations
        .iter()
        .find(|((_, key), _)| key.kind == FeaSymbolKind::Study)
        .map(|(_, declaration)| declaration)
        .unwrap();
    let input = &declaration.inputs["load"];
    assert_eq!(
        input.value_type,
        FeaType::Quantity((PhysicalDimension::FORCE).into())
    );
    assert!(!input.required);
    assert_eq!(
        declaration.outputs["displacement"],
        FeaType::Field(FeaFieldType {
            value: Box::new(FeaType::Vector {
                element: Box::new(FeaType::Quantity(
                    runmat_types::physical::DynamicDimension::try_new(
                        PhysicalDimension::LENGTH,
                        Some(runmat_types::physical::QuantityKind::Displacement),
                    )
                    .unwrap(),
                )),
                length: Some(3),
            }),
            location: Some(runmat_analysis_core::FieldLocation::Node),
            quantity: Some(runmat_analysis_core::ObservationQuantity::Displacement),
        })
    );
}

// witness: FEA-AUTHORING-LANGUAGE-002/typed_expressions @
//   shared_infrastructure/mesh_independent/source_check;
//   boundary: Wrong dimension and duplicate-output diagnostic fixtures, not all invalid contracts.
#[test]
fn compiler_rejects_wrong_input_defaults_and_duplicate_outputs() {
    let source = r#"
study invalid {
    input load : force = 1 s
    output result = input.load
    output result = 2 s
    analysis solve {
        structural static {
        }
    }
}
"#;
    let host = TestHost::default();
    let program = FeaCompiler::new(&host).check(CheckRequest {
        modules: ModuleGraphRequest {
            source_root: LogicalSourcePath::new("project").unwrap(),
            root: source_module("project/main.fea", source, 1),
        },
    });
    let codes = program
        .diagnostics
        .iter()
        .map(|diagnostic| diagnostic.code.as_str())
        .collect::<Vec<_>>();
    assert!(codes.contains(&"fea.semantic.input_value_type"));
    assert!(codes.contains(&"fea.semantic.duplicate_output"));
    assert!(!program.is_valid());
}

#[test]
fn model_header_region_parameters_are_required_and_strongly_typed() {
    let source = "model bracket(region body : region<solid>, region pad : region<face>) {\n}\n";
    let host = TestHost::default();
    let program = FeaCompiler::new(&host).check(CheckRequest {
        modules: ModuleGraphRequest {
            source_root: LogicalSourcePath::new("project").unwrap(),
            root: source_module("project/main.fea", source, 1),
        },
    });
    assert!(program.is_valid(), "{:#?}", program.diagnostics);
    let declaration = program.declarations.values().next().unwrap();
    assert_eq!(
        declaration.inputs["body"].value_type,
        FeaType::Region(FeaTopologyRole::Solid)
    );
    assert_eq!(
        declaration.inputs["pad"].value_type,
        FeaType::Region(FeaTopologyRole::Face)
    );
    assert!(declaration.inputs.values().all(|input| input.required));
}

// witness: FEA-AUTHORING-COMPILER-002/type_and_unit_pass @
//   shared_infrastructure/mesh_independent/source_check; coverage: partial;
//   boundary: Declaration calls must bind every typed model input with the right type;
//   dimensioned-literal and operation-overload checks are covered by other tests.
#[test]
fn declaration_calls_require_every_typed_model_input() {
    let valid = r#"
import { steel } from "./materials.module"

geometry part {
    construct {
        feature body = box(width = 1 m, depth = 1 m, height = 1 m)
        result = feature.body
    }
    region body : solid {
        select result
        expect exactly_one
    }
}

mesh part on geometry.part {
    tetrahedra {
        order = linear
        target_size = 0.1 m
        maximum_deviation = 0.01 m
    }
}
model bracket(region body : region<solid>) {
    input body_material : material
}
study solve {
    geometry = geometry.part
    mesh = mesh.part
    model = model.bracket(
        body = geometry.part.region.body,
        body_material = material.steel,
    )
    analysis static_case {
        structural static {
        }
    }
}
"#;
    let host = TestHost::default().with_module(
        "project/materials.module",
        "material steel = {\n    mass_density = 7850 kg/m^3\n}\n",
        3,
    );
    let program = FeaCompiler::new(&host).check(CheckRequest {
        modules: ModuleGraphRequest {
            source_root: LogicalSourcePath::new("project").unwrap(),
            root: source_module("project/main.fea", valid, 1),
        },
    });
    assert!(program.is_valid(), "{:#?}", program.diagnostics);

    let missing = valid.replace("        body = geometry.part.region.body,\n", "");
    let program = FeaCompiler::new(&host).check(CheckRequest {
        modules: ModuleGraphRequest {
            source_root: LogicalSourcePath::new("project").unwrap(),
            root: source_module("project/main.fea", &missing, 2),
        },
    });
    assert!(program
        .diagnostics
        .iter()
        .any(|diagnostic| { diagnostic.code == "fea.semantic.declaration_arguments" }));
    assert!(!program.is_valid());
}

#[test]
fn material_capabilities_lower_with_canonical_si_values() {
    let materials = r#"/// Structural steel
material steel = {
    mass_density = 7850 kg/m^3
    elastic = {
        youngs_modulus = 200 GPa
        poisson_ratio = 0.3
    }
}
"#;
    let source = "import { steel } from \"./materials.module\"\n";
    let host = TestHost::default().with_module("project/materials.module", materials, 2);
    let program = FeaCompiler::new(&host).check(CheckRequest {
        modules: ModuleGraphRequest {
            source_root: LogicalSourcePath::new("project").unwrap(),
            root: source_module("project/main.fea", source, 1),
        },
    });
    assert!(program.is_valid(), "{:#?}", program.diagnostics);
    let ((module, _), material) = program.materials.iter().next().unwrap();
    assert_eq!(module.as_str(), "project/materials.module");
    assert_eq!(material.material_id, "steel");
    assert_eq!(
        material
            .mass_density_kg_per_m3
            .map(|quantity| quantity.canonical_value()),
        Some(7850.0)
    );
    let mechanical = material.require_mechanical().unwrap();
    assert_eq!(mechanical.youngs_modulus_pa.canonical_value(), 200.0e9);
    assert_eq!(mechanical.poisson_ratio.canonical_value(), 0.3);
}

// witness: FEA-AUTHORING-COMPILER-002/physical_lowering @
//   shared_infrastructure/mesh_independent/source_check; coverage: partial;
//   boundary: Material lowering rejects unknown members instead of dropping them; loads,
//   constraints, interfaces and signals lowering are not covered here.
#[test]
fn material_lowering_rejects_unknown_members_instead_of_dropping_them() {
    let materials = r#"material steel = {
    mass_density = 7850 kg/m^3
    mechanical = {
        youngs_modulus = 200 GPa
        poisson_ratio = 0.3
    }
}
"#;
    let source = "import { steel } from \"./materials.module\"\n";
    let host = TestHost::default().with_module("project/materials.module", materials, 2);
    let program = FeaCompiler::new(&host).check(CheckRequest {
        modules: ModuleGraphRequest {
            source_root: LogicalSourcePath::new("project").unwrap(),
            root: source_module("project/main.fea", source, 1),
        },
    });
    assert!(!program.is_valid());
    let unknown = program
        .bound
        .graph
        .diagnostics
        .iter()
        .find(|diagnostic| diagnostic.code == "lang.module.material.unknown_field")
        .expect("the module reader names the unknown field");
    assert_eq!(
        unknown.location.as_ref().unwrap().path.as_str(),
        "project/materials.module"
    );
    assert!(unknown.message.contains("has no field `mechanical`"));
    assert!(program.materials.is_empty());
}

// witness: FEA-AUTHORING-GEOMETRY-002/mesh_source_alternatives @
//   shared_infrastructure/mesh_independent/source_check; coverage: partial;
//   boundary: A mesh request binds geometry and lowers its units into canonical settings; the
//   reference-an-existing-mesh alternative is not asserted.
#[test]
fn mesh_request_binds_geometry_and_lowers_units_into_canonical_settings() {
    let source = r#"
geometry bracket_geometry {
    construct {
        feature body = box(width = 1 m, depth = 1 m, height = 1 m)
        result = feature.body
    }
}
mesh bracket_mesh on geometry.bracket_geometry {
    tetrahedra {
        order = quadratic
        target_size = 5 mm
        maximum_deviation = 0.05 mm
        maximum_grading_ratio = 1.4
        deterministic_seed = 17
    }
}
"#;
    let program = FeaCompiler::new(&TestHost::default()).check(CheckRequest {
        modules: ModuleGraphRequest {
            source_root: LogicalSourcePath::new("project").unwrap(),
            root: source_module("project/main.fea", source, 1),
        },
    });
    assert!(program.is_valid(), "{:#?}", program.diagnostics);
    let mesh = program.meshes.values().next().unwrap();
    assert_eq!(mesh.mesh_id, "bracket_mesh");
    assert_eq!(mesh.geometry.module_path, "project/main.fea");
    assert_eq!(mesh.geometry.geometry_id, "bracket_geometry");
    assert_eq!(
        mesh.settings.element_order,
        runmat_meshing_core::ElementOrder::Tet10
    );
    assert_eq!(mesh.settings.target_edge_length_m.canonical_value(), 0.005);
    assert_eq!(
        mesh.settings.maximum_chordal_deviation_m.canonical_value(),
        0.00005
    );
    assert_eq!(mesh.settings.maximum_grading_ratio, 1.4);
    assert_eq!(mesh.settings.deterministic_seed, 17);
}

#[test]
fn mesh_request_rejects_invalid_physical_settings_and_wrong_target_namespace() {
    let source = r#"
import { steel } from "./materials.module"

geometry part {
    construct {
        feature body = box(width = 1 m, depth = 1 m, height = 1 m)
        result = feature.body
    }
}
mesh wrong_target on material.steel {
    tetrahedra {
        order = linear
        target_size = 5 mm
        maximum_deviation = 0.05 mm
    }
}
mesh incomplete on geometry.part {
    tetrahedra {
        order = linear
        target_size = 5 s
    }
}
"#;
    let host = TestHost::default().with_module(
        "project/materials.module",
        "material steel = { mass_density = 1 kg/m^3 }\n",
        2,
    );
    let program = FeaCompiler::new(&host).check(CheckRequest {
        modules: ModuleGraphRequest {
            source_root: LogicalSourcePath::new("project").unwrap(),
            root: source_module("project/main.fea", source, 1),
        },
    });
    assert!(!program.is_valid());
    assert!(program.meshes.is_empty());
    assert!(program.diagnostics.iter().any(|diagnostic| {
        diagnostic.code == "fea.semantic.mesh" && diagnostic.message.contains("geometry` namespace")
    }));
    assert!(!program.diagnostics.iter().any(|diagnostic| {
        diagnostic.code == "fea.semantic.mesh"
            && diagnostic.message.contains("requires `maximum_deviation`")
    }));
    assert!(program.diagnostics.iter().any(|diagnostic| {
        diagnostic.code == "fea.semantic.mesh"
            && diagnostic.message == "target size needs a unit of length such as m; s measures time"
            && diagnostic.label.as_deref() == Some("expected m")
    }));
}

#[test]
fn material_lowering_rejects_empty_and_dimensionally_wrong_capabilities() {
    let materials = r#"material empty = {}
material invalid = {
    elastic = {
        youngs_modulus = 200 m
        poisson_ratio = 0.3
    }
}
"#;
    let source = "import { empty, invalid } from \"./materials.module\"\n";
    let host = TestHost::default().with_module("project/materials.module", materials, 2);
    let program = FeaCompiler::new(&host).check(CheckRequest {
        modules: ModuleGraphRequest {
            source_root: LogicalSourcePath::new("project").unwrap(),
            root: source_module("project/main.fea", source, 1),
        },
    });
    assert!(!program.is_valid());
    assert!(program.bound.graph.diagnostics.iter().any(|diagnostic| {
        diagnostic.code == "lang.module.material.invalid"
            && diagnostic.message
                == "youngs modulus needs a unit of force per area such as Pa; m measures length"
    }));
    assert!(program.materials.is_empty());
}

#[test]
fn imported_geometry_inspection_is_path_confined_and_retained() {
    let source = r#"
geometry part {
    file = "./geometry/part.step"
    units = mm
    region body : solid {
        select persistent_id "persistent-entity:sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
        expect exactly_one
    }
    region mounting_faces : face {
        select tag "mount"
        expect one_or_more
    }
}

"#;
    let host = TestHost::default().with_named_geometry(
        "project/geometry/part.step",
        8,
        &[("solid", "Part body")],
    );
    let program = FeaCompiler::new(&host).check(CheckRequest {
        modules: ModuleGraphRequest {
            source_root: LogicalSourcePath::new("project").unwrap(),
            root: source_module("project/main.fea", source, 1),
        },
    });
    assert!(program.is_valid(), "{:#?}", program.diagnostics);
    let inspection = program.geometry_inspections.values().next().unwrap();
    assert_eq!(
        inspection.source_path.as_str(),
        "project/geometry/part.step"
    );
    assert_eq!(inspection.facts.content_digest, SourceDigest([8; 32]));
    assert!(inspection
        .facts
        .capabilities
        .contains(&GeometryInspectionCapability::PersistentIds));
    let geometry = program.geometries.values().next().unwrap();
    assert_eq!(geometry.geometry_id, "part");
    assert_eq!(geometry.regions.len(), 2);
    assert_eq!(
        geometry.regions[1].role,
        runmat_geometry_core::GeometryRegionRole::Face
    );
    assert_eq!(
        geometry.regions[1].cardinality,
        runmat_geometry_core::GeometryRegionCardinality::OneOrMore
    );
}

// witness: FEA-AUTHORING-GEOMETRY-002/inspected_selector_semantics @
//   shared_infrastructure/mesh_independent/source_check; coverage: partial;
//   boundary: Name selectors must match names the inspected source carries; tag and id selector
//   forms are covered elsewhere.
// witness: FEA-AUTHORING-GEOMETRY-002/selector_inspection @
//   shared_infrastructure/mesh_independent/source_check; coverage: partial;
//   boundary: Selection by name resolves only against imported metadata; the interactive view
//   exposure is not covered.
#[test]
fn name_selectors_must_match_names_the_source_carries() {
    let source = r#"
geometry part {
    file = "./geometry/part.step"
    units = mm
    interfaces = shared
    region body : solid { select name "Part body"; expect exactly_one }
    region fixed : face { select name "Fixed edn"; expect exactly_one }
}
"#;
    let host = TestHost::default().with_named_geometry(
        "project/geometry/part.step",
        8,
        &[
            ("solid", "Part body"),
            ("face", "Fixed end"),
            ("face", "Loaded end"),
        ],
    );
    let program = FeaCompiler::new(&host).check(CheckRequest {
        modules: ModuleGraphRequest {
            source_root: LogicalSourcePath::new("project").unwrap(),
            root: source_module("project/main.fea", source, 1),
        },
    });
    let messages = program
        .diagnostics
        .iter()
        .map(|diagnostic| diagnostic.message.clone())
        .collect::<Vec<_>>();
    assert_eq!(messages.len(), 1, "{messages:#?}");
    assert!(messages[0].contains("\"Fixed edn\""), "{}", messages[0]);
    assert!(
        messages[0].contains("\"Fixed end\", \"Loaded end\""),
        "{}",
        messages[0]
    );
}

// witness: FEA-AUTHORING-GEOMETRY-002/inspected_selector_semantics @
//   shared_infrastructure/mesh_independent/source_check; coverage: partial;
//   boundary: Edge and vertex name selectors are checked against the edge and vertex names the
//   inspected source carries, like face and solid names.
#[test]
fn edge_and_vertex_name_selectors_must_match_names_the_source_carries() {
    let source = r#"
geometry frame {
    file = "./geometry/frame.step"
    units = mm
    region girder : edge { select name "Girder"; expect exactly_one }
    region base : vertex { select name "Left base"; expect exactly_one }
    region brace : edge { select name "Brace"; expect exactly_one }
    region apex : vertex { select name "Apex"; expect exactly_one }
}
"#;
    let host = TestHost::default().with_named_geometry(
        "project/geometry/frame.step",
        8,
        &[
            ("edge", "Girder"),
            ("edge", "Ground"),
            ("vertex", "Left base"),
            ("face", "Apex"),
        ],
    );
    let program = FeaCompiler::new(&host).check(CheckRequest {
        modules: ModuleGraphRequest {
            source_root: LogicalSourcePath::new("project").unwrap(),
            root: source_module("project/main.fea", source, 1),
        },
    });
    let messages = program
        .diagnostics
        .iter()
        .map(|diagnostic| diagnostic.message.clone())
        .collect::<Vec<_>>();
    assert_eq!(messages.len(), 2, "{messages:#?}");
    assert!(
        messages[0].contains("selects edge name \"Brace\"")
            && messages[0].contains("named edges: \"Girder\", \"Ground\""),
        "{}",
        messages[0]
    );
    // A face name never satisfies a vertex selector.
    assert!(
        messages[1].contains("selects vertex name \"Apex\"")
            && messages[1].contains("named vertices: \"Left base\""),
        "{}",
        messages[1]
    );
}

#[test]
fn shared_interfaces_reach_the_imported_geometry_definition() {
    let source = r#"
geometry cell {
    file = "./geometry/cell.step"
    units = mm
    interfaces = shared
    region air : solid { select name "Air"; expect one_or_more }
}
"#;
    let host = TestHost::default().with_named_geometry(
        "project/geometry/cell.step",
        8,
        &[("solid", "Air")],
    );
    let program = FeaCompiler::new(&host).check(CheckRequest {
        modules: ModuleGraphRequest {
            source_root: LogicalSourcePath::new("project").unwrap(),
            root: source_module("project/main.fea", source, 1),
        },
    });
    assert!(program.is_valid(), "{:#?}", program.diagnostics);
    let geometry = program.geometries.values().next().unwrap();
    let runmat_geometry_core::GeometryDefinitionSource::Imported(imported) = &geometry.source
    else {
        panic!("expected imported geometry");
    };
    assert!(imported.shared_interfaces);
}

// witness: FEA-AUTHORING-COMPILER-002/geometry_lowering @
//   shared_infrastructure/mesh_independent/source_check; coverage: partial;
//   boundary: Constructed and derived geometry lower parameterized feature graphs.
#[test]
fn constructed_and_derived_geometry_lower_parameterized_feature_graphs() {
    let source = r#"
geometry bracket {
    input width : length = 80 mm
    input thickness : length = 8 mm
    construct {
        feature stock = box(
            width = input.width,
            depth = input.thickness,
            height = 50 mm,
        )
        feature hole = cylinder(
            radius = 5 mm,
            height = input.thickness,
            axis = global([0, 1, 0]),
            origin = [15, 0, 15] mm,
        )
        feature finished = subtract(feature.stock, feature.hole)
        result = feature.finished
    }
    region body : solid {
        select result
        expect exactly_one
    }
}

geometry relieved from geometry.bracket {
    derive {
        feature relief = cylinder(
            radius = 8 mm,
            height = 8 mm,
            axis = global([0, 1, 0]),
            origin = [50, 0, 25] mm,
        )
        result = subtract(source.result, feature.relief)
    }
}
"#;
    let program = FeaCompiler::new(&TestHost::default()).check(CheckRequest {
        modules: ModuleGraphRequest {
            source_root: LogicalSourcePath::new("project").unwrap(),
            root: source_module("project/main.fea", source, 1),
        },
    });
    assert!(program.is_valid(), "{:#?}", program.diagnostics);
    let bracket = program
        .geometries
        .iter()
        .find(|((_, key), _)| key.name == "bracket")
        .map(|(_, geometry)| geometry)
        .unwrap();
    assert_eq!(bracket.parameters.len(), 2);
    let runmat_geometry_core::GeometryDefinitionSource::Constructed(graph) = &bracket.source else {
        panic!("expected constructed geometry");
    };
    assert_eq!(graph.features.len(), 3);
    let relieved = program
        .geometries
        .iter()
        .find(|((_, key), _)| key.name == "relieved")
        .map(|(_, geometry)| geometry)
        .unwrap();
    let runmat_geometry_core::GeometryDefinitionSource::Derived(derived) = &relieved.source else {
        panic!("expected derived geometry");
    };
    assert_eq!(derived.source.geometry_id, "bracket");
    assert_eq!(derived.source.module_path, "project/main.fea");
    assert_eq!(derived.graph.result.0, "result");
}

// witness: FEA-AUTHORING-COMPILER-002/geometry_lowering @
//   shared_infrastructure/mesh_independent/source_check; coverage: partial;
//   boundary: Generated geometry freezes imported-function provenance and typed arguments;
//   constructed, derived and file-import lowering are other cases.
// witness: FEA-AUTHORING-GEOMETRY-002/generated_geometry @
//   shared_infrastructure/mesh_independent/source_check; coverage: partial;
//   boundary: Generated geometry freezes imported-function provenance and typed arguments at check.
#[test]
fn generated_geometry_freezes_function_provenance_and_typed_arguments() {
    let source = r#"
import { makeBracket } from "./makeBracket.m"

geometry bracket {
    input width : length = 80 mm
    input depth : length = 20 mm
    generated by makeBracket {
        arguments {
            depth = input.depth
            width = input.width
        }
    }
    region body : solid {
        select output.region.body
        expect exactly_one
    }
}
"#;
    let width = runmat_types::OperationParameter {
        name: "width".to_string(),
        value: runmat_types::OperationTypePattern::Quantity(
            runmat_types::physical::DynamicDimension::from(runmat_types::PhysicalDimension::LENGTH),
        ),
        arity: runmat_types::OperationParameterArity::Required,
        default: None,
    };
    let depth = runmat_types::OperationParameter {
        name: "depth".to_string(),
        value: runmat_types::OperationTypePattern::Quantity(
            runmat_types::physical::DynamicDimension::from(runmat_types::PhysicalDimension::LENGTH),
        ),
        arity: runmat_types::OperationParameterArity::Required,
        default: None,
    };
    let host = TestHost::default().with_function(
        "project/makeBracket.m",
        "makeBracket",
        vec![width, depth],
        vec![runmat_types::OperationTypePattern::Analysis(
            runmat_types::AnalysisValueType::Geometry,
        )],
    );
    let program = FeaCompiler::new(&host).check(CheckRequest {
        modules: ModuleGraphRequest {
            source_root: LogicalSourcePath::new("project").unwrap(),
            root: source_module("project/main.fea", source, 1),
        },
    });
    assert!(program.is_valid(), "{:#?}", program.diagnostics);
    let geometry = program.geometries.values().next().unwrap();
    let runmat_geometry_core::GeometryDefinitionSource::Generated(generated) = &geometry.source
    else {
        panic!("expected generated geometry");
    };
    assert_eq!(generated.module_path, "project/makeBracket.m");
    assert_eq!(generated.function, "makeBracket");
    assert_eq!(generated.arguments[0].parameter, "width");
    assert_eq!(generated.arguments[1].parameter, "depth");
}

#[test]
fn geometry_feature_operations_reject_wrong_dimensions_and_duplicate_results() {
    let source = r#"
geometry invalid {
    construct {
        feature stock = box(width = 1 s, depth = 1 m, height = 1 m)
        result = feature.stock
        result = feature.stock
    }
}
"#;
    let program = FeaCompiler::new(&TestHost::default()).check(CheckRequest {
        modules: ModuleGraphRequest {
            source_root: LogicalSourcePath::new("project").unwrap(),
            root: source_module("project/main.fea", source, 1),
        },
    });
    assert!(!program.is_valid());
    assert!(program.diagnostics.iter().any(|diagnostic| {
        diagnostic.code == "fea.semantic.no_matching_overload"
            || diagnostic.message.contains("more than once")
    }));
    assert!(program.geometries.is_empty());
}

#[test]
fn derived_geometry_rejects_self_lineage() {
    let source = r#"
geometry recursive from geometry.recursive {
    derive {
        feature cut = cylinder(
            radius = 1 mm,
            height = 1 mm,
            axis = global([0, 0, 1]),
            origin = [0, 0, 0] mm,
        )
        result = subtract(source.result, feature.cut)
    }
}
"#;
    let program = FeaCompiler::new(&TestHost::default()).check(CheckRequest {
        modules: ModuleGraphRequest {
            source_root: LogicalSourcePath::new("project").unwrap(),
            root: source_module("project/main.fea", source, 1),
        },
    });
    assert!(!program.is_valid());
    assert!(program
        .diagnostics
        .iter()
        .any(|diagnostic| diagnostic.message.contains("cannot derive from itself")));
    assert!(program.geometries.is_empty());
}

#[test]
fn mesh_requests_resolve_omitted_settings_from_mesher_defaults() {
    for body in ["", "tetrahedra {}", "tetrahedra { order = quadratic }"] {
        let source = format!(
            r#"
geometry part {{
    construct {{
        feature body = box(width = 1 m, depth = 1 m, height = 1 m)
        result = feature.body
    }}
}}
mesh volume on geometry.part {{ {body} }}
"#
        );
        let program = FeaCompiler::new(&TestHost::default()).check(CheckRequest {
            modules: ModuleGraphRequest {
                source_root: LogicalSourcePath::new("project").unwrap(),
                root: source_module("project/main.fea", &source, 1),
            },
        });
        assert!(program.is_valid(), "{:#?}", program.diagnostics);
        let settings = &program.meshes.values().next().unwrap().settings;
        let defaults = runmat_meshing_core::MeshingRequestSettings::default();
        // A constructed geometry has no measured extent at check time.
        let sizes = runmat_meshing_core::resolve_mesh_sizes(None, None, None);
        assert_eq!(
            settings.target_edge_length_m.canonical_value(),
            sizes.target_edge_length_m
        );
        assert_eq!(
            settings.maximum_chordal_deviation_m.canonical_value(),
            sizes.maximum_chordal_deviation_m
        );
        assert_eq!(
            settings.element_order,
            if body.contains("quadratic") {
                runmat_meshing_core::ElementOrder::Tet10
            } else {
                defaults.element_order
            }
        );
    }
}

#[test]
fn omitted_mesh_sizes_scale_with_the_imported_geometry() {
    let check = |extent_m: [f64; 3], body: &str| {
        let mut host = TestHost::default().with_geometry("project/geometry/part.step", 8);
        host = host.with_geometry_extent("project/geometry/part.step", extent_m);
        let source = format!(
            r#"
geometry part {{
    file = "./geometry/part.step"
    units = mm
}}
mesh volume on geometry.part {{ tetrahedra {{ {body} }} }}
"#
        );
        let program = FeaCompiler::new(&host).check(CheckRequest {
            modules: ModuleGraphRequest {
                source_root: LogicalSourcePath::new("project").unwrap(),
                root: source_module("project/main.fea", &source, 1),
            },
        });
        assert!(program.is_valid(), "{:#?}", program.diagnostics);
        let settings = &program.meshes.values().next().unwrap().settings;
        (
            settings.target_edge_length_m.canonical_value(),
            settings.maximum_chordal_deviation_m.canonical_value(),
        )
    };
    let (target, deviation) = check([0.09, 0.012, 0.012], "");
    assert_eq!(target, 0.0046);
    assert!((deviation - target / 20.0).abs() < 1e-18);
    // The same shape at ten times the size takes ten times the default sizes.
    let (large_target, large_deviation) = check([0.9, 0.12, 0.12], "");
    assert!((large_target - 10.0 * target).abs() < 1e-15);
    assert!((large_deviation - 10.0 * deviation).abs() < 1e-15);
    // Authored sizes keep their values; an authored target alone sets the deviation.
    let (authored_target, authored_deviation) = check(
        [0.9, 0.12, 0.12],
        "target_size = 2 mm; maximum_deviation = 0.01 mm",
    );
    assert!((authored_target - 0.002).abs() < 1e-15);
    assert!((authored_deviation - 0.00001).abs() < 1e-18);
    let (_, target_only_deviation) = check([0.9, 0.12, 0.12], "target_size = 2 mm");
    assert!((target_only_deviation - 0.0001).abs() < 1e-18);
}
