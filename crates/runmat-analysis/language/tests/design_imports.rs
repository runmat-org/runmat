//! A geometry names a RunMat MCAD part or assembly through an import and `design = <name>`.

mod support;

use runmat_analysis_language::*;
use support::{source_module, TestHost};

const ARM_PART: &str = "part arm_study {\n}\n";

/// The design file, and the inspection of the geometry it regenerates to (millimeters, a solid
/// named `arm`).
fn host() -> TestHost {
    let inspection = GeometryInspection {
        preview_extent_m: None,
        preview_measure: None,
        unit_evidence: runmat_geometry_core::physical::LengthUnitEvidence::Declared {
            contexts: vec![runmat_geometry_core::physical::LengthUnitDeclaration {
                context: "regenerated design".into(),
                source_symbol: "mm".into(),
                unit: runmat_geometry_core::LengthUnit::Millimeter,
            }],
        },
        shared_faces: Default::default(),
        shared_names: Default::default(),
        closing_line_notice: None,
        content_digest: SourceDigest([6; 32]),
        topology_digest: SourceDigest([7; 32]),
        capabilities: vec![
            GeometryInspectionCapability::Topology,
            GeometryInspectionCapability::PersistentIds,
            GeometryInspectionCapability::AuthoredNames,
        ],
        exchange: None,
        resolved_units: Some(runmat_geometry_core::LengthUnit::Millimeter),
        authored_names: std::collections::BTreeMap::from([(
            "solid".to_string(),
            vec!["arm".to_string()],
        )]),
    };
    TestHost::default()
        .with_module("project/parts/arm_study.part", ARM_PART, 5)
        .with_geometry_inspection("project/parts/arm_study.part", inspection)
}

fn check(host: &TestHost, source: &str) -> CheckedFeaProgram {
    FeaCompiler::new(host).check(CheckRequest {
        modules: ModuleGraphRequest {
            source_root: LogicalSourcePath::new("project").unwrap(),
            root: source_module("project/study.fea", source, 1),
        },
    })
}

fn diagnostics(checked: &CheckedFeaProgram) -> Vec<(String, String)> {
    checked
        .bound
        .graph
        .diagnostics
        .iter()
        .chain(&checked.bound.diagnostics)
        .chain(&checked.diagnostics)
        .map(|diagnostic| (diagnostic.code.clone(), diagnostic.message.clone()))
        .collect()
}

fn has(checked: &CheckedFeaProgram, code: &str, message: &str) -> bool {
    diagnostics(checked)
        .iter()
        .any(|(c, m)| c == code && m == message)
}

const STUDY: &str = r#"import { arm_study } from "./parts/arm_study.part"

geometry arm {
    design = arm_study
    region body : solid { select name "arm"; expect exactly_one }
}
"#;

#[test]
fn a_design_import_names_the_file_the_geometry_reads() {
    let host = host();
    let checked = check(&host, STUDY);
    assert!(
        diagnostics(&checked).is_empty(),
        "{:#?}",
        diagnostics(&checked)
    );
    let design = LogicalSourcePath::new("project/parts/arm_study.part").unwrap();
    let study = LogicalSourcePath::new("project/study.fea").unwrap();
    let inspection = &checked.geometry_inspections[&(study.clone(), "arm".to_string())];
    assert_eq!(inspection.source_path, design);
    let definition = checked
        .geometries
        .values()
        .next()
        .expect("the geometry lowers");
    let runmat_geometry_core::GeometryDefinitionSource::Imported(imported) = &definition.source
    else {
        panic!("an imported geometry: {definition:#?}");
    };
    assert_eq!(imported.logical_path, "project/parts/arm_study.part");
    assert_eq!(
        imported.format,
        runmat_geometry_core::GeometrySourceFormat::Step
    );
    assert_eq!(imported.authored_units, None);
    // The design file is a dependency; its text stays out of the module digests.
    let dependencies = checked.bound.graph.source_dependencies().unwrap();
    assert!(dependencies.contains(&design), "{dependencies:?}");
    assert!(!checked.bound.graph.source_digests().contains_key(&design));
    assert_eq!(
        checked.bound.graph.designs[&design].declared_name(),
        Some("arm_study")
    );
    // The `design =` value is a use of the import, for references and go-to-definition.
    assert!(checked.bound.symbol_uses.iter().any(|usage| {
        usage.target_module == design
            && usage.target
                == FeaSymbolKey {
                    kind: FeaSymbolKind::Design,
                    name: "arm_study".to_string(),
                }
    }));
}

#[test]
fn an_alias_names_the_design_locally() {
    let host = host();
    let source = STUDY
        .replace("{ arm_study }", "{ arm_study as arm }")
        .replace("design = arm_study", "design = arm");
    let checked = check(&host, &source);
    assert!(
        diagnostics(&checked).is_empty(),
        "{:#?}",
        diagnostics(&checked)
    );
    assert_eq!(checked.geometries.len(), 1);
}

#[test]
fn a_file_path_to_a_design_names_the_import_to_write() {
    let host = host().with_module("project/parts/old.part", "part arm_study {\n}\n", 7);
    // The 0.7.2 form, built so the 0.7.4 converter leaves it as written.
    let old_form = |path: &str| format!("geometry arm {{\n    {} = \"{path}\"\n}}\n", "file");
    let checked = check(&host, &old_form("./parts/old.part"));
    // The declared name, read from the file.
    assert!(
        has(
            &checked,
            "fea.binding.design_file",
            "write `import { arm_study } from \"./parts/old.part\"` and `design = arm_study` in place of `file = \"./parts/old.part\"`",
        ),
        "{:#?}",
        diagnostics(&checked)
    );
    // The file stem, when the file can't be read.
    let checked = check(&host, &old_form("./parts/missing-arm.assembly"));
    assert!(
        has(
            &checked,
            "fea.binding.design_file",
            "write `import { missing_arm } from \"./parts/missing-arm.assembly\"` and `design = missing_arm` in place of `file = \"./parts/missing-arm.assembly\"`",
        ),
        "{:#?}",
        diagnostics(&checked)
    );
}

#[test]
fn the_listed_name_must_be_the_declared_design() {
    let host = host();
    let source = STUDY
        .replace("{ arm_study }", "{ arm as a }")
        .replace("design = arm_study", "design = a");
    let checked = check(&host, &source);
    assert!(
        has(
            &checked,
            "fea.binding.design_name_mismatch",
            "`./parts/arm_study.part` declares part `arm_study`, not `arm`: write `import { arm_study as a } from \"./parts/arm_study.part\"`",
        ),
        "{:#?}",
        diagnostics(&checked)
    );
}

#[test]
fn design_names_only_an_imported_design() {
    let host = host();
    let source = "geometry other {\n    file = \"./other.step\"\n}\n\ngeometry arm {\n    design = other\n}\n";
    let checked = check(&host, source);
    assert!(
        has(
            &checked,
            "fea.binding.unknown_design",
            "`other` is a geometry declaration, not a design: `design` names a part or assembly imported from a `.part` or `.assembly` file",
        ),
        "{:#?}",
        diagnostics(&checked)
    );
    let checked = check(&host, "geometry arm {\n    design = nothing\n}\n");
    assert!(
        has(
            &checked,
            "fea.binding.unknown_design",
            "unknown design `nothing`: import the part or assembly that declares it, as in `import { nothing } from \"./nothing.part\"`",
        ),
        "{:#?}",
        diagnostics(&checked)
    );
    let checked = check(
        &host,
        "geometry arm {\n    design = \"./parts/arm_study.part\"\n}\n",
    );
    assert!(
        has(
            &checked,
            "fea.binding.design_value",
            "write `import { arm_study } from \"./parts/arm_study.part\"` and `design = arm_study` in place of `design = \"./parts/arm_study.part\"`: `design` takes the name of an imported part or assembly",
        ),
        "{:#?}",
        diagnostics(&checked)
    );
}

#[test]
fn design_takes_no_file_and_no_units() {
    let host = host();
    let source = STUDY.replace(
        "    design = arm_study\n",
        "    design = arm_study\n    file = \"./arm.step\"\n    units = mm\n",
    );
    let checked = check(&host, &source);
    assert!(
        has(
            &checked,
            "fea.binding.design_and_file",
            "geometry `arm` names both `design` and `file`: write `design` for a RunMat part or assembly, or `file` for a STEP, IGES or BREP file",
        ),
        "{:#?}",
        diagnostics(&checked)
    );
    assert!(
        has(
            &checked,
            "fea.binding.design_units",
            "remove `units` from geometry `arm`: a part or assembly carries its own units",
        ),
        "{:#?}",
        diagnostics(&checked)
    );
}

#[test]
fn a_design_import_is_not_imported_again_through_a_fea_module() {
    let host = host().with_module(
        "project/shared.fea",
        "import { arm_study } from \"./parts/arm_study.part\"\n",
        8,
    );
    let checked = check(
        &host,
        "import { arm_study } from \"./shared.fea\"\n\ngeometry arm {\n    design = arm_study\n}\n",
    );
    let codes = diagnostics(&checked)
        .into_iter()
        .map(|(code, _)| code)
        .collect::<Vec<_>>();
    assert!(
        codes.contains(&"fea.binding.missing_export".to_string()),
        "{codes:?}"
    );
}
