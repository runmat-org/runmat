//! `check` names beam members and shell faces that have no section or no material, because the
//! run cannot start with them. A study it cannot judge for certain is left to the run.
mod support;

use runmat_analysis_language::*;
use support::{source_module, TestHost, STEEL};

const EDGES: [&str; 4] = ["Left column", "Girder", "Right column", "Ground"];

fn messages(assignments: &str, mesh: &str, analysis: &str) -> Vec<String> {
    check(&study(assignments, mesh, analysis))
}

fn study(assignments: &str, mesh: &str, analysis: &str) -> String {
    format!(
        r#"
import {{ steel }} from "./materials.module"
geometry frame {{
    file = "./frame.step"
    units = mm
    region left : edge {{ select name "Left column"; expect exactly_one }}
    region girder : edge {{ select name "Girder"; expect exactly_one }}
    region also_girder : edge {{ select name "Girder"; expect exactly_one }}
    region right : edge {{ select name "Right column"; expect exactly_one }}
    region ground : edge {{ select name "Ground"; expect exactly_one }}
    region panel : face {{ select name "Panel"; expect exactly_one }}
    region base : vertex {{ select name "Base"; expect exactly_one }}
}}
mesh frame on geometry.frame {{ {mesh} {{ target_size = 250 mm }} }}
model held {{
    section member {{ rectangular_beam {{ width = 100 mm; height = 100 mm }} }}
    section plate {{ homogeneous_shell {{ thickness = 10 mm; reference_surface = mid_surface; shear_correction = 0.8333333333333333 }} }}
    {assignments}
    constraint base {{ structural.fixed {{ target = geometry.frame.region.base }} }}
}}
study solve {{
    geometry = geometry.frame
    mesh = mesh.frame
    model = model.held
    analysis step {{ {analysis} }}
}}
"#
    )
}

fn check(source: &str) -> Vec<String> {
    let mut names = EDGES.map(|name| ("edge", name)).to_vec();
    names.extend([("face", "Panel"), ("vertex", "Base")]);
    let host = TestHost::default()
        .with_materials(STEEL)
        .with_named_geometry("project/frame.step", 7, &names);
    FeaCompiler::new(&host)
        .check(CheckRequest {
            modules: ModuleGraphRequest {
                source_root: LogicalSourcePath::new("project").unwrap(),
                root: source_module("project/main.fea", source, 1),
            },
        })
        .diagnostics
        .into_iter()
        .filter(|diagnostic| diagnostic.severity == FeaDiagnosticSeverity::Error)
        .map(|diagnostic| diagnostic.message)
        .collect()
}

fn assign(what: &str, regions: &[&str]) -> String {
    regions
        .iter()
        .map(|region| format!("assign {what} to geometry.frame.region.{region}\n"))
        .collect()
}

fn frame(sections: &[&str], materials: &[&str]) -> Vec<String> {
    messages(
        &(assign("section.member", sections) + &assign("material.steel", materials)),
        "lines",
        "structural static {}",
    )
}

const ALL: [&str; 4] = ["left", "girder", "right", "ground"];

#[test]
fn a_frame_with_every_member_assigned_passes() {
    assert_eq!(frame(&ALL, &ALL), Vec::<String>::new());
}

#[test]
fn a_member_assigned_through_another_region_of_the_same_edge_passes() {
    let through = ["left", "also_girder", "right", "ground"];
    assert_eq!(frame(&through, &through), Vec::<String>::new());
}

#[test]
fn members_without_a_section_or_a_material_are_named() {
    assert_eq!(
        frame(&["left", "right"], &ALL),
        ["The members `girder` and `ground` have no section. Give each a section, or delete them from the geometry file."]
    );
    assert_eq!(
        frame(&ALL, &["left", "girder", "right"]),
        ["The member `ground` has no material. Give it a material, or delete it from the geometry file."]
    );
}

#[test]
fn members_with_nothing_assigned_are_named() {
    assert_eq!(
        frame(&["left", "right"], &["left", "right"]),
        ["The members `girder` and `ground` have no section and no material. Give each both, or delete them from the geometry file."]
    );
}

#[test]
fn a_face_with_a_section_and_no_material_is_named_and_a_bare_face_is_left_to_the_run() {
    assert_eq!(
        messages(&assign("section.plate", &["panel"]), "triangles", "structural static {}"),
        ["The face `panel` has no material. Give it a material, or delete it from the geometry file."]
    );
    assert_eq!(
        messages("", "triangles", "structural static {}"),
        Vec::<String>::new()
    );
}

#[test]
fn an_edge_that_no_region_selects_is_named_as_the_cad_file_names_it() {
    let members = ["left", "girder", "right"];
    let assignments = assign("section.member", &members) + &assign("material.steel", &members);
    let declared = study(&assignments, "lines", "structural static {}");
    let ground = "    region ground : edge { select name \"Ground\"; expect exactly_one }\n";
    assert!(declared.contains(ground));
    assert_eq!(
        check(&declared.replace(ground, "")),
        ["The member `Ground` has no section and no material. Give it both, or delete it from the geometry file."]
    );
}
