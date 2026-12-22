//! A drawing view of an imported assembly shows one of the assembly's named exploded states
//! (`exploded = <name>`): the check finds the state in the assembly, and the view's lines and
//! balloons are drawn with the moved occurrences where the state puts them.

use super::compile_json;
use crate::runtime::Files;
use serde_json::Value;

const BRACKET: &str = include_str!("../../../tests/corpus/documents/bracket.part");

/// Two brackets side by side; the `service` state lifts `b` 50 mm along +Z.
const RIG: &str = "import { bracket } from \"../parts/bracket.part\"\n\nassembly rig {\n    instance a : bracket\n    instance b : bracket = {\n        placement = offset(translation = [100 mm, 0 mm, 0 mm])\n    }\n    exploded service = { steps = [\n        { id = lift_b, occurrences = [[{ name = b }]], motion = translate(direction = { direction = vector, vector = [0, 0, 1] }, distance = 50 mm) }\n    ] }\n}\n";

fn drawing(exploded: &str) -> String {
    format!(
        "import {{ rig }} from \"../assemblies/rig.assembly\"\n\ndrawing rig {{\n    format a3 = {{ size = iso(name = A3), title_block = [] }}\n\n    sheet s1 {{\n        format = a3\n        scale = 1/5\n        projection = third_angle\n\n        view plain = standard(orientation = front, model = rig, at = [100, 150] mm, display = visible_lines)\n        view service = standard(orientation = front, model = rig, at = [300, 150] mm, display = visible_lines{exploded})\n\n        table parts = bom(view = service)\n    }}\n\n    annotation b1 = balloon(occurrence = [{{ name = b }}], table = parts, view = service)\n}}\n"
    )
}

fn compile(exploded: &str) -> Value {
    // The drawing and the assembly sit in sibling folders, as in a product's project.
    let files: Files = [
        ("/p/parts/bracket.part".to_owned(), BRACKET.to_owned()),
        ("/p/assemblies/rig.assembly".to_owned(), RIG.to_owned()),
    ]
    .into();
    let files = crate::test_materials::with(files);
    serde_json::from_str(&compile_json(
        "/p/drawings/rig.drawing",
        &drawing(exploded),
        &files,
    ))
    .unwrap()
}

/// The highest point of a view's visible lines (mm, up the view).
fn top(out: &Value, view: &str) -> f64 {
    out["projection"]["data"]["hlr"][view]["visible"]
        .as_array()
        .unwrap_or_else(|| panic!("no lines for {view}: {}", out["diagnostics"]))
        .iter()
        .flat_map(|l| {
            l.as_array()
                .unwrap()
                .chunks(2)
                .map(|p| p[1].as_f64().unwrap())
                .collect::<Vec<_>>()
        })
        .fold(f64::MIN, f64::max)
}

fn messages(out: &Value) -> Vec<String> {
    let data = &out["projection"]["data"];
    out["diagnostics"]
        .as_array()
        .into_iter()
        .chain(data["diagnostics"].as_array())
        .flatten()
        .map(|d| d["message"].as_str().unwrap_or_default().to_owned())
        .collect()
}

#[test]
fn a_view_shows_an_exploded_state_its_imported_assembly_declares() {
    let out = compile(", exploded = service");
    let messages = messages(&out);
    assert!(
        !messages.iter().any(|m| m.contains("does not declare")),
        "{messages:#?}"
    );
    // The view draws `b` lifted 50 mm; the plain view draws it assembled.
    let lift = top(&out, "service") - top(&out, "plain");
    assert!((lift - 50.0).abs() < 0.5, "lifted {lift} mm");
    // The view says which state it drew, with each moved occurrence's transform.
    let exploded = &out["projection"]["data"]["hlr"]["service"]["exploded"];
    assert_eq!(exploded["name"], "service", "{exploded}");
    assert!(exploded["occurrences"]["b"].is_array(), "{exploded}");
    assert!(out["projection"]["data"]["hlr"]["plain"]["exploded"].is_null());
}

#[test]
fn a_view_naming_a_state_its_assembly_does_not_declare_is_an_error() {
    let out = compile(", exploded = overhaul");
    let messages = messages(&out);
    assert!(
        messages.iter().any(|m| m
            == "view `service` shows exploded view `overhaul`, which `../assemblies/rig.assembly` does not declare"
            || m.contains("exploded view `overhaul`")),
        "{messages:#?}"
    );
}
