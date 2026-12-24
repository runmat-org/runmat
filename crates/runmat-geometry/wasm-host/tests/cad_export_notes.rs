//! An export says which of the parts it wrote have an error, on OCCT: every 3D format of a part
//! and of an assembly, a face's DXF, and a drawing. A failed feature leaves the part with what
//! its other features made, and the file alone doesn't show that.

use runmat_geometry_wasm_host::cad;
use serde_json::{json, Map, Value};

const GOOD: &str = "part good {\n    sketch s on origin.xy {\n        c = circle(center = [0 mm, 0 mm], radius = 10 mm)\n    }\n    feature body = extrude(profile = sketch.s, distance = 5 mm)\n}\n";

/// A plate whose second feature names a sketch that isn't there: line 6 fails, the plate stays.
const BAD: &str = "part bad {\n    sketch s on origin.xy {\n        c = circle(center = [0 mm, 0 mm], radius = 10 mm)\n    }\n    feature body = extrude(profile = sketch.s, distance = 5 mm)\n    feature boss = extrude(profile = sketch.gone, distance = 9 mm)\n}\n";

/// Nothing of it can be made.
const EMPTY: &str =
    "part empty {\n    feature boss = extrude(profile = sketch.gone, distance = 9 mm)\n}\n";

/// A part that holds only a sketch, as designed.
const LAYOUT: &str = "part layout {\n    sketch s on origin.xy {\n        c = circle(center = [0 mm, 0 mm], radius = 10 mm)\n    }\n}\n";

const RIG: &str = "import { good } from \"./good.part\"\nimport { bad } from \"./bad.part\"\n\nassembly rig {\n    instance one : good\n    instance two : bad\n    instance three : bad\n}\n";

const SHEET: &str = "import { bad } from \"./bad.part\"\n\ndrawing sheet {\n    format a3 = { size = iso(name = A3), title_block = [] }\n    sheet s1 {\n        format = a3\n        scale = 1/1\n        projection = third_angle\n        view top = standard(orientation = top, model = bad, at = [130, 120] mm, display = visible_lines)\n    }\n    sheet s2 {\n        format = a3\n        scale = 1/1\n        projection = third_angle\n        view front = standard(orientation = front, model = bad, at = [130, 120] mm, display = visible_lines)\n    }\n}\n";

fn files() -> Value {
    let all: Map<String, Value> = [
        ("good.part", GOOD),
        ("bad.part", BAD),
        ("empty.part", EMPTY),
        ("layout.part", LAYOUT),
        ("rig.assembly", RIG),
        ("sheet.drawing", SHEET),
    ]
    .iter()
    .map(|(name, text)| (format!("/p/{name}"), Value::String((*text).to_owned())))
    .collect();
    Value::Object(all)
}

/// The editor's Export command on `/p/<file>`.
fn command(file: &str, command: &str, values: Value) -> Value {
    cad::install_occt();
    let files = files();
    let path = format!("/p/{file}");
    let text = files[&path]
        .as_str()
        .expect("a file of the project")
        .to_owned();
    let request = json!({ "command": command, "values": values }).to_string();
    let call = json!({ "fn": "export", "args": [path, text, files.to_string(), request] });
    serde_json::from_str(&cad::call(&call.to_string())).expect("json")
}

/// `design.export`, which the command line and the agent call.
fn tool(input: Value) -> Value {
    cad::install_occt();
    let args = json!(["design.export", input.to_string(), files().to_string()]);
    let call = json!({ "fn": "designTool", "args": args });
    serde_json::from_str(&cad::call(&call.to_string())).expect("json")
}

fn notes(out: &Value) -> Vec<String> {
    out["notes"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|n| n.as_str().expect("text").to_owned())
        .collect()
}

/// How many notes name `bad.part`; each must say where its error is and what it is.
fn about_bad(out: &Value) -> usize {
    let said: Vec<String> = notes(out)
        .into_iter()
        .filter(|n| n.contains("bad.part"))
        .collect();
    for n in &said {
        assert!(n.contains("line 6"), "{n}");
        assert!(n.contains("gone"), "{n}");
    }
    said.len()
}

const MODEL_FORMATS: [&str; 5] = ["step_ap242", "stl", "3mf", "gltf", "usd"];

#[test]
fn every_3d_format_of_a_part_names_its_error() {
    for format in MODEL_FORMATS.into_iter().chain(["iges"]) {
        let bad = command("bad.part", "manage.export", json!({ "format": format }));
        assert_eq!(bad["ok"], true, "{format}: {bad}");
        assert_eq!(about_bad(&bad), 1, "{format}: {:?}", notes(&bad));
        let good = command("good.part", "manage.export", json!({ "format": format }));
        assert_eq!(good["ok"], true, "{format}: {good}");
        assert!(notes(&good).is_empty(), "{format}: {:?}", notes(&good));
    }
}

#[test]
fn every_3d_format_of_an_assembly_names_the_part_once() {
    for format in MODEL_FORMATS {
        let out = command(
            "rig.assembly",
            "assembly.export",
            json!({ "format": format }),
        );
        assert_eq!(out["ok"], true, "{format}: {out}");
        assert_eq!(about_bad(&out), 1, "{format}: {:?}", notes(&out));
        assert_eq!(notes(&out).len(), 1, "{format}: {:?}", notes(&out));
    }
}

#[test]
fn a_part_with_nothing_to_write_writes_no_file_and_says_why() {
    for format in MODEL_FORMATS.into_iter().chain(["iges"]) {
        let out = command("empty.part", "manage.export", json!({ "format": format }));
        assert_eq!(out["ok"], false, "{format}: {out}");
        let why = out["message"].as_str().expect("a message");
        assert!(
            why.contains("gone") && why.contains("line 2"),
            "{format}: {why}"
        );
        // No error, and no shape either.
        let out = command("layout.part", "manage.export", json!({ "format": format }));
        assert_eq!(out["ok"], false, "{format}: {out}");
    }
}

#[test]
fn a_face_names_its_parts_error() {
    let out = command(
        "bad.part",
        "manage.export",
        json!({ "format": "dxf_face", "face": "feature.body.face.end" }),
    );
    assert_eq!(out["ok"], true, "{out}");
    assert_eq!(about_bad(&out), 1, "{:?}", notes(&out));
}

#[test]
fn a_drawing_names_the_part_it_draws_in_every_format() {
    for format in ["pdf", "dxf", "dwg", "svg"] {
        for sheets in ["all", "current"] {
            let out = command(
                "sheet.drawing",
                "drawing.export",
                json!({ "format": format, "sheets": sheets, "sheet": "s1" }),
            );
            assert_eq!(out["ok"], true, "{format}: {out}");
            assert_eq!(about_bad(&out), 1, "{format} {sheets}: {:?}", notes(&out));
        }
    }
}

#[test]
fn the_design_tool_names_the_error_too() {
    for (path, formats) in [
        ("/p/bad.part", &["step", "stl", "3mf", "gltf", "usd"][..]),
        ("/p/rig.assembly", &["step", "stl", "3mf", "gltf", "usd"]),
        ("/p/sheet.drawing", &["pdf", "dxf", "dwg", "svg"]),
    ] {
        for format in formats {
            let out = tool(json!({ "path": path, "format": format }));
            assert_eq!(
                about_bad(&out["data"]),
                1,
                "{path} {format}: {:.600}",
                out.to_string()
            );
        }
    }
}
