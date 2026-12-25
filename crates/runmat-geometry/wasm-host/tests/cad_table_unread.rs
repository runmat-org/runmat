//! A part whose gauge or bend table can't be read is built from the sizes in its features. The
//! part and an assembly that places it warn, a drawing of either has an error, and no export
//! writes it, on OCCT.

use runmat_geometry_wasm_host::cad;
use serde_json::{json, Map, Value};

const SHEET: &str = "part sheet {\n    sheet_metal = { gauges = \"tables/shop.csv\", gauge = \"A\" }\n    sketch s1 on origin.zx {\n        up = line(start = [0 mm, 30 mm], end = [0 mm, 0 mm])\n        base = line(start = [0 mm, 0 mm], end = [50 mm, 0 mm])\n    }\n    feature base = sheet_metal.base_flange(\n        profile = sketch.s1,\n        depth = 40 mm,\n        rules = { thickness = 2 mm, bend_radius = 2 mm, rule = k_factor(k = 0.44) },\n    )\n    feature flat = sheet_metal.flat_pattern(fixed_face = feature.base.face.sheet(base, ordinal = 0))\n}\n";
const TABLE: &str = "gauge,thickness_mm,bend_radius_mm,k_factor\nA,3,4,0.4\n";
/// A table that is there without the gauge the part asks for.
const OTHER_ROW: &str = "gauge,thickness_mm,bend_radius_mm,k_factor\nB,3,4,0.4\n";
const RIG: &str = "import { sheet } from \"./sheet.part\"\n\nassembly rig {\n    instance one : sheet\n    instance two : sheet\n}\n";

fn drawing(of: &str, file: &str) -> String {
    format!("import {{ {of} }} from \"./{file}\"\n\ndrawing {of}_sheet {{\n    format a3 = {{ size = iso(name = A3), title_block = [] }}\n    sheet s1 {{\n        format = a3\n        scale = 1/1\n        projection = third_angle\n        view top = standard(orientation = top, model = {of}, at = [130, 120] mm, display = visible_lines)\n    }}\n}}\n")
}

fn files(table: Option<&str>) -> Map<String, Value> {
    let mut all: Map<String, Value> = [
        ("sheet.part", SHEET.to_owned()),
        ("rig.assembly", RIG.to_owned()),
        ("sheet_sheet.drawing", drawing("sheet", "sheet.part")),
        ("rig_sheet.drawing", drawing("rig", "rig.assembly")),
    ]
    .into_iter()
    .map(|(name, text)| (format!("/p/{name}"), Value::String(text)))
    .collect();
    if let Some(text) = table {
        all.insert("/p/tables/shop.csv".into(), text.into());
    }
    all
}

fn call(name: &str, file: &str, last: &Value, files: &Map<String, Value>) -> Value {
    cad::install_occt();
    let path = format!("/p/{file}");
    let project = Value::Object(files.clone()).to_string();
    let request = json!({ "fn": name, "args": [path, files[&path], project, last.to_string()] });
    serde_json::from_str(&cad::call(&request.to_string())).expect("json")
}

/// The problems of `file`'s compile that name the table.
fn problems(file: &str, files: &Map<String, Value>) -> Vec<(String, String)> {
    let out = call("compile", file, &json!({}), files);
    let all = out["diagnostics"].as_array().expect("diagnostics");
    all.iter()
        .filter(|d| d["message"].as_str().unwrap().contains("tables/shop.csv"))
        .map(|d| {
            let text = |key: &str| d[key].as_str().unwrap().to_owned();
            (text("severity"), text("code"))
        })
        .collect()
}

#[test]
fn a_part_and_what_shows_it_say_once_that_its_table_cant_be_read() {
    for (file, severity, code) in [
        ("sheet.part", "warning", "cad.regen.table_unread"),
        ("rig.assembly", "warning", "cad.xref.publisher_table"),
        ("sheet_sheet.drawing", "error", "cad.xref.table_unread"),
        ("rig_sheet.drawing", "error", "cad.xref.table_unread"),
    ] {
        assert_eq!(problems(file, &files(Some(TABLE))), [], "{file}");
        for broken in [None, Some("not a table\n")] {
            let want = [(severity.to_owned(), code.to_owned())];
            assert_eq!(problems(file, &files(broken)), want, "{file}");
        }
    }
}

/// The start of what an export says: the part, and the table or what it lacks.
const GONE: &str = "sheet.part can't read tables/shop.csv. Nothing was exported.";
const NO_ROW: &str = "sheet.part: the gauge table `tables/shop.csv` has no gauge `A`; it has B. ";

#[test]
fn no_export_is_written_without_the_table() {
    let models = ["step_ap242", "iges", "stl", "3mf", "gltf", "usd"];
    let models = models.map(|f| ("sheet.part", "manage.export", f));
    let placed = ["step_ap242", "stl", "3mf", "gltf", "usd"];
    let placed = placed.map(|f| ("rig.assembly", "assembly.export", f));
    let drawn = ["pdf", "dxf", "dwg", "svg"].into_iter().flat_map(|f| {
        ["sheet_sheet.drawing", "rig_sheet.drawing"].map(|file| (file, "drawing.export", f))
    });
    for (file, command, format) in models.into_iter().chain(placed).chain(drawn) {
        let request = json!({ "command": command, "values": { "format": format } });
        let run = |table: Option<&str>| call("export", file, &request, &files(table));
        let good = run(Some(TABLE));
        assert_eq!(
            good["ok"],
            true,
            "{file} {format}: {:.400}",
            good.to_string()
        );
        for (table, want) in [(None, GONE), (Some(OTHER_ROW), NO_ROW)] {
            let out = run(table);
            assert_eq!(out["ok"], false, "{file} {format} went out");
            let said = out["message"].as_str().unwrap();
            assert!(said.starts_with(want), "{file} {format}: {said}");
            assert!(
                said.ends_with("Nothing was exported."),
                "{file} {format}: {said}"
            );
        }
    }
}

/// `design.export`, which the command line and the agent call.
#[test]
fn the_export_tool_writes_nothing_without_the_table() {
    cad::install_occt();
    let part = ["step", "stl", "3mf", "gltf", "usd", "dxf", "dwg"].map(|f| ("sheet.part", f));
    let rig = ["step", "stl", "3mf"].map(|f| ("rig.assembly", f));
    let drawn = ["pdf", "dxf", "dwg", "svg"].map(|f| ("rig_sheet.drawing", f));
    for (file, format) in part.into_iter().chain(rig).chain(drawn) {
        let run = |table: Option<&str>| {
            let input = json!({ "path": format!("/p/{file}"), "format": format }).to_string();
            let project = Value::Object(files(table)).to_string();
            let args = json!(["design.export", input, project]);
            cad::call(&json!({ "fn": "designTool", "args": args }).to_string())
        };
        let good = run(Some(TABLE));
        assert!(
            !good.contains("Nothing was exported"),
            "{file} {format}: {good:.300}"
        );
        assert!(good.contains("\"files\""), "{file} {format}: {good:.300}");
        let out = run(None);
        assert!(out.contains(GONE), "{file} {format}: {out:.300}");
        assert!(!out.contains("\"files\""), "{file} {format}: {out:.300}");
    }
}

/// An assembly with a good part and one whose table is gone, and a drawing with a sheet of each:
/// `placed` is how the assembly places the sheet metal part, `view` what the second sheet's view
/// adds.
fn pair(placed: &str, view: &str) -> Map<String, Value> {
    let good = "part good {\n    sketch s on origin.xy {\n        c = circle(center = [0 mm, 0 mm], radius = 10 mm)\n    }\n    feature body = extrude(profile = sketch.s, distance = 5 mm)\n}\n";
    let pair = format!("import {{ good }} from \"./good.part\"\nimport {{ sheet }} from \"./sheet.part\"\n\nassembly pair {{\n    instance one : good\n    instance two : sheet{placed}\n}}\n");
    let view_of = |model: &str, more: &str| {
        format!("        format = a3\n        scale = 1/1\n        projection = third_angle\n        view {model}_top = standard(orientation = top, model = {model}, at = [130, 120] mm{more}, display = visible_lines)\n")
    };
    let drawing = format!(
        "import {{ good }} from \"./good.part\"\nimport {{ pair }} from \"./pair.assembly\"\n\ndrawing both {{\n    format a3 = {{ size = iso(name = A3), title_block = [] }}\n    sheet s1 {{\n{}    }}\n    sheet s2 {{\n{}    }}\n}}\n",
        view_of("good", ""),
        view_of("pair", view)
    );
    let mut all = files(None);
    all.insert("/p/good.part".into(), good.into());
    all.insert("/p/pair.assembly".into(), pair.into());
    all.insert("/p/both.drawing".into(), drawing.into());
    all
}

fn exported(file: &str, command: &str, values: Value, files: &Map<String, Value>) -> Value {
    let request = json!({ "command": command, "values": values });
    call("export", file, &request, files)
}

/// Only what the exported file holds stops it: not a suppressed part, one the view leaves out or
/// one on another sheet.
#[test]
fn a_part_that_isnt_in_the_exported_file_doesnt_stop_it() {
    let sheet = |n: &str| json!({ "format": "pdf", "sheets": "one", "sheet": n });
    let all = json!({ "format": "pdf" });
    let step = json!({ "format": "step_ap242" });
    let stops = |out: &Value| {
        let stopped = out["ok"] == false;
        if stopped {
            assert_eq!(out["message"], GONE);
        } else {
            assert_eq!(out["ok"], true, "{:.400}", out.to_string());
        }
        stopped
    };
    // Placed and shown: the assembly and the second sheet stop, the first sheet goes out.
    let shown = pair("", "");
    assert!(stops(&exported(
        "pair.assembly",
        "assembly.export",
        step.clone(),
        &shown
    )));
    assert!(!stops(&exported(
        "both.drawing",
        "drawing.export",
        sheet("s1"),
        &shown
    )));
    assert!(stops(&exported(
        "both.drawing",
        "drawing.export",
        sheet("s2"),
        &shown
    )));
    assert!(stops(&exported(
        "both.drawing",
        "drawing.export",
        all.clone(),
        &shown
    )));
    assert_eq!(problems("both.drawing", &shown).len(), 1);
    // Left out of the view: the drawing goes out, the assembly doesn't.
    let left_out = pair("", ", exclude = [[{ name = two }]]");
    assert!(stops(&exported(
        "pair.assembly",
        "assembly.export",
        step.clone(),
        &left_out
    )));
    assert!(!stops(&exported(
        "both.drawing",
        "drawing.export",
        all.clone(),
        &left_out
    )));
    assert_eq!(problems("both.drawing", &left_out), []);
    // Suppressed: both go out.
    let suppressed = pair(" = { suppressed = true }", "");
    for format in ["step_ap242", "stl"] {
        let values = json!({ "format": format });
        assert!(!stops(&exported(
            "pair.assembly",
            "assembly.export",
            values,
            &suppressed
        )));
    }
    assert!(!stops(&exported(
        "both.drawing",
        "drawing.export",
        all,
        &suppressed
    )));
    assert_eq!(problems("both.drawing", &suppressed), []);
}
