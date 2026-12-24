//! A part whose gauge or bend table can't be read is built from the sizes in its features. The
//! part, an assembly that places it, a drawing of either and every export say so, on OCCT.

use runmat_geometry_wasm_host::cad;
use serde_json::{json, Map, Value};

const SHEET: &str = "part sheet {\n    sheet_metal = { gauges = \"tables/shop.csv\", gauge = \"A\" }\n    sketch s1 on origin.zx {\n        up = line(start = [0 mm, 30 mm], end = [0 mm, 0 mm])\n        base = line(start = [0 mm, 0 mm], end = [50 mm, 0 mm])\n    }\n    feature base = sheet_metal.base_flange(\n        profile = sketch.s1,\n        depth = 40 mm,\n        rules = { thickness = 2 mm, bend_radius = 2 mm, rule = k_factor(k = 0.44) },\n    )\n}\n";
const TABLE: &str = "gauge,thickness_mm,bend_radius_mm,k_factor\nA,3,4,0.4\n";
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

/// The warnings of `file`'s compile that name the table.
fn warnings(file: &str, files: &Map<String, Value>) -> Vec<(String, String)> {
    let out = call("compile", file, &json!({}), files);
    let all = out["diagnostics"].as_array().expect("diagnostics");
    assert!(all.iter().all(|d| d["severity"] != "error"), "{all:?}");
    all.iter()
        .filter(|d| d["message"].as_str().unwrap().contains("tables/shop.csv"))
        .map(|d| {
            let text = |key: &str| d[key].as_str().unwrap().to_owned();
            (text("severity"), text("code"))
        })
        .collect()
}

#[test]
fn a_part_and_what_places_it_warn_once_that_its_table_cant_be_read() {
    for (file, code) in [
        ("sheet.part", "cad.regen.table_unread"),
        ("rig.assembly", "cad.xref.publisher_table"),
        ("sheet_sheet.drawing", "cad.xref.publisher_table"),
        ("rig_sheet.drawing", "cad.xref.publisher_table"),
    ] {
        assert_eq!(warnings(file, &files(Some(TABLE))), [], "{file}");
        for broken in [None, Some("not a table\n")] {
            let want = [("warning".to_owned(), code.to_owned())];
            assert_eq!(warnings(file, &files(broken)), want, "{file}");
        }
    }
}

#[test]
fn every_export_names_the_table() {
    let formats = ["step_ap242", "iges", "stl", "3mf", "gltf", "usd"];
    let models = formats
        .map(|f| ("sheet.part", "manage.export", f))
        .into_iter();
    let placed = ["step_ap242", "stl", "3mf"].map(|f| ("rig.assembly", "assembly.export", f));
    let drawn = ["pdf", "dxf"].map(|f| ("sheet_sheet.drawing", "drawing.export", f));
    for (file, command, format) in models.chain(placed).chain(drawn) {
        let request = json!({ "command": command, "values": { "format": format } });
        for (table, count) in [(Some(TABLE), 0), (None, 1)] {
            let out = call("export", file, &request, &files(table));
            assert_eq!(out["ok"], true, "{file} {format}: {:.400}", out.to_string());
            let said: Vec<&str> = out["notes"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(Value::as_str)
                .filter(|n| n.contains("tables/shop.csv"))
                .collect();
            assert_eq!(said.len(), count, "{file} {format}: {said:?}");
        }
    }
}
