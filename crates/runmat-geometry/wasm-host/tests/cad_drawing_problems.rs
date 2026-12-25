//! A drawing says what is wrong with the parts it shows, directly or in an assembly: one error
//! for each part and file, on the part's own file, on OCCT.

use runmat_geometry_wasm_host::cad;
use serde_json::{json, Value};
use std::collections::BTreeMap;

const BODY: &str = include_str!("../../../../docs/simulation/examples/geometry/bracket.step");
const PIN: &str = "part pin {\n    sketch s on origin.xy {\n        c = circle(center = [50 mm, 30 mm], radius = 6 mm)\n    }\n    feature body = extrude(profile = sketch.s, distance = 20 mm)\n}\n";
const TABLE: &str = "gauge,thickness_mm,bend_radius_mm,k_factor\nA,3,4,0.4\n";
const BENDS: &str = "thickness_mm,radius_mm,angle_deg,allowance_mm\n3,4,90,5\n";
const RIG: &str = "import { block } from \"./parts/block.part\"\n\nassembly rig {\n    instance one : block\n    instance two : block\n}\n";
/// The assembly the drawing shows places the part only through another one.
const TOP: &str =
    "import { rig } from \"./rig.assembly\"\n\nassembly top {\n    instance a : rig\n}\n";

/// A block with the features `more`, and a disc that is always there.
fn block(settings: &str, more: &str) -> String {
    format!("part block {{\n{settings}    sketch s on origin.xy {{\n        c = circle(center = [0 mm, 0 mm], radius = 20 mm)\n    }}\n    feature disc = extrude(profile = sketch.s, distance = 5 mm)\n{more}}}\n")
}

/// A sheet metal part with the project's gauge table and bend table.
fn sheet() -> String {
    block(
        "    sheet_metal = { gauges = \"tables/shop.csv\", gauge = \"A\", bend_table = \"tables/bends.csv\" }\n",
        "    sketch s1 on origin.zx {\n        up = line(start = [0 mm, 30 mm], end = [0 mm, 0 mm])\n        base = line(start = [0 mm, 0 mm], end = [50 mm, 0 mm])\n    }\n    feature base = sheet_metal.base_flange(\n        profile = sketch.s1,\n        depth = 40 mm,\n        rules = { thickness = 2 mm, bend_radius = 2 mm, rule = k_factor(k = 0.44) },\n    )\n",
    )
}

fn drawing(name: &str, of: &str, file: &str) -> String {
    let view = |name: &str, at: &str| {
        format!("        view {name} = standard(orientation = {name}, model = {of}, at = {at} mm, display = visible_lines)\n")
    };
    format!(
        "import {{ {of} }} from \"./{file}\"\n\ndrawing {name} {{\n    format a3 = {{ size = iso(name = A3), title_block = [] }}\n    sheet s1 {{\n        format = a3\n        scale = 1/2\n        projection = third_angle\n{}{}    }}\n}}\n",
        view("top", "[130, 200]"),
        view("front", "[130, 80]")
    )
}

type Project = BTreeMap<String, String>;

/// The project of the part `text`, with every file it can read.
fn project(text: String) -> Project {
    [
        ("parts/block.part", text),
        ("parts/tables/shop.csv", TABLE.to_owned()),
        ("parts/tables/bends.csv", BENDS.to_owned()),
        ("parts/shapes/body.step", BODY.to_owned()),
        ("parts/library/pin.part", PIN.to_owned()),
        ("rig.assembly", RIG.to_owned()),
        ("top.assembly", TOP.to_owned()),
        (
            "block_sheet.drawing",
            drawing("block_sheet", "block", "parts/block.part"),
        ),
        (
            "rig_sheet.drawing",
            drawing("rig_sheet", "rig", "rig.assembly"),
        ),
        (
            "top_sheet.drawing",
            drawing("top_sheet", "top", "top.assembly"),
        ),
    ]
    .into_iter()
    .map(|(name, text)| (format!("/p/{name}"), text))
    .collect()
}

const DRAWINGS: [&str; 3] = [
    "/p/block_sheet.drawing",
    "/p/rig_sheet.drawing",
    "/p/top_sheet.drawing",
];

fn compiled(path: &str, files: &Project) -> Vec<Value> {
    cad::install_occt();
    let project = json!(files).to_string();
    let request = json!({ "fn": "compile", "args": [path, files[path], project, "{}"] });
    let out: Value = serde_json::from_str(&cad::call(&request.to_string())).expect("json");
    out["diagnostics"].as_array().expect("diagnostics").clone()
}

/// (code, file, message) of each problem; every one is an error.
fn problems(path: &str, files: &Project) -> Vec<(String, String, String)> {
    let found = compiled(path, files);
    let text = |d: &Value, key: &str| match d[key].as_str() {
        Some(text) => text.to_owned(),
        None => panic!("{path}: {d}"),
    };
    found
        .iter()
        .inspect(|d| assert_eq!(d["severity"], "error", "{path}: {d}"))
        .map(|d| (text(d, "code"), text(d, "path"), text(d, "message")))
        .collect()
}

/// Every drawing of the part `text` has no problem with all of its files, and with `change` made
/// to them has exactly one: `code` with `message`, on the part's file.
fn says(text: String, change: impl Fn(&mut Project), code: &str, message: &str) {
    let mut files = project(text);
    for path in DRAWINGS {
        assert_eq!(problems(path, &files), [], "{path}, nothing changed");
    }
    change(&mut files);
    let want = (
        code.to_owned(),
        "/p/parts/block.part".to_owned(),
        message.to_owned(),
    );
    for path in DRAWINGS {
        assert_eq!(
            problems(path, &files),
            std::slice::from_ref(&want),
            "{path}"
        );
    }
}

#[test]
fn a_deleted_gauge_table() {
    let message = "block.part can't read tables/shop.csv. This drawing may show wrong dimensions.";
    let gone = |files: &mut Project| drop(files.remove("/p/parts/tables/shop.csv"));
    says(sheet(), gone, "cad.xref.table_unread", message);
}

#[test]
fn a_gauge_table_without_the_gauge() {
    let message = "block.part: the gauge table `tables/shop.csv` has no gauge `A`; it has B. This drawing may show wrong dimensions.";
    let other = |files: &mut Project| {
        files.insert(
            "/p/parts/tables/shop.csv".into(),
            TABLE.replace("\nA,", "\nB,"),
        );
    };
    says(sheet(), other, "cad.xref.table_unread", message);
}

#[test]
fn a_deleted_bend_table() {
    let message = "block.part can't read tables/bends.csv. This drawing may show wrong dimensions.";
    let gone = |files: &mut Project| drop(files.remove("/p/parts/tables/bends.csv"));
    says(sheet(), gone, "cad.xref.table_unread", message);
}

#[test]
fn a_deleted_step_file() {
    let part = block(
        "",
        "    feature step = import(source = \"shapes/body.step\", digest = \"unrecorded\")\n",
    );
    let message = "block.part can't read shapes/body.step. Some views may be empty.";
    let gone = |files: &mut Project| drop(files.remove("/p/parts/shapes/body.step"));
    says(part, gone, "cad.xref.file_unread", message);
}

/// The STEP file is all the part has, so the views are empty: one error of the part, and one for
/// each view of it that draws nothing.
#[test]
fn a_deleted_step_file_that_was_the_whole_part() {
    let part = "part block {\n    feature step = import(source = \"shapes/body.step\", digest = \"unrecorded\")\n}\n";
    let mut files = project(part.to_owned());
    assert_eq!(problems("/p/block_sheet.drawing", &files), []);
    files.remove("/p/parts/shapes/body.step");
    let found = problems("/p/block_sheet.drawing", &files);
    assert_eq!(found[0].0, "cad.xref.file_unread", "{found:?}");
    assert_eq!(found[0].1, "/p/parts/block.part");
    let rest = &found[1..];
    assert!(rest.iter().all(|f| f.0 == "cad.drawing.view"), "{rest:?}");
}

#[test]
fn a_deleted_library_file() {
    let part = block(
        "",
        "    feature pin = library(def = \"library/pin.part\")\n",
    );
    let message = "block.part can't read library/pin.part. Some views may be empty.";
    let gone = |files: &mut Project| drop(files.remove("/p/parts/library/pin.part"));
    says(part, gone, "cad.xref.file_unread", message);
}

/// The table and the STEP file: two entries, the wrong sizes first. Another error of the part
/// comes after them.
#[test]
fn each_file_has_its_own_entry_and_the_table_is_first() {
    let part = sheet().trim_end_matches("}\n").to_owned()
        + "    feature step = import(source = \"shapes/body.step\", digest = \"unrecorded\")\n    feature boss = extrude(profile = sketch.gone, distance = 9 mm)\n}\n";
    let mut files = project(part);
    files.remove("/p/parts/tables/shop.csv");
    files.remove("/p/parts/shapes/body.step");
    for path in DRAWINGS {
        let found = problems(path, &files);
        let codes: Vec<&str> = found.iter().map(|f| f.0.as_str()).collect();
        let want = [
            "cad.xref.table_unread",
            "cad.xref.file_unread",
            "cad.xref.publisher_broken",
        ];
        assert_eq!(codes, want, "{path}: {found:?}");
        assert!(found[2].2.contains("has 1 error,"), "{path}: {found:?}");
    }
}

/// The part's file itself is gone: the drawing's own import fails, or the assembly's does. The
/// first error names the file; a view left empty by it may add its own.
#[test]
fn a_deleted_part() {
    let mut files = project(block("", ""));
    files.remove("/p/parts/block.part");
    for path in DRAWINGS {
        let found = compiled(path, &files);
        assert!(!found.is_empty(), "{path}");
        assert!(
            found.iter().all(|d| d["severity"] == "error"),
            "{path}: {found:?}"
        );
        let said = found[0]["message"].as_str().unwrap();
        assert!(said.contains("parts/block.part"), "{path}: {found:?}");
    }
}

/// Check drawing, which the command line and the agent run, reports the same.
#[test]
fn the_check_reports_it() {
    let mut files = project(sheet());
    let check = |files: &Project| {
        cad::install_occt();
        let input = json!({ "path": "/p/top_sheet.drawing" }).to_string();
        let args = json!(["design.check", input, json!(files).to_string()]);
        cad::call(&json!({ "fn": "designTool", "args": args }).to_string())
    };
    let said = "block.part can't read tables/shop.csv";
    assert!(!check(&files).contains(said));
    files.remove("/p/parts/tables/shop.csv");
    let out = check(&files);
    assert!(out.contains(said), "{out:.600}");
}
