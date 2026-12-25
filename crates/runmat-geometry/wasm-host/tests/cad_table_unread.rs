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

/// What a part weighs depends on its sizes: without its table the mass is unknown, and the reason
/// names the part and the file.
#[test]
fn the_mass_is_unknown_without_the_table() {
    use runmat_cad_wasm::mass::{assembly_mass_at, part_mass};
    use runmat_cad_wasm::runtime::Files;
    cad::install_occt();
    let texts = |table: Option<&str>| -> Files {
        let all = files(table).into_iter();
        all.map(|(path, text)| (path, text.as_str().unwrap().to_owned()))
            .collect()
    };
    let part = |files: &Files| part_mass("/p/sheet.part", SHEET, files, None);
    // Twice with the table: the second answer may come from the kept one.
    let rig = |files: &Files| {
        assembly_mass_at("/p/rig.assembly", RIG, files, None, Some(1000.0)).unwrap()
    };
    for _ in 0..2 {
        let with = texts(Some(TABLE));
        assert!(part(&with).unwrap().volume.unwrap() > 0.0);
        assert!(rig(&with).total.is_some());
        let without = texts(None);
        let why = "sheet.part can't read tables/shop.csv";
        assert_eq!(part(&without).unwrap_err(), why);
        let report = rig(&without);
        assert_eq!(report.total, None);
        assert!(
            report.unknown.as_deref().unwrap().contains(why),
            "{report:?}"
        );
    }
}

/// Checks of an assembly say "unknown" for a part whose table is gone, in place of numbers worked
/// out from the sizes in its features: overlaps, gaps, the mass table and the parts list.
#[test]
fn an_assembly_check_has_no_number_for_a_part_without_its_table() {
    cad::install_occt();
    let gone = "sheet.part can't read tables/shop.csv";
    let analyze = |command: &str, values: Value, files: &Map<String, Value>| {
        let request = json!({ "command": command, "values": values });
        call("analyze", "rig.assembly", &request, files)
    };
    let (with, without) = (files(Some(TABLE)), files(None));

    // Both instances sit in the same place, so they overlap.
    let found = analyze("evaluate.interference", json!({}), &with);
    assert_eq!(found["summary"], "2 parts checked · 1 overlapping pair");
    for command in ["evaluate.interference", "evaluate.clearance"] {
        let found = analyze(command, json!({}), &without);
        assert_eq!(found["summary"], "0 parts checked · unknown for 2 parts");
        assert_eq!(found["rows"], json!([]));
        let problems = json!([format!("one: {gone}"), format!("two: {gone}")]);
        assert_eq!(found["problems"], problems);
    }

    let found = analyze("evaluate.mass-properties", json!({}), &without);
    let summary = found["summary"].as_str().unwrap();
    let unknown = "Mass, CG and inertia unknown · volume unknown · ";
    assert!(summary.starts_with(unknown), "{summary}");
    assert!(summary.contains(gone), "{summary}");
    assert_eq!(found["data"]["volume"], Value::Null);
    assert_eq!(found["data"]["total"], Value::Null);
    let rows = found["rows"].as_array().unwrap();
    assert_eq!(rows.len(), 2);
    for row in rows {
        for cell in 3..6 {
            assert_eq!(row["cells"][cell], "unknown", "{row}");
        }
    }

    // The study's check stops for each part.
    let found = analyze("simulate.check", json!({}), &without);
    let said = found.to_string();
    assert!(said.contains(&format!("one: {gone}")), "{said}");
    assert!(said.contains(&format!("two: {gone}")), "{said}");
}

/// What a script reads from a design file.
#[test]
fn a_script_gets_no_geometry_without_the_table() {
    use runmat_cad_wasm::mass::script::geometry;
    cad::install_occt();
    for (path, text) in [("/p/sheet.part", SHEET), ("/p/rig.assembly", RIG)] {
        for (table, ok) in [(Some(TABLE), true), (None, false)] {
            let texts = files(table).into_iter();
            let texts = texts.map(|(p, t)| (p, t.as_str().unwrap().to_owned()));
            let found = geometry(path, text, &texts.collect());
            assert_eq!(found.ok, ok, "{path}");
            assert_eq!(found.mass.is_some(), ok, "{path}");
            assert_eq!(found.bbox.is_some(), ok, "{path}");
        }
    }
}

/// A cost's stock comes from the part's box with its files, as its mass does, and there is no
/// cost for a part whose table is gone.
#[test]
fn a_cost_takes_the_size_the_table_gives() {
    use runmat_cad_wasm::analyze::{analyze, AnalyzeRequest};
    cad::install_occt();
    // A flat sheet is as high as it is thick, and a cost needs a density.
    let steel = "    output sheet = { body = feature.base.body, material = material.steel }\n}\n";
    let flat: String = SHEET
        .strip_suffix("}\n")
        .unwrap()
        .split_inclusive('\n')
        .filter(|line| !line.contains("up = line(") && !line.contains("flat_pattern("))
        .collect();
    let sheet = format!("import {{ steel }} from \"./materials.module\"\n\n{flat}{steel}");
    let cost = |table: Option<&str>| {
        let texts = files(table).into_iter();
        let mut texts: std::collections::BTreeMap<_, _> = texts
            .map(|(p, t)| (p, t.as_str().unwrap().to_owned()))
            .collect();
        texts.insert(
            "/p/materials.module".into(),
            "material steel = { mass_density = 7850 kg/m^3 }\n".into(),
        );
        let values = json!({ "process": "machining", "price": 5, "rate": 60, "removal_rate": 20 });
        let request = AnalyzeRequest {
            command: "evaluate.cost".into(),
            values: values.as_object().unwrap().clone(),
            selection: Vec::new(),
        };
        // Without a host lending its workspace, only the files passed can give the size.
        analyze("/p/sheet.part", &sheet, &texts, &request)
    };
    let stock = |thickness: u32| {
        let table = format!("gauge,thickness_mm,bend_radius_mm,k_factor\nA,{thickness},4,0.4\n");
        let found = cost(Some(&table)).unwrap();
        found.data["input"]["facts"]["stock_volume"]
            .as_f64()
            .unwrap()
    };
    let ratio = stock(6) / stock(3);
    assert!((ratio - 2.0).abs() < 0.02, "{ratio}");
    let error = cost(None).unwrap_err();
    assert_eq!(error, "sheet.part can't read tables/shop.csv");
}

/// An arm on a hinge that swings into a stop, and a sheet metal part `far` out of the way.
const HINGE: &str = "import { block } from \"./block.part\"\nimport { sheet } from \"./sheet.part\"\n\nassembly hinge {\n    instance base : block\n    instance arm : block = {\n        fixed = false\n        placement = offset(translation = [0 mm, 0 mm, 15 mm])\n    }\n    instance stop : block = {\n        placement = offset(translation = [-25 mm, 5 mm, 15 mm])\n    }\n    instance far : sheet = {\n        placement = offset(translation = [500 mm, 0 mm, 0 mm])\n    }\n    connector pivot = { occurrence = [{ name = base }], anchor = explicit(offset = { translation = [0 mm, 0 mm, 15 mm] }) }\n    connector root = { occurrence = [{ name = arm }], anchor = origin }\n    mate hinge = { kind = { mate = revolute }, a = pivot, b = root }\n    motion swing = { duration = 2 s, drives = [{ mate = hinge, from = 0 deg, to = 90 deg }] }\n}\n";
const BLOCK: &str = "part block {\n    sketch s1 on origin.xy {\n        l1 = line(start = [0 mm, 0 mm], end = [20 mm, 0 mm])\n        l2 = line(start = [20 mm, 0 mm], end = [20 mm, 20 mm])\n        l3 = line(start = [20 mm, 20 mm], end = [0 mm, 20 mm])\n        l4 = line(start = [0 mm, 20 mm], end = [0 mm, 0 mm])\n    }\n    feature body = extrude(profile = sketch.s1, distance = 15 mm)\n    output block = { body = feature.body.body }\n}\n";

fn hinge(assembly: &str, table: Option<&str>) -> Map<String, Value> {
    let mut all = files(table);
    all.insert("/p/block.part".into(), BLOCK.into());
    all.insert("/p/hinge.assembly".into(), assembly.into());
    all
}

/// A collision that is found is reported with the part that couldn't be checked; without one,
/// the collisions are unknown.
#[test]
fn a_motion_names_the_part_it_cant_check() {
    let why = "far: sheet.part can't read tables/shop.csv";
    let collisions = |assembly: &str, table: Option<&str>| {
        let values = json!({ "mode": "highlight" });
        let request = json!({ "command": "motion.collision", "values": values });
        let all = hinge(assembly, table);
        call("analyze", "hinge.assembly", &request, &all)
    };
    let found = collisions(HINGE, None);
    let summary = found["summary"]
        .as_str()
        .unwrap_or_else(|| panic!("{found}"));
    assert!(summary.starts_with("1 pair in contact"), "{summary}");
    assert_eq!(found["problems"], json!([why]));
    let clear = HINGE.replace("[-25 mm, 5 mm, 15 mm]", "[-250 mm, 5 mm, 15 mm]");
    let found = collisions(&clear, None);
    let summary = found["summary"].as_str().unwrap();
    assert!(
        summary.starts_with("Collisions unknown for 1 part"),
        "{summary}"
    );
    assert_eq!(found["problems"], json!([why]));
    let found = collisions(&clear, Some(TABLE));
    let summary = found["summary"].as_str().unwrap();
    assert!(summary.starts_with("No collisions"), "{summary}");
}

/// A drag that stops at contact needs every part's size, not only the dragged one's; a drag that
/// doesn't stop there goes on.
#[test]
fn a_drag_that_stops_at_contact_needs_every_table() {
    let drag = |collisions: bool, table: Option<&str>| {
        let all = hinge(HINGE, table);
        let out = call("compile", "hinge.assembly", &json!({}), &all);
        let rows = out["projection"]["data"]["occurrences"].as_array().unwrap();
        let arm = rows.iter().find(|r| r["path"] == "arm").unwrap()["uuid"].clone();
        let component = format!("occurrence:{}", arm.as_str().unwrap());
        let values = json!({ "component": [component], "dx": -20, "collisions": collisions });
        let request = json!({ "command": "motion.drag", "values": values });
        call("edit", "hinge.assembly", &request, &all)
    };
    let out = drag(true, None);
    assert_eq!(out["ok"], false, "{out}");
    let want = "can't stop at contact: far: sheet.part can't read tables/shop.csv. Put the file back, or turn off stopping at contact.";
    assert!(out.to_string().contains(want), "{out}");
    assert_eq!(drag(false, None)["ok"], true);
    assert_eq!(drag(true, Some(TABLE))["ok"], true);
}
