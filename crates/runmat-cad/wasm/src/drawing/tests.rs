//! The drawing compile: displays, measured values, sections, details and auto-drawing.

use super::*;

const BRACKET: &str = include_str!("../../../tests/corpus/documents/bracket.part");

/// [`BRACKET`] without `round_missing`, the fillet it has on an edge that isn't there: a part
/// that regenerates with no error.
pub(crate) fn sound_bracket() -> String {
    let at = |text: &str| BRACKET.find(text).expect("the bracket's text");
    let (from, to) = (at("    feature round_missing"), at("    output bracket"));
    format!("{}{}", &BRACKET[..from], &BRACKET[to..])
}
pub(crate) const DRAWING: &str = "import { bracket } from \"./bracket.part\"\n\ndrawing bracket {\n    format a3 = {\n        size = iso(name = A3)\n        title_block = [\n            { label = \"Part number\", source = property(name = part_number) },\n        ]\n    }\n\n    sheet s1 {\n        format = a3\n        scale = 1/1\n        projection = third_angle\n\n        view front = standard(\n            orientation = front,\n            model = bracket,\n            at = [100, 100] mm,\n            display = hidden_lines,\n        )\n        view top = projected(\n            from = front,\n            direction = up,\n            model = bracket,\n            at = [100, 200] mm,\n            display = hidden_lines,\n        )\n    }\n}\n";

/// Export compiled fixture data only when the caller selects a destination.
/// Public tests use repository-owned designs and require no sibling checkout.
fn desktop_fixture(name: &str, json: &str) {
    if let Ok(dir) = std::env::var("RUNMAT_DESKTOP_FIXTURES") {
        let dir = std::path::PathBuf::from(dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(name), json).unwrap();
    }
}

#[test]
fn each_sheet_carries_its_standards_drafting_style() {
    let files: Files = [("/p/bracket.part".to_owned(), BRACKET.to_owned())].into();
    let files = crate::test_materials::with(files);
    let out: Value =
        serde_json::from_str(&compile_json("/p/bracket.drawing", DRAWING, &files)).unwrap();
    let style = &out["projection"]["data"]["styles"]["s1"];
    assert_eq!(style["standard"], "iso", "{style}");
    assert!(style["text_height"].as_f64().unwrap() > 0.0, "{style}");
    assert!(
        style["lines"]["visible"].as_f64().unwrap() > style["lines"]["dimension"].as_f64().unwrap(),
        "{style}"
    );
}

#[test]
fn a_drawing_compiles_from_its_text_with_the_displays_of_its_models() {
    let deps = dependencies("/p/bracket.drawing", DRAWING);
    // The model is imported from its file, so the host reads that file.
    assert_eq!(deps, vec!["/p/bracket.part".to_owned()]);
    let files: Files = [("/p/bracket.part".to_owned(), sound_bracket())].into();
    let files = crate::test_materials::with(files);
    let out: Value =
        serde_json::from_str(&compile_json("/p/bracket.drawing", DRAWING, &files)).unwrap();
    assert_eq!(out["projection"]["kind"], "drawing", "{out}");
    let data = &out["projection"]["data"];
    assert_eq!(data["document"]["views"].as_array().map(Vec::len), Some(2));
    // Models are keyed by their workspace path.
    let model = &out["models"]["/p/bracket.part"];
    assert_eq!(model["kind"], "part", "{out}");
    assert!(model["data"]["bodies"]
        .as_array()
        .is_some_and(|b| !b.is_empty()));
    assert_eq!(
        out["diagnostics"].as_array().map(Vec::len),
        Some(0),
        "{out}"
    );
}

/// A part's error is the drawing's too: the views leave out what the failed feature makes.
#[test]
fn a_drawing_names_the_error_of_the_part_it_draws() {
    let files: Files = [("/p/bracket.part".to_owned(), BRACKET.to_owned())].into();
    let files = crate::test_materials::with(files);
    let out: Value =
        serde_json::from_str(&compile_json("/p/bracket.drawing", DRAWING, &files)).unwrap();
    let problems = out["diagnostics"].as_array().expect("diagnostics");
    assert_eq!(problems.len(), 1, "{problems:?}");
    assert_eq!(problems[0]["code"], "cad.xref.publisher_broken");
    assert_eq!(problems[0]["severity"], "error");
    let message = problems[0]["message"].as_str().unwrap();
    assert!(
        message.starts_with("/p/bracket.part has 1 error,") && message.contains("on line 35:"),
        "{message}"
    );
    // It still draws what built.
    let lines = &out["projection"]["data"]["hlr"]["front"]["visible"];
    assert!(lines.as_array().is_some_and(|l| !l.is_empty()));
}

/// A standard drawing of the public bracket fixture: three views at 2:1, section
/// A–A through the hole, detail B of the round, model dimensions, a hole callout and a
/// GD&T frame from the part's PMI.
#[test]
fn the_standard_drawing_measures_its_model_and_cuts_its_section() {
    const PART: &str = include_str!("../../../tests/fixtures/drawing/bracket.part");
    const STANDARD: &str = include_str!("../../../tests/fixtures/drawing/standard.drawing");
    let files: Files = [("/p/bracket.part".to_owned(), PART.to_owned())]
        .into_iter()
        .collect();
    let files = crate::test_materials::with(files);
    let compiled = compile_json("/p/standard.drawing", STANDARD, &files);
    desktop_fixture("standard.drawing.compiled.json", &compiled);
    let out: Value = serde_json::from_str(&compiled).unwrap();
    let data = &out["projection"]["data"];
    assert_eq!(
        out["diagnostics"].as_array().map(Vec::len),
        Some(0),
        "{}",
        out["diagnostics"]
    );
    assert_eq!(
        data["diagnostics"].as_array().map(Vec::len),
        Some(0),
        "{}",
        data["diagnostics"]
    );
    let text = &data["text"];
    assert_eq!(text["width"], "80");
    assert_eq!(text["thickness"], "10");
    assert_eq!(text["depth"], "50");
    assert_eq!(text["hole"], "⌀4 THRU");
    assert_eq!(text["parallel"], "∥|0.05|A");
    // The width's references: the two side faces, 80 mm apart along x.
    let w = &data["anchors"]["width"];
    assert!(
        (w[1][0].as_f64().unwrap() - w[0][0].as_f64().unwrap() - 80.0).abs() < 1e-3,
        "{w}"
    );
    // Every feature located and sized (ASME Y14.5): the cut's 20 x 10 and its position
    // from the datum edges, and the hole's position to its axis.
    for (id, value) in [
        ("cut_width", "20"),
        ("cut_height", "10"),
        ("cut_x", "20"),
        ("cut_y", "20"),
        ("hole_x", "60"),
        ("hole_y", "10"),
    ] {
        assert_eq!(text[id], value, "{id}: {text}");
    }
    // A planar reference carries its box; the hole (a cylinder) locates by its axis.
    let e = &data["extents"]["hole_x"];
    assert!(e[0].is_array() && e[1].is_null(), "{e}");
    let rows = data["title_blocks"]["s1"].to_string();
    assert!(
        rows.contains("Aluminum") && rows.contains("BR-100") && rows.contains("2:1"),
        "{rows}"
    );
    // Section A–A: the cut through the hole's axis, hatched in two pieces either side of
    // the hole, and its cutting line on the top view at y = 10 mm.
    let section = &data["hlr"]["a_a"];
    let hatch = section["hatch"].as_array().map(Vec::len).unwrap_or(0);
    assert!(hatch >= 2, "{} hatch loops", hatch);
    assert_eq!(section["cut"]["view"], "top");
    assert!(
        (section["cut"]["at"].as_f64().unwrap() - 10.0).abs() < 1e-6,
        "{}",
        section["cut"]
    );
    assert!(section["hidden"].as_array().is_some_and(|h| h.is_empty()));
    // The section's lines take clicks: the edges (or their parts) the cut leaves.
    let count = |v: &Value| v["picks"].as_array().map_or(0, Vec::len);
    let (cut_picks, top_picks) = (count(section), count(&data["hlr"]["top"]));
    assert!(
        cut_picks > 0 && cut_picks <= top_picks,
        "section picks {cut_picks}, top picks {top_picks}"
    );
    assert!(section["picks"].as_array().unwrap().iter().all(
        |p| p["reference"].is_string() && p["points"].as_array().is_some_and(|a| a.len() >= 4)
    ));
    // Detail B: centred on the rounded edge as the right view sees it (y = 0, z = 10).
    let c = &data["hlr"]["b"]["detail"]["center"];
    let (u, v) = (c[0].as_f64().unwrap(), c[1].as_f64().unwrap());
    assert!(u.abs() < 1.6 && (v - 10.0).abs() < 1.6, "{c}");
}

/// A model whose imported file is missing is an error that names the file.
#[test]
fn a_model_no_file_declares_is_an_error_that_names_it() {
    let out: Value = serde_json::from_str(&compile_json(
        "/p/bracket.drawing",
        DRAWING,
        &crate::test_materials::files(),
    ))
    .unwrap();
    let messages: Vec<&str> = out["diagnostics"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|d| d["severity"] == "error")
        .filter_map(|d| d["message"].as_str())
        .collect();
    assert!(
        messages
            .iter()
            .any(|m| m.contains("`./bracket.part` is neither a design file")),
        "{out}"
    );
}

#[test]
fn an_empty_file_is_an_empty_drawing() {
    let out: Value = serde_json::from_str(&compile_json(
        "/p/new.drawing",
        "\n  \n",
        &crate::test_materials::files(),
    ))
    .unwrap();
    assert_eq!(out["projection"]["kind"], "drawing", "{out}");
    let document = &out["projection"]["data"]["document"];
    assert_eq!(
        document["sheets"].as_array().map(Vec::len),
        Some(0),
        "{out}"
    );
    assert!(out["diagnostics"]
        .as_array()
        .is_some_and(|d| d.iter().all(|d| d["severity"] != "error")));
}

#[test]
fn syntax_errors_are_diagnostics() {
    let out: Value = serde_json::from_str(&compile_json(
        "/p/x.drawing",
        "drawing x {",
        &crate::test_materials::files(),
    ))
    .unwrap();
    assert!(out.get("projection").is_none());
    assert!(!out["diagnostics"].as_array().unwrap().is_empty());
}

#[test]
fn auto_drawing_lays_out_views_a_section_and_hole_callouts() {
    const PART: &str = include_str!("../../../tests/fixtures/drawing/bracket.part");
    let files: Files = [("/p/bracket.part".to_owned(), PART.to_owned())]
        .into_iter()
        .collect();
    let files = crate::test_materials::with(files);
    let values = serde_json::json!({ "model": "bracket.part" });
    let (change, summary) =
        auto::auto("/p/auto.drawing", "", &files, values.as_object().unwrap()).unwrap();
    assert!(
        summary.contains("2:1") && summary.contains("section A-A"),
        "{summary}"
    );
    let out: Value =
        serde_json::from_str(&compile_json("/p/auto.drawing", &change.source, &files)).unwrap();
    let data = &out["projection"]["data"];
    assert_eq!(
        data["diagnostics"].as_array().map(Vec::len),
        Some(0),
        "{}\n{}",
        data["diagnostics"],
        change.source
    );
    assert_eq!(data["document"]["views"].as_array().map(Vec::len), Some(4));
    assert_eq!(data["text"]["width"], "80");
    assert_eq!(data["text"]["depth"], "50");
    assert_eq!(data["text"]["thickness"], "10");
    assert_eq!(data["text"]["hole1"], "⌀4 THRU");
    assert!(data["hlr"]["a_a"]["hatch"]
        .as_array()
        .is_some_and(|h| !h.is_empty()));
    // Run again: the drawing keeps its sheet and gains fresh names.
    let (again, _) = auto::auto(
        "/p/auto.drawing",
        &change.source,
        &files,
        values.as_object().unwrap(),
    )
    .unwrap();
    assert!(
        again.source.contains("view front2 = standard("),
        "{}",
        again.source
    );
    assert_eq!(again.source.matches("sheet s1 {").count(), 1);
}

/// A parts list counts a part by its part number: four brackets set to two widths are one line,
/// quantity 4. A part with no `description` reads its output's name as words.
#[test]
fn a_parts_list_on_the_title_block_steps_left_of_the_right_centring_mark() {
    // Ten pins of different sizes on A4: the parts list on the title block reaches past the
    // right centring mark at mid-height.
    let pin = "part pin {\n    input radius : length = 2 mm\n    sketch s on origin.xy {\n        c = circle(center = [0 mm, 0 mm], radius = input.radius)\n    }\n    feature body = extrude(profile = sketch.s, distance = 4 mm)\n    output pin = { body = feature.body.body }\n}\n";
    let uses: String = (1..=10)
        .map(|k| format!("    instance p{k} : pin = {{\n        inputs = {{ radius = {k} mm }}\n        placement = offset(translation = [{} mm, 0 mm, 0 mm])\n    }}\n", 30 * k))
        .collect();
    let rig = format!("import {{ pin }} from \"./pin.part\"\n\nassembly rig {{\n{uses}}}\n");
    let drawing = "import { rig } from \"./rig.assembly\"\n\ndrawing rig {\n    format a4 = { size = iso(name = A4), title_block = [] }\n\n    sheet s1 {\n        format = a4\n        scale = 1/5\n        projection = third_angle\n\n        view iso = standard(orientation = isometric, model = rig, at = [70, 120] mm, display = visible_lines)\n\n        table parts = bom(view = iso)\n    }\n}\n";
    let files: Files = [
        ("/p/pin.part".to_owned(), pin.to_owned()),
        ("/p/rig.assembly".to_owned(), rig),
    ]
    .into();
    let files = crate::test_materials::with(files);
    let out: Value =
        serde_json::from_str(&compile_json("/p/rig.drawing", drawing, &files)).unwrap();
    let layout = &out["projection"]["data"]["layouts"]["s1"];
    let lines = out["projection"]["data"]["bom_tables"]["parts"]["lines"]
        .as_array()
        .map_or(0, |l| l.len());
    assert_eq!(lines, 10, "{}", out["projection"]["data"]["bom_tables"]);
    assert!(
        layout["findings"].as_array().is_some_and(|f| f.is_empty()),
        "{}",
        layout["findings"]
    );
    let mut b = [f64::MAX, f64::MAX, f64::MIN, f64::MIN];
    for p in layout["primitives"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|p| p["id"] == "table:parts")
    {
        let s = &p["shape"];
        let pts: Vec<f64> = match s["type"].as_str() {
            Some("rect") => {
                let (x, y, w, h) = (
                    s["x"].as_f64().unwrap(),
                    s["y"].as_f64().unwrap(),
                    s["w"].as_f64().unwrap(),
                    s["h"].as_f64().unwrap(),
                );
                vec![x, y, x + w, y + h]
            }
            Some("polyline") => s["points"]
                .as_array()
                .unwrap()
                .iter()
                .filter_map(Value::as_f64)
                .collect(),
            _ => vec![],
        };
        for c in pts.chunks(2) {
            b = [
                b[0].min(c[0]),
                b[1].min(c[1]),
                b[2].max(c[0]),
                b[3].max(c[1]),
            ];
        }
    }
    // A4: the frame's right edge is at 287 mm and the mark reaches 5 mm in at 105 mm.
    assert!(
        b[1] < 105.0 && b[3] > 105.0,
        "the table does not reach the mark's height: {b:?}"
    );
    assert!(
        b[2] <= 287.0 - 5.0 - 1.0,
        "the table runs into the centring mark: {b:?}"
    );
    assert!(
        b[2] >= 287.0 - 5.0 - 4.0,
        "the table left the title block's corner: {b:?}"
    );
}

#[test]
fn a_parts_list_groups_one_part_number_and_fills_its_description() {
    let rig = "import { bracket } from \"./bracket.part\"\n\nassembly rig {\n    instance a : bracket\n    instance b : bracket = {\n        placement = offset(translation = [100 mm, 0 mm, 0 mm])\n    }\n    instance c : bracket = {\n        inputs = { width = 90 mm }\n        placement = offset(translation = [0 mm, 100 mm, 0 mm])\n    }\n    instance d : bracket = {\n        inputs = { width = 70 mm }\n        placement = offset(translation = [100 mm, 100 mm, 0 mm])\n    }\n}\n";
    let drawing = "import { rig } from \"./rig.assembly\"\n\ndrawing rig {\n    format a3 = { size = iso(name = A3), title_block = [] }\n\n    sheet s1 {\n        format = a3\n        scale = 1/5\n        projection = third_angle\n\n        view iso = standard(orientation = isometric, model = rig, at = [150, 150] mm, display = visible_lines)\n\n        table parts = bom(view = iso)\n    }\n\n    annotation b1 = balloon(occurrence = [{ name = c }], table = parts, view = iso)\n}\n";
    let files: Files = [
        ("/p/bracket.part".to_owned(), BRACKET.to_owned()),
        ("/p/rig.assembly".to_owned(), rig.to_owned()),
    ]
    .into();
    let files = crate::test_materials::with(files);
    let out: Value =
        serde_json::from_str(&compile_json("/p/rig.drawing", drawing, &files)).unwrap();
    let table = &out["projection"]["data"]["bom_tables"]["parts"];
    let lines = table["lines"]
        .as_array()
        .unwrap_or_else(|| panic!("{}", out["diagnostics"]));
    assert_eq!(lines.len(), 1, "{table}");
    assert_eq!(lines[0]["quantity"], 4, "{table}");
    assert_eq!(
        lines[0]["cells"],
        serde_json::json!(["1", "BR-100", "Bracket", "Aluminum", "4"]),
        "{table}"
    );
    assert!(
        table["diagnostics"]["diagnostics"]
            .as_array()
            .is_none_or(|d| d.is_empty()),
        "{table}"
    );
    // The balloon on the widened bracket reads the line's number.
    let layout = &out["projection"]["data"]["layouts"]["s1"];
    assert!(
        layout["findings"].as_array().is_some_and(|f| f.is_empty()),
        "{}",
        layout["findings"]
    );
}

/// A section's plane can be an origin plane: the cutting line crosses the parent view through
/// the model's origin. A face reference there still works, and a datum feature is an error that
/// says what a section takes.
#[test]
fn a_section_cuts_through_an_origin_plane() {
    let files: Files = [("/p/bracket.part".to_owned(), sound_bracket())].into();
    let files = crate::test_materials::with(files);
    let with = |plane: &str| {
        let text = DRAWING.replacen(
            "\n    }\n}\n",
            &format!("\n        view a_a = section(from = top, plane = {plane}, label = A, model = {{ part = bracket }}, at = [250, 200] mm, display = visible_lines)\n    }}\n}}\n"),
            1,
        );
        let out: Value =
            serde_json::from_str(&compile_json("/p/bracket.drawing", &text, &files)).unwrap();
        out
    };
    // The compile's own problems, and the drawing check's (in the projection's data).
    let findings = |out: &Value| {
        let mut all: Vec<Value> = Vec::new();
        for list in [
            &out["diagnostics"],
            &out["projection"]["data"]["diagnostics"],
        ] {
            all.extend(list.as_array().into_iter().flatten().cloned());
        }
        all
    };
    // origin.zx is the bracket's back face (y = 0): the cut lies on a face and cuts nothing.
    let out = with("origin.zx");
    let cut = &out["projection"]["data"]["hlr"]["a_a"]["cut"];
    assert_eq!(cut["view"], "top", "{cut}");
    assert!(
        cut["at"].as_f64().is_some_and(|at| at.abs() < 1e-6),
        "{cut}"
    );
    let messages = Value::Array(findings(&out)).to_string();
    assert!(
        messages.contains("section a_a cuts no material"),
        "{messages}"
    );
    // Moved 25 mm into the part, through the pocket: hatched, either side of it.
    for plane in [
        "origin.zx, offset = 25 mm",
        "origin.zx, offset = 25 mm, keep_other_side = true",
    ] {
        let out = with(plane);
        assert_eq!(findings(&out), Vec::<Value>::new(), "{plane}");
        let section = &out["projection"]["data"]["hlr"]["a_a"];
        assert!(
            section["cut"]["at"]
                .as_f64()
                .is_some_and(|at| (at - 25.0).abs() < 1e-6),
            "{plane}: {}",
            section["cut"]
        );
        let loops = section["hatch"].as_array().map_or(0, Vec::len);
        assert!(loops >= 2, "{plane}: {loops} hatch loops");
        // The sheet draws the hatch on the view.
        let hatched = out["projection"]["data"]["layouts"]
            .to_string()
            .matches("\"hatch\"")
            .count();
        assert!(hatched > 0, "{plane}: no hatch on the sheet");
    }
    let out = with("plane.nowhere");
    let messages = Value::Array(findings(&out)).to_string();
    assert!(
        messages.contains("a section cuts through a face or an origin plane"),
        "{messages}"
    );
}

/// A top-level parts list lists each sub-assembly as one line, and a balloon on a
/// sub-assembly occurrence reads that line's number (a general arrangement's parts list).
#[test]
fn a_top_level_parts_list_numbers_balloons_on_sub_assemblies() {
    let pair = "import { bracket } from \"./bracket.part\"\n\nassembly pair {\n    instance a : bracket\n    instance b : bracket = {\n        placement = offset(translation = [100 mm, 0 mm, 0 mm])\n    }\n}\n";
    let rig = "import { pair } from \"./pair.assembly\"\nimport { bracket } from \"./bracket.part\"\n\nassembly rig {\n    instance left : pair\n    instance right : pair = {\n        placement = offset(translation = [0 mm, 100 mm, 0 mm])\n    }\n    instance base : bracket = {\n        placement = offset(translation = [0 mm, 0 mm, -50 mm])\n    }\n}\n";
    let drawing = "import { rig } from \"./rig.assembly\"\n\ndrawing rig {\n    format a3 = { size = iso(name = A3), title_block = [] }\n\n    sheet s1 {\n        format = a3\n        scale = 1/5\n        projection = third_angle\n\n        view iso = standard(orientation = isometric, model = rig, at = [150, 150] mm, display = visible_lines)\n\n        table parts = bom(view = iso, spec = { structure = top_level })\n    }\n\n    annotation b1 = balloon(occurrence = [{ name = left }], table = parts, view = iso)\n    annotation b2 = balloon(occurrence = [{ name = base }], table = parts, view = iso)\n}\n";
    let files: Files = [
        ("/p/bracket.part".to_owned(), BRACKET.to_owned()),
        ("/p/pair.assembly".to_owned(), pair.to_owned()),
        ("/p/rig.assembly".to_owned(), rig.to_owned()),
    ]
    .into();
    let files = crate::test_materials::with(files);
    let out: Value =
        serde_json::from_str(&compile_json("/p/rig.drawing", drawing, &files)).unwrap();
    let data = &out["projection"]["data"];
    // The pair has no description to show (a warning); nothing is an error.
    let errors: Vec<&Value> = data["diagnostics"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|d| d["severity"] == "error")
        .collect();
    assert!(errors.is_empty(), "{errors:?}");
    assert!(data["balloons"]["b1"].is_string(), "{}", data["balloons"]);
    // The balloon on the sub-assembly points at the parts under it.
    let findings = &data["layouts"]["s1"]["findings"];
    assert!(
        findings.as_array().is_some_and(|f| f.is_empty()),
        "{findings}"
    );
    let lines = data["bom_tables"]["parts"]["lines"]
        .as_array()
        .unwrap_or_else(|| panic!("{}", out["diagnostics"]));
    // The pair (2 off) and the base bracket.
    assert_eq!(lines.len(), 2, "{lines:?}");
    let quantities: Vec<i64> = lines
        .iter()
        .filter_map(|l| l["quantity"].as_i64())
        .collect();
    assert_eq!(quantities.iter().sum::<i64>(), 3, "{lines:?}");
}

/// A radius dimension carries its arc's radius, so the sheet ends the leader's arrow on the
/// arc rather than at the arc's centre.
#[test]
fn a_radius_dimension_carries_its_arc_radius() {
    let files: Files = [("/p/bracket.part".to_owned(), BRACKET.to_owned())].into();
    let files = crate::test_materials::with(files);
    let text = DRAWING.replacen(
        "\n}\n",
        "\n    annotation r = dimension(style = radius, references = [feature.h.face.wall(a)], view = top)\n}\n",
        1,
    );
    let out: Value =
        serde_json::from_str(&compile_json("/p/bracket.drawing", &text, &files)).unwrap();
    let r = &out["projection"]["data"]["radii"]["r"];
    assert!(
        r.as_f64().is_some_and(|r| (r - 2.0).abs() < 1e-6),
        "{r} {}",
        out["projection"]["data"]["diagnostics"]
    );
}

/// A parts list's FILE column prints each file relative to the project root (the folder that
/// holds `runmat.toml`), not as the workspace path.
#[test]
fn a_parts_list_prints_files_relative_to_the_project() {
    let pair = "import { bracket } from \"../parts\"\n\nassembly pair {\n    instance a : bracket\n    instance b : bracket = {\n        placement = offset(translation = [100 mm, 0 mm, 0 mm])\n    }\n}\n";
    let drawing = "import { pair } from \"../assemblies\"\n\ndrawing pair {\n    format a3 = { size = iso(name = A3), title_block = [] }\n\n    sheet s1 {\n        format = a3\n        scale = 1/5\n        projection = third_angle\n\n        view iso = standard(orientation = isometric, model = pair, at = [150, 150] mm, display = visible_lines)\n\n        table parts = bom(view = iso, spec = { structure = parts_only, columns = [{ column = item() }, { column = definition() }, { column = quantity() }] })\n    }\n}\n";
    let files: Files = [
        ("/w/proj/runmat.toml".to_owned(), String::new()),
        ("/w/proj/parts/bracket.part".to_owned(), BRACKET.to_owned()),
        (
            "/w/proj/assemblies/pair.assembly".to_owned(),
            pair.to_owned(),
        ),
    ]
    .into();
    let files = crate::test_materials::with(files);
    let out: Value = serde_json::from_str(&compile_json(
        "/w/proj/drawings/pair.drawing",
        drawing,
        &files,
    ))
    .unwrap();
    let table = &out["projection"]["data"]["bom_tables"]["parts"];
    assert_eq!(
        table["lines"][0]["cells"][1], "parts/bracket.part",
        "{table}"
    );
}

/// A part file that makes two outputs (a screen and its case) is two parts-list items, each
/// with its own part number, material and description.
#[test]
fn a_part_with_two_outputs_is_two_parts_list_items() {
    let unit = "import { aluminum_6061, glass } from \"./materials.module\"\n\npart unit {\n    sketch s on origin.xy {\n        c = circle(center = [0 mm, 0 mm], radius = 10 mm)\n    }\n    feature screen = extrude(profile = sketch.s, distance = 2 mm)\n    sketch t on origin.xy {\n        c = circle(center = [40 mm, 0 mm], radius = 10 mm)\n    }\n    feature case = extrude(profile = sketch.t, distance = 5 mm)\n    output screen = { body = feature.screen.body, part_number = \"U-1\", material = \"glass\" }\n    output case = { body = feature.case.body, part_number = \"U-2\", material = \"aluminum_6061\" }\n}\n";
    let rig =
        "import { unit } from \"./unit.part\"\n\nassembly rig {\n    instance unit : unit\n}\n";
    let drawing = "import { rig } from \"./rig.assembly\"\n\ndrawing rig {\n    format a3 = { size = iso(name = A3), title_block = [] }\n\n    sheet s1 {\n        format = a3\n        scale = 1/1\n        projection = third_angle\n\n        view iso = standard(orientation = isometric, model = rig, at = [150, 150] mm, display = visible_lines)\n\n        table parts = bom(view = iso, spec = { structure = parts_only, columns = [{ column = item() }, { column = part_number() }, { column = description() }, { column = material() }, { column = quantity() }] })\n    }\n}\n";
    let files: Files = [
        ("/p/unit.part".to_owned(), unit.to_owned()),
        ("/p/rig.assembly".to_owned(), rig.to_owned()),
    ]
    .into();
    let files = crate::test_materials::with(files);
    let out: Value =
        serde_json::from_str(&compile_json("/p/rig.drawing", drawing, &files)).unwrap();
    let table = out["projection"]["data"]["bom_tables"]["parts"].to_string();
    for text in ["U-1", "U-2", "Glass", "Aluminum 6061", "Screen", "Case"] {
        assert!(table.contains(&format!("\"{text}\"")), "{text}: {table}");
    }
}

/// `centerlines = false` leaves a view's center marks and centerlines out (a floor plan's posts
/// and fixtures); the hole's center mark draws by default.
#[test]
fn a_view_can_leave_its_centerlines_out() {
    let files: Files = [("/p/bracket.part".to_owned(), BRACKET.to_owned())].into();
    let files = crate::test_materials::with(files);
    let centers = |text: &str| {
        let out: Value =
            serde_json::from_str(&compile_json("/p/bracket.drawing", text, &files)).unwrap();
        out["projection"]["data"]["layouts"]["s1"]["primitives"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|p| p["id"] == "view:top" && p["style"] == "center")
            .count()
    };
    assert!(
        centers(DRAWING) > 0,
        "the hole's center mark draws by default"
    );
    let off = DRAWING.replacen(
        "at = [100, 200] mm,\n            display = hidden_lines,\n",
        "at = [100, 200] mm,\n            display = hidden_lines,\n            centerlines = false,\n",
        1,
    );
    assert_ne!(off, DRAWING);
    assert_eq!(centers(&off), 0);
}

/// On an assembly view, a dimension and a level mark name faces of the assembly's occurrences:
/// the value is measured where the assembly places each one, the sheet draws the dimension,
/// and a reference to a face the occurrence's part lacks is reported.
#[test]
fn assembly_view_annotations_measure_their_occurrences_where_they_are_placed() {
    let rig = "import { bracket } from \"./bracket.part\"\n\nassembly rig {\n    instance a : bracket\n    instance b : bracket = {\n        placement = offset(translation = [100 mm, 0 mm, 25 mm])\n    }\n}\n";
    let drawing = "import { rig } from \"./rig.assembly\"\n\ndrawing rig {\n    format a3 = { size = iso(name = A3), title_block = [] }\n\n    sheet s1 {\n        format = a3\n        scale = 1/2\n        projection = third_angle\n\n        view front = standard(orientation = front, model = rig, at = [150, 150] mm, display = visible_lines)\n    }\n\n    annotation overall = dimension(style = linear, references = [feature.body.face.side(s1.l4), feature.body.face.side(s1.l2)], occurrences = [[{ name = a }], [{ name = b }]], view = front)\n    annotation top_b = level(label = \"TOP OF B\", on = feature.body.face.end, occurrence = [{ name = b }], view = front)\n    annotation swing = door_swing(door = [{ name = b }], hinge = start, swing = negative, view = front)\n    annotation bad = dimension(style = linear, references = [feature.body.face.side(s1.l4), feature.body.face.side(s1.l7)], occurrences = [[{ name = a }], [{ name = b }]], view = front)\n}\n";
    let files: Files = [
        ("/p/bracket.part".to_owned(), BRACKET.to_owned()),
        ("/p/rig.assembly".to_owned(), rig.to_owned()),
    ]
    .into();
    let files = crate::test_materials::with(files);
    let out: Value =
        serde_json::from_str(&compile_json("/p/rig.drawing", drawing, &files)).unwrap();
    let data = &out["projection"]["data"];
    assert_eq!(data["text"]["overall"], "180", "{}", data["diagnostics"]);
    assert_eq!(data["text"]["top_b"], "EL. 35", "{}", data["diagnostics"]);
    assert_eq!(data["resolved"]["bad"], false);
    assert!(
        data["diagnostics"].to_string().contains("doesn't have"),
        "{}",
        data["diagnostics"]
    );
    let swing = &data["swings"]["swing"];
    assert!(
        swing["arc"].as_array().is_some_and(|a| a.len() == 17),
        "{swing}"
    );
    let layout = &data["layouts"]["s1"];
    let dims = layout["dimensions"].as_array().unwrap();
    assert!(
        dims.iter()
            .any(|d| d["id"] == "overall" && d["text"] == "180"),
        "{}",
        layout["dimensions"]
    );
    let drawn = |id: &str| {
        layout["primitives"]
            .as_array()
            .unwrap()
            .iter()
            .any(|p| p["id"] == format!("annotation:{id}"))
    };
    assert!(drawn("top_b") && drawn("swing"));
    assert!(layout["primitives"]
        .as_array()
        .unwrap()
        .iter()
        .any(|p| p["shape"]["text"] == "TOP OF B"));
}

/// Grids read the datum planes a skeleton occurrence publishes: the row between them measures
/// the planes' spacing, and each grid ends in a bubble with its label; a level mark reads a
/// published level datum's height.
#[test]
fn grids_and_level_marks_read_a_skeleton_s_published_datums() {
    let skeleton = "part skel {\n    feature g1 = plane.offset(base = origin.yz, distance = 0 mm)\n    feature g2 = plane.offset(base = origin.yz, distance = 120 mm)\n    feature g3 = plane.offset(base = origin.yz, distance = 200 mm)\n    feature floor = plane.offset(base = origin.xy, distance = 30 mm)\n    export grid_1 = datum(datum = feature(feature = g1))\n    export grid_2 = datum(datum = feature(feature = g2))\n    export grid_3 = datum(datum = feature(feature = g3))\n    export floor = datum(datum = feature(feature = floor))\n}\n";
    let rig = "import { skel } from \"./skel.part\"\nimport { bracket } from \"./bracket.part\"\n\nassembly rig {\n    instance skeleton : skel\n    instance a : bracket\n}\n";
    let drawing = "import { rig } from \"./rig.assembly\"\n\ndrawing rig {\n    format a3 = { size = iso(name = A3), title_block = [] }\n\n    sheet s1 {\n        format = a3\n        scale = 1/2\n        projection = third_angle\n\n        view top = standard(orientation = top, model = rig, at = [150, 150] mm, display = visible_lines)\n        view front = standard(orientation = front, model = rig, at = [150, 60] mm, display = visible_lines)\n    }\n\n    annotation grids = grids(occurrence = [{ name = skeleton }], datums = [grid_1, grid_2, grid_3], labels = [\"1\", \"2\", \"3\"], view = top)\n    annotation floor = level(label = \"FLOOR\", datum = floor, occurrence = [{ name = skeleton }], view = front)\n    annotation nope = grids(occurrence = [{ name = skeleton }], datums = [grid_1, grid_9], labels = [\"1\", \"9\"], view = top)\n    annotation grids_front = grids(occurrence = [{ name = skeleton }], datums = [grid_1, grid_2, grid_3], labels = [\"1\", \"2\", \"3\"], view = front)\n}\n";
    let files: Files = [
        ("/p/bracket.part".to_owned(), BRACKET.to_owned()),
        ("/p/skel.part".to_owned(), skeleton.to_owned()),
        ("/p/rig.assembly".to_owned(), rig.to_owned()),
    ]
    .into();
    let files = crate::test_materials::with(files);
    let out: Value =
        serde_json::from_str(&compile_json("/p/rig.drawing", drawing, &files)).unwrap();
    let data = &out["projection"]["data"];
    assert_eq!(data["text"]["grids"], "120 · 80", "{}", data["diagnostics"]);
    assert_eq!(data["text"]["floor"], "EL. 30", "{}", data["diagnostics"]);
    assert_eq!(data["resolved"]["nope"], false);
    assert!(data["diagnostics"]
        .to_string()
        .contains("publishes no datum `grid_9`"));
    let layout = &data["layouts"]["s1"];
    let prims = layout["primitives"].as_array().unwrap();
    let bubbles = prims
        .iter()
        .filter(|p| p["id"] == "annotation:grids" && p["shape"]["type"] == "circle")
        .count();
    assert_eq!(bubbles, 3);
    for label in ["1", "2", "3"] {
        assert!(prims
            .iter()
            .any(|p| p["id"] == "annotation:grids" && p["shape"]["text"] == label));
    }
    let row: Vec<&Value> = layout["dimensions"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|d| d["id"] == "grids")
        .collect();
    assert_eq!(row.len(), 2, "{}", layout["dimensions"]);
    // The same grids on a second view draw their row there too (plans each carry theirs).
    let again = layout["dimensions"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|d| d["id"] == "grids_front")
        .count();
    assert_eq!(again, 2, "{}", layout["findings"]);
}

/// A linear dimension on one picked line (what Smart dimension writes for a single edge): the
/// face the view shows edge-on is measured end to end, its value is the compile's text for it,
/// and the sheet draws it. A face the view shows as an area has no line to measure.
#[test]
fn a_linear_dimension_on_one_line_measures_and_draws_that_line() {
    const PART: &str = include_str!("../../../tests/fixtures/drawing/bracket.part");
    const STANDARD: &str = include_str!("../../../tests/fixtures/drawing/standard.drawing");
    let one = STANDARD.trim_end().strip_suffix('}').unwrap().to_owned()
        + "    annotation edge_top = dimension(style = linear, references = [feature.body.face.side(s1.l1)], view = top)\n"
        + "    annotation edge_front = dimension(style = linear, references = [feature.body.face.side(s1.l4)], view = front, at = [20, 70] mm)\n"
        + "    annotation face_on = dimension(style = linear, references = [feature.body.face.end], view = top)\n"
        + "}\n";
    let files: Files = [("/p/bracket.part".to_owned(), PART.to_owned())].into();
    let files = crate::test_materials::with(files);
    let out: Value =
        serde_json::from_str(&compile_json("/p/standard.drawing", &one, &files)).unwrap();
    let data = &out["projection"]["data"];
    // The top view shows the front side (y = 0) as the plate's 80 mm edge; the front view shows
    // the left side (x = 0) as its 10 mm thickness.
    assert_eq!(data["text"]["edge_top"], "80", "{}", data["text"]);
    assert_eq!(data["text"]["edge_front"], "10", "{}", data["text"]);
    let ends = &data["anchors"]["edge_top"];
    assert_eq!(ends.as_array().map(Vec::len), Some(2), "{ends}");
    let x = |i: usize| ends[i][0].as_f64().unwrap();
    assert!(((x(1) - x(0)).abs() - 80.0).abs() < 1e-3, "{ends}");
    // The top face seen from above is an area, not a line: no value.
    assert_eq!(data["text"]["face_on"], "Dimension", "{}", data["text"]);
    let prims = data["layouts"]["s1"]["primitives"].as_array().unwrap();
    for (id, value) in [("edge_top", "80"), ("edge_front", "10")] {
        let figure = prims
            .iter()
            .any(|p| p["id"] == format!("annotation:{id}") && p["shape"]["text"] == value);
        assert!(figure, "{id} isn't drawn reading {value}");
        let lines = prims
            .iter()
            .filter(|p| p["id"] == format!("annotation:{id}") && p["shape"]["type"] != "text")
            .count();
        assert!(lines >= 2, "{id} draws {lines} lines");
    }
}
