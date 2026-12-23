//! The folding check on OCCT: what a flex board touches on the way from flat to a pose, against
//! the assembly around it and against itself.

use runmat_circuit::fixture::RIGID_FLEX_LAYOUT;
use serde_json::{json, Value};
use std::collections::BTreeMap;

type Files = BTreeMap<String, String>;

const ASSEMBLY: &str = "/p/phone.assembly";
const LAYOUT: &str = "/p/camera_tail.circuit.layout";

/// The camera board in `pose`, and one `size` block with its low corner at `at`, mm.
fn phone(layout: &str, pose: &str, size: [f64; 3], at: [f64; 3]) -> Files {
    let ([x, y, z], [a, b, c]) = (size, at);
    let layout = layout.replacen(
        "layout camera_tail {\n",
        "import { camera_tail } from \"./camera_tail.circuit\"\n\nlayout camera_tail {\n    circuit = camera_tail\n",
        1,
    );
    [
        ("/p/camera_tail.circuit".to_owned(), "circuit camera_tail {\n    root = main\n    sheet main {\n    }\n}\n".to_owned()),
        (LAYOUT.to_owned(), layout),
        ("/p/housing.part".to_owned(), format!("part housing {{\n    sketch s on origin.xy {{\n        l1 = line(start = [0 mm, 0 mm], end = [{x} mm, 0 mm])\n        l2 = line(start = l1.end, end = [{x} mm, {y} mm])\n        l3 = line(start = l2.end, end = [0 mm, {y} mm])\n        l4 = line(start = l3.end, end = l1.start)\n    }}\n    feature box = extrude(profile = sketch.s, distance = {z} mm)\n    output housing = {{ body = feature.box.body }}\n}}\n")),
        (ASSEMBLY.to_owned(), format!("import {{ camera_tail, housing }} from \".\"\n\nassembly phone {{\n    instance camera : camera_tail = {{\n        configuration = {{ select = named, name = {pose} }}\n    }}\n    instance frame : housing = {{\n        placement = offset(translation = [{a} mm, {b} mm, {c} mm])\n    }}\n}}\n")),
    ]
    .into()
}

fn run(files: &Files, path: &str, command: &str, values: Value) -> Value {
    let request = json!({ "command": command, "values": values }).to_string();
    let all = serde_json::to_string(files).unwrap();
    let call = json!({ "fn": "analyze", "args": [path, files[path], all, request] }).to_string();
    let out: Value = serde_json::from_str(&runmat_geometry_wasm_host::cad::call(&call)).unwrap();
    println!("{} | {}", out["summary"], out["settings"]);
    out
}

/// The angle of the bend that is turning at `at` steps, both steps to 90°.
fn turned(at: f64) -> f64 {
    at.fract() * 90.0
}

#[test]
fn a_display_that_clears_flat_and_installed_is_caught_midway() {
    // A rib the plug swings through while the first bend is near 45°.
    let files = phone(
        RIGID_FLEX_LAYOUT,
        "installed",
        [3.0, 6.0, 3.0],
        [63.0, 7.0, 35.0],
    );
    let out = run(&files, ASSEMBLY, "assembly.fold-check", json!({}));
    assert_eq!(out["ok"], true, "{out}");
    let contacts = out["data"]["fold"]["contacts"].as_array().unwrap();
    assert!(!contacts.is_empty(), "{out}");
    let first = &contacts[0];
    let (from, to) = (
        first["from"].as_f64().unwrap(),
        first["to"].as_f64().unwrap(),
    );
    // The tail's line through the fold line meets the rib's lower right corner, (66, 35), at
    // 42.7° and leaves its upper left corner, (63, 38), at 47.4°; the bend's arc and the
    // stiffener's thickness shift each by about a degree.
    assert!((40.0..44.0).contains(&turned(from)), "{first}");
    assert!((46.0..51.0).contains(&turned(to)), "{first}");
    assert_eq!(first["b"], "frame", "{first}");
    assert!(first["volume"].as_f64().unwrap() > 0.0);
    assert!(out["summary"].as_str().unwrap().contains("step 1"), "{out}");
    assert_eq!(out["data"]["fold"]["pose"], "installed");
    let board = out["data"]["fold"]["component"].as_str().unwrap();
    assert!(board.starts_with("occurrence:"), "{out}");
    assert_eq!(out["rows"][0]["items"][0], board, "{out}");
    assert_eq!(first["items"][0], board, "{out}");

    // The rib is clear of the board at both ends of the motion.
    let overlaps = |files: &Files| {
        runmat_cad_wasm::evaluate::assembly_interference(ASSEMBLY, &files[ASSEMBLY], files, None)
            .unwrap()
            .overlaps
            .len()
    };
    assert_eq!(overlaps(&files), 0);
    let flat = phone(
        RIGID_FLEX_LAYOUT,
        "flat",
        [3.0, 6.0, 3.0],
        [63.0, 7.0, 35.0],
    );
    assert_eq!(overlaps(&flat), 0);

    // Out of the way, nothing touches, and the closest pair is told.
    let clear = phone(
        RIGID_FLEX_LAYOUT,
        "installed",
        [3.0, 6.0, 3.0],
        [83.0, 7.0, 35.0],
    );
    let out = run(
        &clear,
        ASSEMBLY,
        "assembly.fold-check",
        json!({ "pose": "installed" }),
    );
    assert_eq!(out["data"]["fold"]["contacts"], json!([]), "{out}");
    let gap = out["data"]["fold"]["closest"]["distance"].as_f64().unwrap();
    // The camera board ends level over the tail it hangs from, closer to that than to the rib.
    assert!(gap > 1e-3 && gap < 3e-3, "{out}");
    // A clearance wider than that gap lists the pair.
    let wide = json!({ "clearance": gap * 1e3 + 1.0 });
    let out = run(&clear, ASSEMBLY, "assembly.fold-check", wide);
    assert!(
        !out["data"]["fold"]["near"].as_array().unwrap().is_empty(),
        "{out}"
    );
}

#[test]
fn a_board_folded_through_itself_says_where_it_meets() {
    let folds = RIGID_FLEX_LAYOUT
        .replacen(
            "radius = 1.2 mm, angle = 90 deg",
            "radius = 1.2 mm, angle = 180 deg",
            1,
        )
        .replacen("angle = -90 deg", "angle = 90 deg", 1)
        .replacen(
            "{ name = lift, bends = [first] }, { name = level, bends = [second] }",
            "{ name = level, bends = [second] }, { name = lift, bends = [first] }",
            1,
        );
    assert_ne!(folds, RIGID_FLEX_LAYOUT);
    let files = phone(&folds, "installed", [1.0; 3], [0.0, 0.0, -90.0]);
    let out = run(&files, LAYOUT, "board.fold-check", json!({}));
    assert_eq!(out["ok"], true, "{out}");
    let contacts = out["data"]["fold"]["contacts"].as_array().unwrap();
    // The camera board, standing up, comes down through the connector's board.
    let first = contacts.iter().find(|c| {
        let names = [&c["a"], &c["b"]].map(|n| n.as_str().unwrap().to_owned());
        names.iter().any(|n| n == "board at J1") && names.iter().any(|n| n.contains("U1"))
    });
    let first = first.unwrap_or_else(|| panic!("{out}"));
    // Each side is a surface the 3D view can color.
    let items = first["items"].as_array().unwrap();
    assert!(
        items
            .iter()
            .all(|i| i.as_str().unwrap().starts_with("board:")),
        "{first}"
    );
    let from = first["from"].as_f64().unwrap();
    // 24 mm up the standing board is as far from the bend as the connector board's far edge:
    // they meet after about 120° of the 180°.
    assert!((from - 1.0 - 120.0 / 180.0).abs() < 0.05, "{first}");
    assert_eq!(first["to"], 2.0, "still in contact at the end: {first}");
    // The laminate's own joints aren't contacts.
    assert!(
        contacts.iter().all(|c| c["from"].as_f64().unwrap() > 1.3),
        "{contacts:?}"
    );

    let plain = phone(RIGID_FLEX_LAYOUT, "installed", [1.0; 3], [0.0, 0.0, -90.0]);
    let out = run(
        &plain,
        LAYOUT,
        "board.fold-check",
        json!({ "pose": "installed" }),
    );
    assert_eq!(out["data"]["fold"]["contacts"], json!([]), "{out}");
    let wrong = run(
        &plain,
        LAYOUT,
        "board.fold-check",
        json!({ "pose": "shut" }),
    );
    assert_eq!(wrong["ok"], false);
    assert!(
        wrong["message"].as_str().unwrap().contains("shut"),
        "{wrong}"
    );
}

#[test]
fn a_component_s_row_lists_the_poses_it_can_take() {
    let files = phone(RIGID_FLEX_LAYOUT, "installed", [1.0; 3], [0.0; 3]);
    let (index, _, _) =
        runmat_cad_wasm::runtime::compile_assembly(ASSEMBLY, &files[ASSEMBLY], &files).unwrap();
    let rows = index["occurrences"].as_array().unwrap();
    let of = |p: &str| rows.iter().find(|r| r["path"] == p).unwrap();
    let camera = of("camera")["configurations"].to_string();
    for pose in ["installed", "half", "folded"] {
        assert!(camera.contains(pose), "{camera}");
    }
    assert!(of("frame").get("configurations").is_none());
}
