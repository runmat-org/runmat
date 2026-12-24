//! A flex board in an assembly on OCCT: each occurrence takes the pose its configuration names,
//! its solids are exact at the board's local thickness, and the fit checks name the stiffener,
//! the tail or the component they find.

use runmat_cad_wasm::evaluate::{assembly_clearance, Interference};
use runmat_circuit::fixture::RIGID_FLEX_LAYOUT;
use serde_json::{json, Value};
use std::collections::BTreeMap;

type Files = BTreeMap<String, String>;

const CIRCUIT: &str = "circuit camera_tail {\n    root = main\n    sheet main {\n    }\n}\n";

/// The installed pose's rise, and how far it draws the camera board back (mm): two quarter
/// turns whose neutral surface is `radius` + 0.058 mm from the axis, 14 mm apart.
fn shift(radius: f64) -> (f64, f64) {
    let r = radius + 0.058;
    let l = std::f64::consts::FRAC_PI_2 * r;
    (14.0 - l + 2.0 * r, 14.0 + l - 2.0 * r)
}

/// A 3-axis block as a part, from its low corner's origin.
fn block(name: &str, size: [f64; 3]) -> String {
    let [x, y, z] = size;
    format!("part {name} {{\n    sketch s on origin.xy {{\n        l1 = line(start = [0 mm, 0 mm], end = [{x} mm, 0 mm])\n        l2 = line(start = l1.end, end = [{x} mm, {y} mm])\n        l3 = line(start = l2.end, end = [0 mm, {y} mm])\n        l4 = line(start = l3.end, end = l1.start)\n    }}\n    feature box = extrude(profile = sketch.s, distance = {z} mm)\n    output {name} = {{ body = feature.box.body }}\n}}\n")
}

/// The flex board in `pose` with one block beside it, its low corner at `at`.
fn phone(layout: &str, pose: &str, size: [f64; 3], at: [f64; 3]) -> Files {
    let configuration = match pose {
        "" => String::new(),
        p => format!(" = {{\n        configuration = {{ select = named, name = {p} }}\n    }}"),
    };
    let [x, y, z] = at;
    let assembly = format!("import {{ camera_tail, housing }} from \".\"\n\nassembly phone {{\n    instance camera : camera_tail{configuration}\n    instance frame : housing = {{\n        placement = offset(translation = [{x} mm, {y} mm, {z} mm])\n    }}\n}}\n");
    // A project's layout names its schematic; the fixture stands alone.
    let layout = layout.replacen(
        "layout camera_tail {\n",
        "import { camera_tail } from \"./camera_tail.circuit\"\n\nlayout camera_tail {\n    circuit = camera_tail\n",
        1,
    );
    [
        ("/p/camera_tail.circuit".to_owned(), CIRCUIT.to_owned()),
        ("/p/camera_tail.circuit.layout".to_owned(), layout),
        ("/p/housing.part".to_owned(), block("housing", size)),
        ("/p/phone.assembly".to_owned(), assembly),
    ]
    .into()
}

fn check(files: &Files, clearance_mm: f64) -> Interference {
    let path = "/p/phone.assembly";
    let found =
        assembly_clearance(path, &files[path], files, None, clearance_mm * 1e-3).expect("resolves");
    assert!(found.errors.is_empty(), "{:?}", found.errors);
    assert_eq!(found.parts, 2);
    found
}

fn call(name: &str, args: Value) -> Value {
    let request = json!({ "fn": name, "args": args });
    serde_json::from_str(&runmat_geometry_wasm_host::cad::call(&request.to_string())).unwrap()
}

/// The stiffener under the plug is 0.2 mm below the tail, whose bottom is 0.2275 mm up.
const STIFFENER: f64 = 0.2275 - 0.2;

#[test]
fn a_stiffener_that_touches_the_housing_is_found_and_named() {
    let (rise, back) = shift(1.2);
    let size = [4.0, 6.0, 2.0];
    // A ledge under the folded plug's stiffener (x from 74 to 80 mm on the flat pattern).
    let ledge = |gap: f64| [75.0 - back, 7.0, rise + STIFFENER - gap - size[2]];
    let at = |gap: f64| {
        check(
            &phone(RIGID_FLEX_LAYOUT, "installed", size, ledge(gap)),
            0.1,
        )
    };

    let touching = at(0.0);
    assert!(touching.overlaps.is_empty(), "{touching:?}");
    assert_eq!(touching.near.len(), 1, "{touching:?}");
    assert!(touching.near[0].distance < 1e-8, "{touching:?}");
    let names = touching.near[0].bodies.as_ref().expect("named");
    assert_eq!(names[0], "stiffener:backing");

    let near = at(0.06);
    assert!((near.near[0].distance - 0.06e-3).abs() < 1e-8, "{near:?}");
    let clear = at(0.15);
    assert!(
        clear.near.is_empty() && clear.overlaps.is_empty(),
        "{clear:?}"
    );

    // Pushed 0.05 mm into the plate: 4 x 6 mm of overlap.
    let into = at(-0.05);
    assert_eq!(into.overlaps.len(), 1, "{into:?}");
    assert!(
        (into.overlaps[0].volume - 24.0 * 0.05 * 1e-9).abs() < 1e-13,
        "{into:?}"
    );
    assert_eq!(
        into.overlaps[0].bodies.as_ref().unwrap()[0],
        "stiffener:backing"
    );
}

#[test]
fn a_tail_trapped_under_a_bracket_is_found_flat_and_clears_when_folded() {
    // The bracket crosses the tail between the bends, 0.04 mm over its 0.116 mm.
    let size = [4.0, 10.0, 1.0];
    let at = [33.0, 5.0, 0.3435 + 0.04];
    let flat = check(&phone(RIGID_FLEX_LAYOUT, "", size, at), 0.1);
    assert_eq!(flat.near.len(), 1, "{flat:?}");
    assert!((flat.near[0].distance - 0.04e-3).abs() < 1e-8, "{flat:?}");
    assert_eq!(flat.near[0].bodies.as_ref().unwrap()[0], "board");
    let lower = [at[0], at[1], 0.3435 - 0.05];
    let trapped = check(&phone(RIGID_FLEX_LAYOUT, "", size, lower), 0.0);
    // 4 mm of the 6 mm wide tail, 0.05 mm deep.
    assert!(
        (trapped.overlaps[0].volume - 24.0 * 0.05 * 1e-9).abs() < 1e-13,
        "{trapped:?}"
    );
    let folded = check(&phone(RIGID_FLEX_LAYOUT, "installed", size, at), 0.1);
    assert!(
        folded.near.is_empty() && folded.overlaps.is_empty(),
        "{folded:?}"
    );
}

#[test]
fn a_radius_edit_is_checked_again_at_the_new_fold() {
    // The tail stands `x` from the fixed end after the first fold; a wall is 0.05 mm past it.
    let outer = |radius: f64| {
        let r = radius + 0.058;
        28.0 - std::f64::consts::FRAC_PI_4 * r + r + 0.058
    };
    let at = [outer(1.2) + 0.05, 5.0, 4.0];
    let size = [2.0, 10.0, 6.0];
    let tight = check(&phone(RIGID_FLEX_LAYOUT, "installed", size, at), 0.02);
    assert!(
        tight.near.is_empty() && tight.overlaps.is_empty(),
        "{tight:?}"
    );
    let wider = RIGID_FLEX_LAYOUT.replacen("radius = 1.2 mm", "radius = 1.9 mm", 1);
    let hit = check(&phone(&wider, "installed", size, at), 0.02);
    let depth = outer(1.9) - at[0];
    assert!(depth > 0.0 && depth < 0.116, "{depth}");
    // 6 mm of width and height of the standing tail, `depth` deep.
    let want = 36.0 * depth * 1e-9;
    assert!(
        (hit.overlaps[0].volume - want).abs() < 1e-3 * want,
        "{hit:?} {want}"
    );
}

#[test]
fn the_view_draws_each_occurrence_in_its_pose_and_a_wrong_one_says_why() {
    let far = ([1.0, 1.0, 1.0], [0.0, 40.0, 0.0]);
    let compile = |files: &Files| {
        let path = "/p/phone.assembly";
        let all = serde_json::to_string(files).unwrap();
        call("compile", json!([path, files[path], all, "{}"]))
    };
    let errors = |v: &Value| -> Vec<String> {
        let rows = v["diagnostics"].as_array().into_iter().flatten();
        rows.filter(|d| d["severity"] == "error")
            .map(|d| d["message"].as_str().unwrap_or_default().to_owned())
            .collect()
    };
    let high = |v: &Value| {
        let prototypes = v["display"]["data"]["prototypes"].as_array().unwrap();
        let board = prototypes
            .iter()
            .find(|p| p.to_string().contains("camera_tail"))
            .unwrap();
        board["shape"]["part"]["bounds"]["max"][2]
            .as_f64()
            .or_else(|| board["part"]["bounds"]["max"][2].as_f64())
            .unwrap_or_else(|| panic!("{:?}", board.as_object().unwrap().keys()))
    };
    let flat = compile(&phone(RIGID_FLEX_LAYOUT, "", far.0, far.1));
    let folded = compile(&phone(RIGID_FLEX_LAYOUT, "installed", far.0, far.1));
    assert!(
        errors(&flat).is_empty() && errors(&folded).is_empty(),
        "{:?}",
        errors(&folded)
    );
    assert!((high(&folded) - high(&flat) - shift(1.2).0 * 1e-3).abs() < 1e-5);

    let unknown = compile(&phone(RIGID_FLEX_LAYOUT, "shut", far.0, far.1));
    let said = errors(&unknown).join("\n");
    assert!(
        said.contains("shut") && said.contains("installed"),
        "{said}"
    );
    let loose = RIGID_FLEX_LAYOUT.replacen("folding = { fixed = J1,", "folding = { fixed = J9,", 1);
    let refused = compile(&phone(&loose, "installed", far.0, far.1));
    let said = errors(&refused).join("\n");
    assert!(said.contains("draws flat") && said.contains("J9"), "{said}");
}

#[test]
fn a_folded_board_exports_as_named_solids() {
    let files = phone(RIGID_FLEX_LAYOUT, "", [1.0; 3], [0.0; 3]);
    let path = "/p/camera_tail.circuit.layout";
    let export = |values: Value| {
        let request = json!({ "command": "board.export", "values": values });
        let all = serde_json::to_string(&files).unwrap();
        call(
            "export",
            json!([path, files[path], all, request.to_string()]),
        )
    };
    let out = export(json!({ "pose": "installed" }));
    assert_eq!(out["ok"], true, "{out}");
    let step = out["text"].as_str().unwrap();
    assert!(step.contains("'stiffener:backing'") && step.contains("'board'"));
    assert!(step.contains("'solder mask top'") && step.contains("'solder mask bottom'"));
    assert!(
        out["notes"].as_array().unwrap().is_empty(),
        "{}",
        out["notes"]
    );
    // Without the copper the film is in the board's own solids, and the layers say so.
    assert_eq!(
        out["layers"],
        json!(["solder mask", "coverlay, as part of the board"])
    );
    let out = export(json!({ "pose": "installed", "copper": true }));
    let step = out["text"].as_str().unwrap();
    for name in ["copper F.Cu", "copper In1.Cu", "coverlay bottom"] {
        assert!(step.contains(&format!("'{name}'")), "{name}");
    }
    assert!(
        out["notes"].as_array().unwrap().is_empty(),
        "{}",
        out["notes"]
    );
    assert_eq!(
        out["layers"],
        json!(["solder mask", "outer copper", "coverlay"])
    );
    let out = export(json!({ "pose": "shut" }));
    assert_eq!(out["ok"], false);
    assert!(out["message"].as_str().unwrap().contains("shut"), "{out}");
}

/// The Component configuration command on the camera board.
fn configure(files: &Files, name: &str) -> Value {
    let path = "/p/phone.assembly";
    let (index, _, _) =
        runmat_cad_wasm::runtime::compile_assembly(path, &files[path], files).unwrap();
    let rows = index["occurrences"].as_array().unwrap();
    let camera = rows.iter().find(|r| r["path"] == "camera").unwrap();
    let request = json!({
        "command": "assembly.component-configuration",
        "values": { "configuration": name },
        "selection": [format!("occurrence:{}", camera["uuid"].as_str().unwrap())],
    });
    let out = runmat_cad_wasm::edit::edit_json(path, &files[path], files, &request.to_string());
    serde_json::from_str(&out).unwrap()
}

#[test]
fn the_configuration_command_sets_a_board_s_pose_and_lists_the_ones_it_has() {
    let files = phone(RIGID_FLEX_LAYOUT, "", [4.0, 6.0, 2.0], [0.0, 0.0, -50.0]);
    let set = configure(&files, "installed");
    assert_eq!(set["ok"], true, "{set}");
    let text = set["files"][0]["text"].as_str().unwrap();
    assert!(
        text.contains("configuration = { select = named, name = installed }"),
        "{text}"
    );
    let wrong = configure(&files, "sideways");
    assert_eq!(wrong["ok"], false, "{wrong}");
    let message = wrong["message"].as_str().unwrap();
    assert!(
        message.contains("default") && message.contains("installed"),
        "{message}"
    );
}
