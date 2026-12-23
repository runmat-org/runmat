//! A flex board's outer copper and solder mask as STEP on OCCT, and boards placed in an
//! assembly: every file is read back by the exact importer, and its solids' names, volumes and
//! boxes are compared with the sizes the layout states.

use runmat_circuit::fixture::{RIGID_FLEX_LAYOUT, SIDE_KEY_LAYOUT};
use runmat_geometry_core::{
    ExactMassPropertiesEvaluator, GeometryEvaluationControl, GeometryEvaluationError,
};
use serde_json::{json, Value};
use std::collections::BTreeMap;

type Files = BTreeMap<String, String>;

struct Unlimited;
impl GeometryEvaluationControl for Unlimited {
    fn checkpoint(&self) -> Result<(), GeometryEvaluationError> {
        Ok(())
    }
    fn consume_iterations(&self, _count: u64) -> Result<(), GeometryEvaluationError> {
        Ok(())
    }
    fn consume_search_work(&self, _count: u64) -> Result<(), GeometryEvaluationError> {
        Ok(())
    }
    fn consume_allocation_bytes(&self, _count: u64) -> Result<(), GeometryEvaluationError> {
        Ok(())
    }
}

fn export(command: &str, path: &str, files: &Files, values: Value) -> Value {
    runmat_geometry_wasm_host::cad::install_occt();
    let request = json!({ "command": command, "values": values });
    let all = serde_json::to_string(files).unwrap();
    let call = json!({ "fn": "export", "args": [path, files[path], all, request.to_string()] });
    serde_json::from_str(&runmat_geometry_wasm_host::cad::call(&call.to_string())).unwrap()
}

/// Every solid of a STEP file: its product's name and its volume, mm³.
fn solids(out: &Value) -> Vec<(String, f64)> {
    assert_eq!(out["ok"], true, "{}", out["message"]);
    let imported = runmat_geometry_io::import_exact_cad(
        "board.step",
        out["text"].as_str().unwrap().as_bytes(),
        runmat_geometry_io::GeometryFormat::Step,
        &runmat_geometry_io::ExactCadImportOptions::default(),
        &runmat_geometry_io::GeometryImportContext::new(),
    )
    .expect("the STEP reads back");
    let evaluator = runmat_geometry_io::OcctExactEvaluator::new(&imported).unwrap();
    let topology = &imported.topology;
    topology
        .bodies
        .iter()
        .map(|b| {
            let lump = topology.lumps.iter().find(|l| b.lump_ids.contains(&l.id));
            let names = lump
                .and_then(|l| l.solid_ids.first())
                .and_then(|s| imported.entity_names.get(s));
            let volume = evaluator
                .mass_properties(&b.mass_properties_evaluator_id, &Unlimited)
                .unwrap()
                .volume_m3
                .canonical_value();
            let name = names.and_then(|n| n.first().cloned()).unwrap_or_default();
            (name, volume * 1e9)
        })
        .collect()
}

fn volume(solids: &[(String, f64)], name: &str) -> f64 {
    solids.iter().filter(|s| s.0 == name).map(|s| s.1).sum()
}

fn close(got: f64, want: f64, tolerance: f64) {
    assert!(
        (got - want).abs() <= tolerance * want,
        "{got} mm³, not {want}"
    );
}

fn circuit(name: &str) -> String {
    format!("circuit {name} {{\n    root = main\n    sheet main {{\n    }}\n}}\n")
}

/// A project's layout names its schematic; the fixtures stand alone.
fn project_layout(name: &str, text: &str) -> String {
    text.trim_start().replacen(
        &format!("layout {name} {{\n"),
        &format!("import {{ {name} }} from \"./{name}.circuit\"\n\nlayout {name} {{\n    circuit = {name}\n"),
        1,
    )
}

fn alone(name: &str, layout: &str) -> (String, Files) {
    let path = format!("/p/{name}.circuit.layout");
    let files = [
        (format!("/p/{name}.circuit"), circuit(name)),
        (path.clone(), project_layout(name, layout)),
    ];
    (path, files.into())
}

#[test]
fn the_side_key_s_copper_and_film_are_solids_of_their_own_size() {
    let (path, files) = alone("side_key", SIDE_KEY_LAYOUT);
    let out = export("board.export", &path, &files, json!({ "copper": true }));
    let flat = solids(&out);
    // Fingers, dome lands and tracks; less where the dome's lands lie over the tracks.
    let copper = (2.0 * 5.0 + 2.0 * 3.6 + 2.0 * 0.2 * 14.5) * 0.018;
    close(volume(&flat, "copper F.Cu"), copper, 1e-3);
    let film = (125.0 - 16.0 - 3.4 * 3.4) * (0.0125 + 0.0145);
    close(volume(&flat, "coverlay top"), film, 1e-3);
    close(volume(&flat, "board"), 125.0 * 0.025, 1e-3);
    // The whole board is under coverlay: there is no mask to write, and the notes say so.
    assert!(!flat.iter().any(|s| s.0.starts_with("solder mask")));
    assert!(out["notes"].to_string().contains("no solder mask"), "{out}");
    // Bent, each layer keeps its volume but for the small change of radius from the neutral
    // surface.
    let bent = export(
        "board.export",
        &path,
        &files,
        json!({ "copper": true, "pose": "installed" }),
    );
    let bent = solids(&bent);
    close(volume(&bent, "copper F.Cu"), copper, 0.01);
    close(volume(&bent, "coverlay top"), film, 0.01);
}

#[test]
fn a_rigid_flex_board_s_mask_lies_on_its_islands_and_its_copper_on_each_region_s_own_foil() {
    let (path, files) = alone("camera_tail", RIGID_FLEX_LAYOUT);
    let out = export(
        "board.export",
        &path,
        &files,
        json!({ "copper": true, "pose": "installed" }),
    );
    assert!(
        out["notes"].as_array().unwrap().is_empty(),
        "{}",
        out["notes"]
    );
    let made = solids(&out);
    // Two 20 x 20 mm islands, less the coverlay's 0.5 mm reach round each tail's end and, on
    // top, the 1.1 mm square openings of four lands.
    let corner = 0.25 * (1.0 - std::f64::consts::FRAC_PI_4);
    let bare = 800.0 - 0.5 * (7.0 + 7.0 + 9.0) + 6.0 * corner;
    let mask = volume(&made, "solder mask top");
    close(mask, (bare - 4.0 * 1.21) * 0.02, 1e-4);
    close(volume(&made, "solder mask bottom"), bare * 0.02, 1e-4);
    // The tail's tracks are on its own outer foil: 36.5 mm of the board's 50 mm run is tail or
    // under the islands' laminate, where it is no outer copper.
    let tail = volume(&made, "copper In1.Cu");
    assert!(tail > 30.0 * 1.5 * 0.018 * 0.98, "{tail}");
    assert!(
        volume(&made, "copper F.Cu") > 100.0 * 0.035,
        "the pour is written"
    );
    let shield = volume(&made, "copper In2.Cu");
    assert!(shield > 150.0 * 0.018, "{shield}");
    for name in ["coverlay top", "coverlay bottom", "stiffener:backing"] {
        assert!(volume(&made, name) > 0.0, "{name}");
    }
}

const BLOCK: &str = "part housing {\n    sketch s on origin.xy {\n        l1 = line(start = [0 mm, 0 mm], end = [4 mm, 0 mm])\n        l2 = line(start = l1.end, end = [4 mm, 6 mm])\n        l3 = line(start = l2.end, end = [0 mm, 6 mm])\n        l4 = line(start = l3.end, end = l1.start)\n    }\n    feature box = extrude(profile = sketch.s, distance = 2 mm)\n    output housing = { body = feature.box.body }\n}\n";

fn assembly(body: &str) -> Files {
    let mut files: Files = [
        ("/p/housing.part".to_owned(), BLOCK.to_owned()),
        (
            "/p/phone.assembly".to_owned(),
            format!("import {{ camera_tail, side_key, housing }} from \".\"\n\nassembly phone {{\n{body}}}\n"),
        ),
    ]
    .into();
    for (name, text) in [
        ("camera_tail", RIGID_FLEX_LAYOUT),
        ("side_key", SIDE_KEY_LAYOUT),
    ] {
        files.insert(format!("/p/{name}.circuit"), circuit(name));
        files.insert(
            format!("/p/{name}.circuit.layout"),
            project_layout(name, text),
        );
    }
    files
}

const PHONE: &str = "/p/phone.assembly";

#[test]
fn boards_placed_in_an_assembly_are_written_with_their_geometry_and_pose() {
    let files = assembly(
        "    instance frame : housing\n    instance key : side_key = {\n        placement = offset(translation = [0 mm, 30 mm, 0 mm])\n    }\n    instance spare : side_key = {\n        placement = offset(translation = [0 mm, 60 mm, 0 mm])\n    }\n    instance camera : camera_tail = {\n        configuration = { select = named, name = installed }\n        placement = offset(translation = [0 mm, 90 mm, 0 mm])\n    }\n",
    );
    let out = export("assembly.export", PHONE, &files, json!({}));
    let all = solids(&out);
    close(volume(&all, "housing"), 48.0, 1e-6);
    // Two side keys: every solid of the board's own export, twice.
    let (path, one) = alone("side_key", SIDE_KEY_LAYOUT);
    let key = solids(&export("board.export", &path, &one, json!({})));
    let (path, one) = alone("camera_tail", RIGID_FLEX_LAYOUT);
    let camera = solids(&export(
        "board.export",
        &path,
        &one,
        json!({ "pose": "installed" }),
    ));
    assert_eq!(all.len(), 1 + 2 * key.len() + camera.len());
    close(
        volume(&all, "board"),
        2.0 * volume(&key, "board") + volume(&camera, "board"),
        1e-6,
    );
    close(
        volume(&all, "solder mask top"),
        volume(&camera, "solder mask top"),
        1e-6,
    );
    // One product per board and pose, each used where it is placed.
    let text = out["text"].as_str().unwrap();
    assert!(text.contains("'side_key'") && text.contains("'camera_tail (installed)'"));
    let uses = |name: &str| text.matches(&format!("'{name}'")).count();
    assert!(uses("key") > 0 && uses("spare") > 0 && uses("camera") > 0);
    // What is left out is said, once per board.
    let notes = out["notes"].as_array().unwrap();
    let copper = |n: &&Value| n.as_str().unwrap().contains("its copper is left out");
    assert_eq!(notes.iter().filter(copper).count(), 2, "{notes:?}");
    let out = export("assembly.export", PHONE, &files, json!({ "copper": true }));
    let made = solids(&out);
    assert!(volume(&made, "copper F.Cu") > 0.0);
    assert!(
        !out["notes"].to_string().contains("left out"),
        "{}",
        out["notes"]
    );
}

#[test]
fn an_assembly_of_boards_alone_is_written_and_a_board_that_cannot_be_says_why() {
    let mut files = assembly("    instance key : side_key\n");
    let out = export("assembly.export", PHONE, &files, json!({}));
    assert!(solids(&out).iter().any(|s| s.0 == "board"));

    let both = "    instance frame : housing\n    instance key : side_key\n";
    let mut broken = assembly(both);
    broken.insert(
        "/p/side_key.circuit.layout".into(),
        "layout side_key {".into(),
    );
    let out = export("assembly.export", PHONE, &broken, json!({}));
    assert_eq!(solids(&out).len(), 1, "the housing");
    let notes = out["notes"].to_string();
    assert!(
        notes.contains("key") && notes.contains("side_key"),
        "{notes}"
    );
    assert!(notes.contains("isn't written"), "{notes}");

    // Nothing at all to write is an error that names the board, not a file with nothing in it.
    files.insert(
        "/p/side_key.circuit.layout".into(),
        "layout side_key {".into(),
    );
    let out = export("assembly.export", PHONE, &files, json!({}));
    assert_eq!(out["ok"], false, "{out}");
    assert!(
        out["message"].as_str().unwrap().contains("side_key"),
        "{out}"
    );

    // A simulation study reads the parts alone.
    let files = assembly(both);
    let step = runmat_cad_wasm::exchange::study::study_geometry(PHONE, &files, None).unwrap();
    let step = json!({ "ok": true, "text": String::from_utf8(step).unwrap() });
    assert_eq!(solids(&step).len(), 1);
}
