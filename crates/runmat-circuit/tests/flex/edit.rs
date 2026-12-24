//! Drawing a flex board with commands: each edit writes only its own statements.

use super::*;
use runmat_circuit::runtime::{EditRequest, Files, Session};
use serde_json::{json, Value};

const PATH: &str = "/p/phone.circuit.layout";

/// A rigid board, 40 mm by 10 mm, that a tail is drawn on.
const RIGID: &str = r#"import { phone } from "./phone.circuit"

layout phone {
    circuit = phone
    // The connector side.
    stackup main {
        finish = ENIG
        layer "F.Cu" = { kind = copper, thickness = 0.035 mm, weight = 1, material = copper }
        layer "bond 1" = { kind = low_flow, thickness = 0.2 mm, material = fr4 }
        layer "In1.Cu" = { kind = copper, thickness = 0.018 mm, weight = 0.5, foil = rolled_annealed, material = copper }
        layer base = { kind = core, thickness = 0.025 mm, material = polyimide }
        layer "In2.Cu" = { kind = copper, thickness = 0.018 mm, weight = 0.5, foil = rolled_annealed, material = copper }
        layer "bond 2" = { kind = low_flow, thickness = 0.2 mm, material = fr4 }
        layer "B.Cu" = { kind = copper, thickness = 0.035 mm, weight = 1, material = copper }
    }
    outline = [[0, 0], [40, 0], [40, 10], [0, 10]] mm
    net GND
    footprint J1 = { package = land, at = [4, 5] mm, pads = { "1" = GND } }
    package land = { pads = [{ number = "1", shape = rect, size = [1, 1] mm, at = [0, 0] mm, layers = smd }] }
}
"#;

fn files() -> Files {
    Files::from([("/p/phone.circuit".into(), "circuit phone {\n}\n".into())])
}

fn request(command: &str, values: Value, replace: Option<&str>) -> EditRequest {
    serde_json::from_value(json!({
        "command": command,
        "values": values,
        "selection": [],
        "replace": replace,
    }))
    .unwrap()
}

fn run(text: &str, command: &str, values: Value) -> Result<String, String> {
    run_on(text, command, values, None)
}

fn run_on(text: &str, command: &str, values: Value, on: Option<&str>) -> Result<String, String> {
    let out = Session::new()
        .edit(PATH, text, &files(), &request(command, values, on))
        .map_err(|e| format!("{} {:?}", e.message, e.diagnostics))?;
    assert!(!out.files[0].reprinted, "{command} reprinted the file");
    Ok(out.files[0].text.clone())
}

/// What the Outline's Delete and the Delete key run.
fn delete(text: &str, items: &[&str]) -> Result<String, String> {
    let mut r = request("circuit.delete", json!({}), None);
    r.selection = items.iter().map(|i| (*i).to_owned()).collect();
    Session::new()
        .edit(PATH, text, &files(), &r)
        .map(|out| out.files[0].text.clone())
        .map_err(|e| e.message)
}

fn at(points: &[(f64, f64)]) -> Value {
    points
        .iter()
        .map(|(x, y)| json!(format!("point:{x},{y}")))
        .collect()
}

fn tail() -> String {
    let t = run(
        RIGID,
        "board.flex-stack",
        json!({"use": "region", "name": "tail", "construction": "two_layer"}),
    )
    .unwrap();
    // Drawn past the board's edges.
    let outline = at(&[(12.0, -1.0), (30.0, -1.0), (30.0, 11.0), (12.0, 11.0)]);
    run(
        &t,
        "board.region",
        json!({"name": "link", "stackup": "tail", "points": outline}),
    )
    .unwrap()
}

fn read_back(text: &str) -> Board {
    let p = parse_board(PATH, text);
    assert!(p.diagnostics.is_empty(), "{:#?}", p.diagnostics);
    p.board.unwrap()
}

#[test]
fn a_tail_is_drawn_bent_and_folded_without_touching_the_source() {
    let t = tail();
    assert!(t.contains("// The connector side."));
    let b = read_back(&t);
    assert_eq!(b.regions[0].outline.bbox().min, Point::mm(12.0, 0.0));
    let tail = &b.stackups["tail"];
    assert_eq!(tail.copper_names(), ["In1.Cu", "In2.Cu"]);
    assert_eq!(tail.thickness(), mm(0.116));
    // The line runs on to the board's edges.
    let t = run(
        &t,
        "board.bend",
        json!({"points": at(&[(20.0, 4.0), (20.0, 6.0)]), "radius": 1.2, "angle": 90.0}),
    )
    .unwrap();
    let t = run(&t, "board.folding", json!({"fixed": ["component:J1"]})).unwrap();
    let t = run(
        &t,
        "board.fold-state",
        json!({"name": "installed", "kind": "service"}),
    )
    .unwrap();
    let b = read_back(&t);
    let bend = &b.flex.bends[0];
    assert_eq!(
        (bend.name.as_str(), bend.a, bend.b),
        ("bend_1", Point::mm(20.0, 0.0), Point::mm(20.0, 10.0))
    );
    let m = FlexModel::of(&b);
    assert!(m.folds.issues.is_empty(), "{:?}", m.folds.issues);
    let r = run(&t, "board.reverse-bend", json!({"bends": ["bend:bend_1"]})).unwrap();
    assert_eq!(read_back(&r).flex.bends[0].angle, -90.0);
    assert_eq!(
        run(&r, "board.reverse-bend", json!({"bends": ["bend:bend_1"]})).unwrap(),
        t
    );
}

#[test]
fn a_tail_changes_its_stack_and_the_bend_it_affects_is_found() {
    let t = run(
        &tail(),
        "board.bend",
        json!({"points": at(&[(20.0, 4.0), (20.0, 6.0)]), "radius": 1.2, "angle": 90.0}),
    )
    .unwrap();
    let t = run(&t, "board.flex-stack", json!({"use": "region", "name": "thick", "construction": "two_layer", "film": 0.05, "adhesive": 0.05})).unwrap();
    let radius = |t: &str| -> Vec<Vec<String>> {
        let mut s = Session::new();
        let out = s.compile(PATH, t, &files(), &Default::default());
        let rows = out.index.unwrap().board.unwrap().drc;
        rows.into_iter()
            .filter(|r| r.code == "bend-radius")
            .map(|r| r.regions)
            .collect()
    };
    assert!(radius(&t).is_empty());
    let points = at(&[(12.0, 0.0), (30.0, 0.0), (30.0, 10.0), (12.0, 10.0)]);
    let t = run_on(
        &t,
        "board.region",
        json!({"name": "link", "stackup": "thick", "points": points}),
        Some("region:link"),
    )
    .unwrap();
    assert_eq!(read_back(&t).regions.len(), 1);
    // 0.261 mm asks for 2.61 mm; the finding names the bend to go to.
    let found = radius(&t);
    assert!(
        found.iter().any(|r| r.contains(&"bend:bend_1".to_owned())),
        "{found:?}"
    );
}

#[test]
fn regions_split_and_merge_back() {
    let t = tail();
    let s = run(
        &t,
        "board.split-region",
        json!({"region": "region:link", "points": at(&[(20.0, 0.0), (20.0, 10.0)])}),
    )
    .unwrap();
    let b = read_back(&s);
    let area = |b: &Board| b.regions.iter().map(|r| r.outline.area()).sum::<f64>();
    assert_eq!(b.regions.len(), 2);
    assert!((area(&b) - area(&read_back(&t))).abs() < 1.0);
    let names: Vec<_> = b
        .regions
        .iter()
        .map(|r| format!("region:{}", r.name))
        .collect();
    let m = run(&s, "board.merge-regions", json!({"regions": names})).unwrap();
    let m = read_back(&m);
    assert_eq!((m.regions.len(), m.regions[0].name.as_str()), (1, "link"));
    assert!((area(&m) - area(&b)).abs() < 1.0);
    let e = run(
        &t,
        "board.split-region",
        json!({"region": "region:link", "points": at(&[(35.0, 0.0), (35.0, 10.0)])}),
    );
    assert!(e.unwrap_err().contains("doesn't cross"));
}

#[test]
fn films_stiffeners_and_tape_reopen_with_what_was_drawn() {
    let square = at(&[(13.0, 1.0), (18.0, 1.0), (18.0, 9.0), (13.0, 9.0)]);
    let t = run(
        &tail(),
        "board.coverlay",
        json!({"side": "top", "overlap": 0.5, "name": "film"}),
    )
    .unwrap();
    let t = run(&t, "board.coverlay-window", json!({"side": "top", "points": at(&[(26.0, 2.0), (28.0, 2.0), (28.0, 8.0), (26.0, 8.0)]), "exposure": 1.0})).unwrap();
    let t = run(&t, "board.stiffener", json!({"side": "bottom", "points": square, "material": "stainless_steel", "thickness": 0.1, "attach": "psa", "adhesive": 0.05, "finished": 0.27})).unwrap();
    let t = run(
        &t,
        "board.tape",
        json!({"side": "top", "points": square, "thickness": 0.05}),
    )
    .unwrap();
    let t = run(&t, "board.bend", json!({"points": at(&[(22.0, 4.0), (22.0, 6.0)]), "radius": 20, "angle": 30, "direction": "bottom", "duty": "repeated", "cycles": 5000})).unwrap();
    let b = read_back(&t);
    assert_eq!(b.flex.coverlays.len(), 1);
    assert_eq!(b.flex.coverlays[0].windows.len(), 1);
    // Each item opens in its command with its own values, and saving them changes nothing.
    for id in [
        "region:link",
        "coverlay:film",
        "stiffener:stiffener_1",
        "tape:tape_1",
        "bend:bend_1",
    ] {
        let form = runmat_circuit::runtime::edit_form(PATH, &t, &files(), &Default::default(), id)
            .unwrap();
        let v = Value::Object(form.values.clone());
        let again = run_on(&t, &form.command, v.clone(), Some(id))
            .unwrap_or_else(|e| panic!("{id}: {e} {v}"));
        assert_eq!(read_back(&again), b, "{id} {v}");
    }
}

#[test]
fn deleting_flex_items_takes_what_names_them_along() {
    let t = run(&tail(), "board.bend", json!({"points": at(&[(20.0, 4.0), (20.0, 6.0)]), "radius": 1.2, "angle": 90.0, "name": "lift"})).unwrap();
    let t = run(
        &t,
        "board.folding",
        json!({"fixed": "component:J1", "order": "lift"}),
    )
    .unwrap();
    let t = run(
        &t,
        "board.fold-state",
        json!({"name": "half", "kind": "assembly", "angles": "lift = 45"}),
    )
    .unwrap();
    let e = delete(&t, &["stackup:tail"]).unwrap_err();
    assert!(e.contains("region `link` uses"), "{e}");
    let t = delete(&t, &["bend:lift", "stackup:tail", "region:link"]).unwrap();
    let b = read_back(&t);
    assert!(b.flex.bends.is_empty() && b.regions.is_empty() && b.stackups.is_empty());
    assert!(b.flex.folding.unwrap().steps.is_empty());
    assert!(b.flex.states[0].angles.is_empty());
}

#[test]
fn a_command_that_cannot_work_says_what_is_missing() {
    let fails = |command: &str, values: Value| run(&tail(), command, values).unwrap_err();
    let line = at(&[(20.0, 4.0), (20.0, 6.0)]);
    let e = fails(
        "board.bend",
        json!({"points": line, "radius": 0, "angle": 90}),
    );
    assert!(e.contains("inside radius above zero"), "{e}");
    let e = fails(
        "board.bend",
        json!({"points": at(&[(60.0, 4.0), (60.0, 6.0)]), "radius": 1, "angle": 90}),
    );
    assert!(e.contains("across the board"), "{e}");
    let e = fails(
        "board.region",
        json!({"stackup": "main", "points": at(&[(1.0, 1.0), (3.0, 1.0), (3.0, 3.0)])}),
    );
    assert!(e.contains("main stackup"), "{e}");
    let e = fails("board.folding", json!({"fixed": "component:J9"}));
    assert!(e.contains("J9 is not on the board"), "{e}");
    let e = fails(
        "board.flex-stack",
        json!({"use": "board", "construction": "one_layer"}),
    );
    assert!(e.contains("regions with their own stackups"), "{e}");
}
