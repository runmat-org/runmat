//! Edit on assembly items: the form read back from an item, and Confirm on it changing that
//! item in place (its name, place and what the form leaves empty kept).
use crate::edit::{assembly_item_form, edit_json};
use crate::runtime::{compile_assembly, Files};
use serde_json::{json, Value};

const BLOCK: &str = "part block {\n    sketch s1 on origin.xy {\n        l1 = line(start = [0 mm, 0 mm], end = [20 mm, 0 mm])\n        l2 = line(start = [20 mm, 0 mm], end = [20 mm, 20 mm])\n        l3 = line(start = [20 mm, 20 mm], end = [0 mm, 20 mm])\n        l4 = line(start = [0 mm, 20 mm], end = [0 mm, 0 mm])\n    }\n    feature body = extrude(profile = sketch.s1, distance = 15 mm)\n    output block = { body = feature.body.body }\n}\n";

const STACK: &str = "import { block } from \".\"\n\nassembly stack {\n    instance base : block\n    instance lid : block = {\n        placement = offset(translation = [0 mm, 0 mm, 15 mm])\n    }\n}\n";

const PATH: &str = "/p/stack.assembly";

fn files() -> Files {
    [("/p/block.part", BLOCK)]
        .map(|(p, t)| (p.to_owned(), t.to_owned()))
        .into()
}

fn run(text: &str, request: Value) -> String {
    let out: Value =
        serde_json::from_str(&edit_json(PATH, text, &files(), &request.to_string())).unwrap();
    assert_eq!(out["ok"], true, "{out}");
    out["files"][0]["text"].as_str().unwrap().to_owned()
}

fn lid(text: &str) -> String {
    let (index, _, _) = compile_assembly(PATH, text, &files()).unwrap();
    let uuid = index["occurrences"]
        .as_array()
        .unwrap()
        .iter()
        .find(|r| r["path"] == "lid")
        .unwrap()["uuid"]
        .as_str()
        .unwrap()
        .to_owned();
    format!("occurrence:{uuid}")
}

/// A view with one step: the lid lifted 50 mm along X.
fn exploded() -> String {
    let text = run(
        STACK,
        json!({ "command": "explode.new", "values": { "name": "service" } }),
    );
    let lid = lid(&text);
    run(
        &text,
        json!({ "command": "explode.step", "selection": [lid], "values": { "direction": ["origin:x"], "distance": 50 } }),
    )
}

#[test]
fn an_explode_step_reopens_filled_and_confirm_changes_it_in_place() {
    let text = exploded();
    let form = assembly_item_form(PATH, &text, &files(), "explode_step:service/step1").unwrap();
    assert_eq!(form.command, "explode.step");
    assert_eq!(form.values["components"], json!([lid(&text)]));
    assert_eq!(
        form.values["distance"]["text"], "50 mm",
        "{:?}",
        form.values
    );
    let mut values = form.values.clone();
    values.insert("distance".into(), json!(80));
    let edited = run(
        &text,
        json!({ "command": "explode.step", "values": values, "replace": "explode_step:service/step1" }),
    );
    assert!(
        edited.contains("80 mm") && !edited.contains("50 mm"),
        "{edited}"
    );
    assert!(
        !edited.contains("step2"),
        "one step, still step1:\n{edited}"
    );
    // No direction picked: the step keeps its own (+X).
    assert!(edited.contains("vector = [1, 0, 0]"), "{edited}");
}

#[test]
fn an_exploded_view_renamed_by_edit_keeps_its_steps() {
    let text = exploded();
    let form = assembly_item_form(PATH, &text, &files(), "exploded:service").unwrap();
    assert_eq!(form.command, "explode.new");
    assert_eq!(form.values["name"], "service");
    let edited = run(
        &text,
        json!({ "command": "explode.new", "values": { "name": "teardown" }, "replace": "exploded:service" }),
    );
    assert!(
        edited.contains("exploded teardown") && !edited.contains("exploded service"),
        "{edited}"
    );
    assert!(edited.contains("step1"), "{edited}");
    // The same name again changes nothing.
    let request = json!({ "command": "explode.new", "values": { "name": "service" }, "replace": "exploded:service" });
    let out: Value =
        serde_json::from_str(&edit_json(PATH, &text, &files(), &request.to_string())).unwrap();
    assert_eq!(out["ok"], true, "{out}");
    let same = out["files"][0]["text"].as_str().unwrap_or(&text);
    assert_eq!(same, text);
}

#[test]
fn an_item_no_command_makes_is_refused_with_its_reason() {
    let err = assembly_item_form(PATH, STACK, &files(), "mate_position:open").unwrap_err();
    assert!(err.to_string().contains("Properties"), "{err}");
}

#[test]
fn a_component_reopens_in_insert_and_confirm_replaces_it_in_place() {
    let form = assembly_item_form(PATH, STACK, &files(), &lid(STACK)).unwrap();
    assert_eq!(form.command, "assembly.insert");
    assert_eq!(form.values["file"], "block.part");
    assert_eq!(form.values["z"], 15.0);
    assert_eq!(form.values["fix"], true, "{:?}", form.values);
    let mut values = form.values.clone();
    values.insert("z".into(), json!(40));
    values.insert("fix".into(), json!(false));
    let edited = run(
        STACK,
        json!({ "command": "assembly.insert", "values": values, "replace": lid(STACK) }),
    );
    assert!(
        edited.contains("40 mm") && !edited.contains("15 mm"),
        "{edited}"
    );
    assert_eq!(edited.matches("instance").count(), 2, "{edited}");
    assert!(edited.contains("instance lid"), "the name stays:\n{edited}");
}
