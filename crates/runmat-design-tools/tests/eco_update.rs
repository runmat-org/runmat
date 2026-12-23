//! Execute the inputs printed in the generated command reference.
use runmat_design_tools::{call, Files};
use serde_json::{json, Value};

fn project() -> Files {
    [
        (
            "/io.circuit",
            include_str!("../../runmat-circuit/tests/projects/io/io.circuit"),
        ),
        (
            "/io.circuit.layout",
            include_str!("../../runmat-circuit/tests/projects/io/io.circuit.layout"),
        ),
        (
            "/io.circuit.lock",
            include_str!("../../runmat-circuit/tests/projects/io/io.circuit.lock"),
        ),
    ]
    .into_iter()
    .map(|(path, text)| (path.to_owned(), text.to_owned()))
    .collect()
}

#[test]
fn update_board_example_and_preview_inputs_round_trip() {
    let mut files = project();
    let reference = include_str!("../../../docs/design/commands.md");
    let mut inputs = reference
        .split_once("- `schematic.update-board`")
        .unwrap()
        .1
        .split('`')
        .filter(|s| s.starts_with('{'))
        .map(|s| serde_json::from_str::<Value>(s).unwrap());
    let inspect = inputs.next().unwrap();
    let example = inputs.next().unwrap();
    let before = call("design.inspect", inspect.clone(), &files).unwrap();
    let eco = &before["sections"]["eco"];
    let id = &example["selection"][0];
    assert!(eco["rows"]
        .as_array()
        .unwrap()
        .iter()
        .any(|row| row["id"] == *id));
    let all = call("design.propose_edit", eco["applyInput"].clone(), &files).unwrap();
    let staged = call("design.propose_edit", example.clone(), &files).unwrap();
    assert_ne!(all["files"], staged["files"]);
    assert!(!staged["keep"].as_array().unwrap().is_empty());
    for legacy in [
        json!({"values":{"changes":["eco:add_net:SHIELD"]}}),
        json!({"values":{"changes":"add_net:SHIELD"}}),
        json!({"selection":["eco:add_net:SHIELD"]}),
        json!({"selection":["stale"], "values":{"changes":["eco:add_net:SHIELD"]}}),
    ] {
        let mut input = example.clone();
        input.as_object_mut().unwrap().remove("selection");
        input
            .as_object_mut()
            .unwrap()
            .extend(legacy.as_object().unwrap().clone());
        assert_eq!(
            call("design.propose_edit", input, &files).unwrap()["files"],
            staged["files"]
        );
    }
    for file in staged["files"].as_array().unwrap() {
        files.insert(
            file["path"].as_str().unwrap().into(),
            file["text"].as_str().unwrap().into(),
        );
    }
    let after = call("design.inspect", inspect, &files).unwrap();
    let remaining = &after["sections"]["eco"];
    assert!(!remaining["rows"]
        .as_array()
        .unwrap()
        .iter()
        .any(|row| row["id"] == *id));
    assert_eq!(remaining["applyInput"], staged["diff"]["ecoApplyInput"]);
    call(
        "design.propose_edit",
        staged["diff"]["ecoApplyInput"].clone(),
        &files,
    )
    .unwrap();
    assert!(call("design.propose_edit", example, &files)
        .unwrap_err()
        .message
        .contains("no longer pending"));
}
