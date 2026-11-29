//! A net label is a row of its own under its net (`net-label:<net>`): Delete takes the label off
//! its sheet and the net falls back to the name its pins give it; Edit reopens Net label with the
//! name and the net, and Confirm renames the label or moves it to the picked pin's net.

use runmat_circuit::runtime::{self, CompileOptions, EditRequest, Files};
use serde_json::{json, Value};

const PATH: &str = "/p/reg.circuit";

const BLANK: &str = r#"circuit reg {
    root = main
    net_class power = { track_width = "0.50 mm" }

    sheet main {
        component J1 : "CONN-SH-4P"
        component U1 : "LDO-3V3-SOT23"
        component C1 : "C0603-1U-50V"
        component C2 : "C0402-1U"
    }
}
"#;

fn files(text: &str) -> Files {
    [(PATH.to_owned(), text.to_owned())].into_iter().collect()
}

fn index(text: &str) -> runmat_circuit::index::CircuitIndex {
    let out = runtime::compile(PATH, text, &files(text), &CompileOptions::default());
    assert!(out.diagnostics.is_empty(), "{:?}\n{text}", out.diagnostics);
    out.index.expect("compiles")
}

fn edit(
    text: &str,
    command: &str,
    values: Value,
    selection: &[&str],
    replace: Option<&str>,
) -> Result<String, String> {
    let request = EditRequest {
        replace: replace.map(str::to_owned),
        command: command.into(),
        values: values.as_object().cloned().unwrap_or_default(),
        selection: selection.iter().map(|s| s.to_string()).collect(),
        options: CompileOptions::default(),
    };
    let out = runtime::edit(PATH, text, &files(text), &request).map_err(|e| e.message)?;
    Ok(out
        .files
        .iter()
        .find(|f| f.path == PATH)
        .map(|f| f.text.clone())
        .unwrap_or_else(|| text.to_owned()))
}

fn step(text: &str, command: &str, values: Value) -> String {
    edit(text, command, values, &[], None).unwrap_or_else(|e| panic!("{command}: {e}\n{text}"))
}

/// The net a pin is on and that net's label row (`net-label:<net>`, its label and sheet).
fn net_of(text: &str, pin: &str) -> (String, Option<(String, String)>) {
    let index = index(text);
    let net = index
        .nets
        .iter()
        .find(|n| n.pins.iter().any(|p| p == pin))
        .unwrap_or_else(|| panic!("{pin} is on no net\n{text}"));
    (
        net.name.clone(),
        net.label
            .as_ref()
            .map(|l| (l.name.clone(), l.sheet.clone())),
    )
}

/// J1.1 and U1.VIN wired and labelled SENSE; C1.1 and C2.1 wired with no label.
fn labelled() -> String {
    let mut t = step(
        BLANK,
        "schematic.place-wire",
        json!({ "from": ["pin:J1.1"], "to": ["pin:U1.VIN"] }),
    );
    t = step(
        &t,
        "schematic.place-wire",
        json!({ "from": ["pin:C1.1"], "to": ["pin:C2.1"] }),
    );
    t = step(
        &t,
        "schematic.net-label",
        json!({ "name": "SENSE", "on": ["pin:U1.VIN"] }),
    );
    assert!(t.contains(r#"connect [net.SENSE, J1."1", U1.VIN]"#), "{t}");
    t
}

#[test]
fn a_labelled_net_carries_its_label_and_an_unlabelled_one_none() {
    let t = labelled();
    assert_eq!(
        net_of(&t, "U1.VIN"),
        ("SENSE".into(), Some(("SENSE".into(), "main".into())))
    );
    let (name, label) = net_of(&t, "C1.1");
    assert_ne!(name, "SENSE");
    assert_eq!(label, None, "{name} has no label");
}

#[test]
fn delete_takes_the_label_off_and_the_net_keeps_its_pins() {
    let t = labelled();
    let after = edit(&t, "circuit.delete", json!({}), &["net-label:SENSE"], None).unwrap();
    assert!(!after.contains("net.SENSE"), "{after}");
    assert!(after.contains(r#"connect [J1."1", U1.VIN]"#), "{after}");
    let (name, label) = net_of(&after, "U1.VIN");
    assert_ne!(name, "SENSE", "the net falls back to a derived name");
    assert_eq!(label, None);
    let index = index(&after);
    let net = index.nets.iter().find(|n| n.name == name).unwrap();
    assert_eq!(net.pins, ["J1.1", "U1.VIN"]);
}

#[test]
fn a_label_alone_with_one_pin_goes_with_its_statement() {
    let t = step(
        BLANK,
        "schematic.net-label",
        json!({ "name": "TP", "on": ["pin:C2.2"] }),
    );
    assert!(t.contains(r#"connect [net.TP, C2."2"]"#), "{t}");
    let after = edit(&t, "circuit.delete", json!({}), &["net-label:TP"], None).unwrap();
    assert!(!after.contains("net.TP"), "{after}");
    assert!(!after.contains("connect"), "{after}");
    index(&after);
}

#[test]
fn a_label_whose_net_sets_a_class_is_kept_until_its_directive_goes() {
    let t = step(
        &labelled(),
        "schematic.directive",
        json!({ "type": "net_class", "nets": ["net:SENSE"], "value": "power" }),
    );
    let refused = edit(&t, "circuit.delete", json!({}), &["net-label:SENSE"], None).unwrap_err();
    assert!(refused.contains("Directives"), "{refused}");
    let t = edit(
        &t,
        "circuit.delete",
        json!({}),
        &["directive:net_class/main/SENSE"],
        None,
    )
    .unwrap();
    let after = edit(&t, "circuit.delete", json!({}), &["net-label:SENSE"], None).unwrap();
    assert!(!after.contains("SENSE"), "{after}");
    index(&after);
}

#[test]
fn edit_reopens_net_label_with_the_name_and_the_net() {
    let t = labelled();
    let form = runtime::edit_form(
        PATH,
        &t,
        &files(&t),
        &CompileOptions::default(),
        "net-label:SENSE",
    )
    .unwrap();
    assert_eq!(form.command, "schematic.net-label");
    assert_eq!(form.values["name"], json!("SENSE"));
    assert_eq!(form.values["on"], json!(["net:SENSE"]));
    let unlabelled = net_of(&t, "C1.1").0;
    let refused = runtime::edit_form(
        PATH,
        &t,
        &files(&t),
        &CompileOptions::default(),
        &format!("net-label:{unlabelled}"),
    )
    .unwrap_err();
    assert!(
        refused.message.contains("no net label"),
        "{}",
        refused.message
    );
}

#[test]
fn confirming_the_edit_renames_the_label_in_place() {
    let t = labelled();
    let after = edit(
        &t,
        "schematic.net-label",
        json!({ "name": "VSENSE", "on": ["net:SENSE"] }),
        &[],
        Some("net-label:SENSE"),
    )
    .unwrap();
    assert!(
        after.contains(r#"connect [net.VSENSE, J1."1", U1.VIN]"#),
        "{after}"
    );
    assert!(!after.contains("net.SENSE"), "{after}");
    assert_eq!(
        net_of(&after, "U1.VIN").1,
        Some(("VSENSE".into(), "main".into()))
    );
    // Confirm with nothing changed leaves the file as it is.
    let same = edit(
        &t,
        "schematic.net-label",
        json!({ "name": "SENSE", "on": ["net:SENSE"] }),
        &[],
        Some("net-label:SENSE"),
    )
    .unwrap();
    assert_eq!(same, t);
}

#[test]
fn confirming_the_edit_on_another_net_moves_the_label() {
    let t = labelled();
    let after = edit(
        &t,
        "schematic.net-label",
        json!({ "name": "SENSE", "on": ["pin:C1.1"] }),
        &[],
        Some("net-label:SENSE"),
    )
    .unwrap();
    assert!(after.contains(r#"connect [J1."1", U1.VIN]"#), "{after}");
    assert!(
        after.contains(r#"connect [net.SENSE, C1."1", C2."1"]"#),
        "{after}"
    );
    assert_eq!(net_of(&after, "C1.1").0, "SENSE");
    assert_ne!(net_of(&after, "U1.VIN").0, "SENSE");
}
