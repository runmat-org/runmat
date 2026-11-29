//! Drawing a schematic from the canvas: each tool's run is a small text edit to the
//! `.circuit` file, made through `runmat_circuit::runtime::edit` as the Desktop makes it.
//!
//! A 3.3 V regulator (connector, LDO, input and output capacitors) starts with its parts
//! placed and nothing wired, and is wired, labelled and marked until ERC is clean.

use runmat_circuit::runtime::{self, CompileOptions, EditRequest, Files};
use serde_json::{json, Value};

const PATH: &str = "/p/reg.circuit";

const BLANK: &str = r#"// A 3.3 V rail from a 5 V connector.
circuit reg {
    root = main
    net_class power = { track_width = "0.50 mm" }

    sheet main {
        component J1 : "CONN-SH-4P"
        component U1 : "LDO-3V3-SOT23"
        // Input and output capacitors, beside the regulator.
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

/// The net a pin is on, as the canvas names it (`net:<name>`).
fn net_of(text: &str, designator: &str, pin: &str) -> String {
    let index = index(text);
    let found = index
        .schematic
        .sheets
        .iter()
        .flat_map(|s| s.symbols.iter())
        .filter(|s| s.designator == designator)
        .flat_map(|s| s.pins.iter())
        .find(|p| p.name == pin)
        .and_then(|p| p.net.clone());
    format!(
        "net:{}",
        found.unwrap_or_else(|| panic!("{designator}.{pin} is on no net"))
    )
}

fn run(text: &str, command: &str, values: Value) -> Result<(String, String), String> {
    let request = EditRequest {
        replace: None,
        command: command.into(),
        values: values.as_object().cloned().unwrap_or_default(),
        selection: Vec::new(),
        options: CompileOptions::default(),
    };
    let out = runtime::edit(PATH, text, &files(text), &request).map_err(|e| e.message)?;
    let next = out
        .files
        .iter()
        .find(|f| f.path == PATH)
        .map(|f| f.text.clone())
        .unwrap_or_else(|| text.to_owned());
    Ok((next, out.summary))
}

fn step(text: &str, command: &str, values: Value) -> String {
    run(text, command, values)
        .unwrap_or_else(|e| panic!("{command}: {e}\n{text}"))
        .0
}

/// Lines added and removed between two texts (a minimal edit touches few lines).
fn changed_lines(a: &str, b: &str) -> usize {
    let (la, lb): (Vec<&str>, Vec<&str>) = (a.lines().collect(), b.lines().collect());
    la.iter().filter(|l| !lb.contains(l)).count() + lb.iter().filter(|l| !la.contains(l)).count()
}

fn wired_regulator() -> String {
    let mut t = BLANK.to_owned();
    // Two free pins get a statement of their own.
    t = step(
        &t,
        "schematic.place-wire",
        json!({ "from": ["pin:J1.1"], "to": ["pin:U1.VIN"] }),
    );
    assert!(t.contains(r#"connect [J1."1", U1.VIN]"#), "{t}");
    // Continuing from the wire: the cap joins the same statement.
    let vin = net_of(&t, "U1", "VIN");
    let before = t.clone();
    t = step(
        &t,
        "schematic.place-wire",
        json!({ "from": [vin], "to": ["pin:C1.1"] }),
    );
    assert_eq!(
        changed_lines(&before, &t),
        2,
        "one statement rewritten:\n{t}"
    );
    assert!(t.contains(r#"connect [J1."1", U1.VIN, C1."1"]"#), "{t}");
    t = step(
        &t,
        "schematic.place-wire",
        json!({ "from": ["pin:U1.EN"], "to": ["pin:U1.VIN"] }),
    );
    // The label names the net; the name leads the statement.
    t = step(
        &t,
        "schematic.net-label",
        json!({ "name": "VIN", "on": ["pin:U1.VIN"] }),
    );
    assert!(
        t.contains(r#"connect [net.VIN, J1."1", U1.VIN, C1."1", U1.EN]"#),
        "{t}"
    );
    // Power ports declare the rail once and join it.
    // The connector brings the input and ground onto the board: their power ports carry a
    // power flag, so ERC sees them driven.
    t = step(
        &t,
        "schematic.power-port",
        json!({ "net": "VIN", "on": ["pin:J1.1"], "power_flag": true }),
    );
    assert!(
        t.contains("net VIN = { global = true, power_flag = true }"),
        "{t}"
    );
    t = step(
        &t,
        "schematic.power-port",
        json!({ "net": "GND", "on": ["pin:J1.2"], "power_flag": true }),
    );
    assert!(
        t.contains("net GND = { global = true, power_flag = true }"),
        "{t}"
    );
    for pin in ["pin:U1.GND", "pin:C1.2", "pin:C2.2"] {
        t = step(
            &t,
            "schematic.power-port",
            json!({ "net": "GND", "on": [pin] }),
        );
    }
    assert_eq!(t.matches("net GND").count(), 1, "{t}");
    assert!(
        t.contains(r#"connect [net.GND, J1."2", U1.GND, C1."2", C2."2"]"#),
        "{t}"
    );
    t = step(
        &t,
        "schematic.power-port",
        json!({ "net": "+3V3", "on": ["pin:U1.VOUT"] }),
    );
    let out = net_of(&t, "U1", "VOUT");
    t = step(
        &t,
        "schematic.place-wire",
        json!({ "from": ["pin:C2.1"], "to": [out] }),
    );
    for pin in ["pin:U1.NC", "pin:J1.3", "pin:J1.4"] {
        t = step(&t, "schematic.no-erc", json!({ "pin": [pin] }));
    }
    t
}

#[test]
fn a_regulator_is_drawn_from_blank_to_wired_and_erc_is_clean() {
    let t = wired_regulator();
    // Comments and the statements no tool touched keep their text.
    assert!(t.contains("// A 3.3 V rail from a 5 V connector."));
    assert!(t.contains("        // Input and output capacitors, beside the regulator.\n"));
    assert!(t.contains(r#"no_erc = [U1.NC, J1."3", J1."4"]"#), "{t}");
    let index = index(&t);
    assert!(index.erc.is_empty(), "ERC: {:#?}\n{t}", index.erc);
    // The drawing has the wires and the rails' power ports.
    let page = &index.schematic.sheets[0];
    assert!(
        page.wires.iter().any(|w| w.net == "VIN"),
        "{:?}",
        page.wires
    );
    assert!(
        page.labels
            .iter()
            .any(|l| l.kind == "power" && l.text == "GND"),
        "{:?}",
        page.labels
    );
}

#[test]
fn wires_refuse_what_a_drawing_cant_mean() {
    let t = wired_regulator();
    // Already on one net: nothing to write.
    let (same, summary) = run(
        &t,
        "schematic.place-wire",
        json!({ "from": ["pin:U1.VIN"], "to": ["pin:C1.1"] }),
    )
    .unwrap();
    assert_eq!(same, t);
    assert!(summary.contains("already on"), "{summary}");
    // A wire from a pin to itself, and to a pin that doesn't exist.
    assert!(run(
        &t,
        "schematic.place-wire",
        json!({ "from": ["pin:U1.VIN"], "to": ["pin:U1.VIN"] })
    )
    .is_err());
    let err = run(
        &t,
        "schematic.place-wire",
        json!({ "from": ["pin:U1.VIN"], "to": ["pin:U9.1"] }),
    )
    .unwrap_err();
    assert!(err.contains("U9"), "{err}");
    // Joining two named rails is the compiler's refusal, and nothing is written.
    let err = run(
        &t,
        "schematic.place-wire",
        json!({ "from": ["pin:C1.1"], "to": ["pin:C2.1"] }),
    )
    .unwrap_err();
    assert!(err.contains("VIN") && err.contains("+3V3"), "{err}");
}

#[test]
fn disconnect_takes_a_pin_out_and_a_lone_pin_leaves_no_statement() {
    let t = wired_regulator();
    let t = step(&t, "schematic.disconnect", json!({ "pin": ["pin:C2.1"] }));
    assert!(!t.contains("C2.\"1\""), "{t}");
    // Re-wiring puts it back.
    let out = net_of(&t, "U1", "VOUT");
    let t = step(
        &t,
        "schematic.place-wire",
        json!({ "from": [out], "to": ["pin:C2.1"] }),
    );
    assert!(t.contains("C2.\"1\""), "{t}");
    // A two-pin statement with one pin out is removed whole.
    let mut b = BLANK.to_owned();
    b = step(
        &b,
        "schematic.place-wire",
        json!({ "from": ["pin:C1.1"], "to": ["pin:C2.1"] }),
    );
    b = step(&b, "schematic.disconnect", json!({ "pin": ["pin:C2.1"] }));
    assert!(!b.contains("connect ="), "{b}");
    assert_eq!(b, BLANK);
}

#[test]
fn a_net_label_renames_a_named_net_and_keeps_its_identity() {
    let mut t = wired_regulator();
    t = step(
        &t,
        "schematic.directive",
        json!({ "type": "net_class", "nets": ["net:VIN"], "value": "power" }),
    );
    assert!(
        // The edit adds `class` after the fields the statement already wrote.
        t.contains("net VIN = { global = true, power_flag = true, class = power }"),
        "{t}"
    );
    t = step(
        &t,
        "schematic.net-label",
        json!({ "name": "VBUS", "on": ["net:VIN"] }),
    );
    assert!(t.contains("connect [net.VBUS,"), "{t}");
    assert!(
        t.contains(
            "net VBUS = { global = true, power_flag = true, class = power, renamed_from = VIN }"
        ),
        "{t}"
    );
    assert!(!t.contains("net.VIN"), "{t}");
    index(&t);
    let err = run(
        &t,
        "schematic.directive",
        json!({ "type": "net_class", "nets": ["net:VBUS"], "value": "nope" }),
    )
    .unwrap_err();
    assert!(err.contains("power"), "{err}");
}

#[test]
fn a_parameter_set_directive_writes_the_nets_parameters() {
    let t = wired_regulator();
    let (t, summary) = run(&t, "schematic.directive", json!({ "type": "parameters", "nets": ["net:VIN"], "value": "max_length = 50 mm, current = 1.5 A" })).unwrap();
    assert_eq!(summary, "current, max_length on 1 net(s)");
    let line = t
        .lines()
        .find(|l| l.trim_start().starts_with("net VIN ="))
        .unwrap_or_else(|| panic!("{t}"));
    assert!(
        line.contains("max_length = 50 mm")
            && line.contains("current = 1.5 A")
            && line.contains("global = true"),
        "{line}"
    );
    index(&t);
    for bad in ["50 mm", "class = power", "max_length ="] {
        assert!(
            run(
                &t,
                "schematic.directive",
                json!({ "type": "parameters", "nets": ["net:VIN"], "value": bad })
            )
            .is_err(),
            "{bad}"
        );
    }
}

#[test]
fn a_blanket_sets_a_class_over_several_nets_and_is_drawn_round_them() {
    let t = wired_regulator();
    let (t, summary) = run(&t, "schematic.directive", json!({ "type": "blanket", "nets": ["net:VIN", "net:GND"], "value": "class = power, max_length = 50 mm" })).unwrap();
    assert_eq!(summary, "Blanket blanket1 over 2 net(s)");
    assert!(
        t.contains(
            "        blanket blanket1 = { nets = [VIN, GND], class = power, max_length = 50 mm }\n"
        ),
        "{t}"
    );
    let drawn = index(&t);
    for net in ["VIN", "GND"] {
        let row = drawn
            .nets
            .iter()
            .find(|n| n.name == net)
            .unwrap_or_else(|| panic!("{net}"));
        assert_eq!(
            row.class.as_deref(),
            Some("power"),
            "{net} takes the blanket's class"
        );
    }
    assert_eq!(
        drawn
            .nets
            .iter()
            .find(|n| n.name == "+3V3")
            .and_then(|n| n.class.clone()),
        None
    );
    assert!(drawn.erc.is_empty(), "{:#?}", drawn.erc);
    // The page draws one box round both nets' wires, labels and pins, captioned.
    let page = &drawn.schematic.sheets[0];
    let [b] = page.blankets.as_slice() else {
        panic!("{:?}", page.blankets)
    };
    assert_eq!(
        b.caption,
        "blanket blanket1 · class power · max_length = 50 mm"
    );
    assert_eq!(b.nets, ["GND", "VIN"]);
    for p in page
        .symbols
        .iter()
        .flat_map(|s| &s.pins)
        .filter(|p| matches!(p.net.as_deref(), Some("VIN" | "GND")))
    {
        assert!(
            b.rect[0] < p.x_mm && p.x_mm < b.rect[2] && b.rect[1] < p.y_mm && p.y_mm < b.rect[3],
            "{} at {:?} outside {:?}",
            p.name,
            (p.x_mm, p.y_mm),
            b.rect
        );
    }

    // A net's own class wins, and ERC says the blanket's doesn't apply there.
    let t2 = t.replace("net_class power = { track_width = \"0.50 mm\" }", "net_class power = { track_width = \"0.50 mm\" }\n    net_class signal = { track_width = \"0.20 mm\" }");
    let t2 = step(
        &t2,
        "schematic.directive",
        json!({ "type": "net_class", "nets": ["net:GND"], "value": "signal" }),
    );
    let drawn = index(&t2);
    assert_eq!(
        drawn
            .nets
            .iter()
            .find(|n| n.name == "GND")
            .and_then(|n| n.class.clone())
            .as_deref(),
        Some("signal")
    );
    let kept = drawn
        .erc
        .iter()
        .find(|r| r.code == "blanket-class-kept")
        .unwrap_or_else(|| panic!("{:#?}", drawn.erc));
    assert_eq!(
        kept.message,
        "net GND keeps its class `signal`; blanket blanket1 sets `power`"
    );

    // A class alone; an unknown class, nets on two sheets and an unknown net are refused or reported.
    let (t3, _) = run(
        &wired_regulator(),
        "schematic.directive",
        json!({ "type": "blanket", "nets": ["net:+3V3"], "value": "power" }),
    )
    .unwrap();
    assert!(
        t3.contains("blanket blanket1 = { nets = [\"+3V3\"], class = power }"),
        "{t3}"
    );
    let err = run(
        &t,
        "schematic.directive",
        json!({ "type": "blanket", "nets": ["net:VIN"], "value": "nope" }),
    )
    .unwrap_err();
    assert!(err.contains("no net class `nope`"), "{err}");
    let bad = t.replace("nets = [VIN, GND]", "nets = [VIN, VBAT]");
    let out = runtime::compile(PATH, &bad, &files(&bad), &CompileOptions::default());
    let named = |m: &str| m.contains("blanket blanket1 names net `VBAT`");
    let erc = out
        .index
        .as_ref()
        .map(|i| i.erc.clone())
        .unwrap_or_default();
    assert!(
        out.diagnostics.iter().any(|d| named(&d.message)) || erc.iter().any(|r| named(&r.message)),
        "{:?}\n{erc:?}",
        out.diagnostics
    );
}

#[test]
fn repeated_channels_name_their_parts_from_the_template() {
    let mut t = step(
        &wired_regulator(),
        "schematic.sheet-symbol",
        json!({ "name": "led", "sheet": "indicator", "channels": 1 }),
    );
    t = t.replace("sheet indicator {\n    }", "sheet indicator {\n        port PWR : passive\n        component R1 : \"R0402-10K\"\n        component RX : \"R0402-10K\"\n        connect [port.PWR, R1.\"1\", RX.\"1\"]\n        no_erc = [R1.\"2\", RX.\"2\"]\n    }");
    let (t, summary) = run(
        &t,
        "schematic.repeat-channel",
        json!({ "symbol": ["sheet:/led"], "channels": 3, "designators": "{prefix}{n}0{i}" }),
    )
    .unwrap();
    assert_eq!(
        summary,
        "led repeats as 3 channel(s), parts named {prefix}{n}0{i}"
    );
    assert!(
        t.contains(
            r#"instance led = { sheet = indicator, repeat = 3, designators = "{prefix}{n}0{i}" }"#
        ),
        "{t}"
    );
    let drawn = index(&t);
    let mut names: Vec<String> = drawn
        .bom
        .iter()
        .flat_map(|r| r.designators.clone())
        .filter(|d| d.starts_with('R'))
        .collect();
    names.sort();
    // R1 keeps its number; RX, with none, takes the next free one (2).
    assert_eq!(names, ["R101", "R102", "R103", "R201", "R202", "R203"]);
    for bad in ["{prefix}{n}", "{prefix}{i}", "{part}{n}{i}"] {
        assert!(
            run(
                &t,
                "schematic.repeat-channel",
                json!({ "symbol": ["sheet:/led"], "channels": 3, "designators": bad })
            )
            .is_err(),
            "{bad}"
        );
    }
    // Back to one channel: the template goes with the repeat.
    let t = step(
        &t,
        "schematic.repeat-channel",
        json!({ "symbol": ["sheet:/led"], "channels": 1 }),
    );
    assert!(t.contains("instance led = { sheet = indicator }"), "{t}");
}

#[test]
fn hierarchy_sheet_symbols_entries_ports_and_channels() {
    let mut t = wired_regulator();
    t = step(
        &t,
        "schematic.sheet-symbol",
        json!({ "name": "led", "sheet": "indicator", "channels": 1 }),
    );
    assert!(t.contains("instance led = { sheet = indicator }"), "{t}");
    assert!(t.contains("sheet indicator {\n    }"), "{t}");
    t = step(
        &t,
        "schematic.sheet-entry",
        json!({ "symbol": ["sheet:/led"], "port": "PWR" }),
    );
    assert!(
        t.contains("sheet indicator {\n        port PWR : passive\n    }"),
        "{t}"
    );
    t = step(
        &t,
        "schematic.repeat-channel",
        json!({ "symbol": ["sheet:/led"], "channels": 3 }),
    );
    assert!(
        t.contains("instance led = { sheet = indicator, repeat = 3 }"),
        "{t}"
    );
    let index = index(&t);
    assert!(
        index.schematic.sheets.iter().any(|s| s.path == "/led[2]"),
        "{:?}",
        index
            .schematic
            .sheets
            .iter()
            .map(|s| &s.path)
            .collect::<Vec<_>>()
    );
    // A port on the root sheet, joined to the output rail's pin.
    let t = step(
        &t,
        "schematic.port",
        json!({ "name": "OUT", "direction": "output", "on": ["pin:C2.1"] }),
    );
    assert!(t.contains("port OUT : out"), "{t}");
    assert!(t.contains("port.OUT"), "{t}");
}

#[test]
fn a_port_with_no_pick_goes_on_the_sheet_of_the_page_in_view() {
    let mut t = step(
        &wired_regulator(),
        "schematic.sheet-symbol",
        json!({ "name": "led", "sheet": "indicator", "channels": 1 }),
    );
    // The editor names the page in view (`sheet:/led`), not the sheet it draws.
    t = step(
        &t,
        "schematic.port",
        json!({ "name": "EN", "direction": "input", "sheet": "sheet:/led" }),
    );
    let indicator = &t[t.find("sheet indicator {").expect("the child sheet")..];
    assert!(indicator.contains("port EN : in"), "{t}");
}

#[test]
fn a_sheet_entry_binds_to_a_pin_or_a_bus_from_the_canvas() {
    let mut t = step(
        &wired_regulator(),
        "schematic.sheet-symbol",
        json!({ "name": "led", "sheet": "indicator", "channels": 1 }),
    );
    // The child sheet draws a resistor on its PWR port, so the entry shows on the symbol.
    t = t.replace("sheet indicator {\n    }", "sheet indicator {\n        port PWR : passive\n        component R1 : \"R0402-10K\"\n        connect [port.PWR, R1.\"1\"]\n    }");
    let (t, summary) = run(
        &t,
        "schematic.sheet-entry",
        json!({ "symbol": ["sheet:/led"], "port": "PWR", "to": ["pin:J1.3"] }),
    )
    .unwrap();
    assert_eq!(summary, "Entry PWR of led bound to J1.\"3\"");
    assert!(
        t.contains("instance led = { sheet = indicator, bind = { PWR = J1.\"3\" } }"),
        "{t}"
    );
    assert_eq!(
        t.matches("port PWR").count(),
        1,
        "the port is declared once: {t}"
    );
    let drawn = index(&t);
    let entry = drawn
        .schematic
        .sheets
        .iter()
        .flat_map(|s| s.sheet_symbols.iter())
        .flat_map(|s| s.pins.iter())
        .find(|p| p.name == "PWR")
        .expect("the PWR entry is drawn");
    assert_eq!(
        format!("net:{}", entry.net),
        net_of(&t, "J1", "3"),
        "the entry joins J1.3's net"
    );

    // Rebinding the port replaces its binding; a bus binds channel i to member offset + i.
    let t = step(&t, "schematic.place-bus", json!({ "name": "D[0..7]" }));
    let t = step(
        &t,
        "schematic.repeat-channel",
        json!({ "symbol": ["sheet:/led"], "channels": 3 }),
    );
    let (t, summary) = run(
        &t,
        "schematic.sheet-entry",
        json!({ "symbol": ["sheet:/led"], "port": "PWR", "bus": "D", "offset": 2 }),
    )
    .unwrap();
    assert_eq!(summary, "Entry PWR of led bound to bus D from member 2");
    assert!(t.contains("instance led = { sheet = indicator, repeat = 3, bind = { PWR = { bus = D, offset = 2 } } }"), "{t}");
    index(&t);
    // What can't be bound is refused.
    assert!(run(
        &t,
        "schematic.sheet-entry",
        json!({ "symbol": ["sheet:/led"], "port": "PWR", "bus": "Q" })
    )
    .unwrap_err()
    .contains("no bus `Q`"));
    assert!(run(
        &t,
        "schematic.sheet-entry",
        json!({ "symbol": ["sheet:/led"], "port": "PWR", "bus": "D", "to": ["pin:J1.3"] })
    )
    .unwrap_err()
    .contains("not both"));
}

#[test]
fn buses_expand_their_members() {
    let t = step(
        &wired_regulator(),
        "schematic.place-bus",
        json!({ "name": "D[0..7]" }),
    );
    assert!(
        t.contains("bus D = [D0, D1, D2, D3, D4, D5, D6, D7]"),
        "{t}"
    );
    index(&t);
    assert!(run(&t, "schematic.place-bus", json!({ "name": "D[0..7" })).is_err());
}

/// Symbols stay where the lock holds them while the sheet is wired: the drawing re-routes and
/// nothing moves. With `SCHEMATIC_SHOTS_OUT` set, the blank regulator, its lock and every pin's
/// page position are written there for the canvas pictures.
#[test]
fn wiring_keeps_every_recorded_place() {
    let lock_path = "/p/reg.circuit.lock";
    let compile = |text: &str, lock: &str| {
        let files: Files = [
            (PATH.to_owned(), text.to_owned()),
            (lock_path.to_owned(), lock.to_owned()),
        ]
        .into_iter()
        .collect();
        let out = runtime::compile(PATH, text, &files, &CompileOptions::default());
        assert!(out.diagnostics.is_empty(), "{:?}", out.diagnostics);
        out.index.expect("compiles")
    };
    let request = EditRequest {
        replace: None,
        command: "schematic.annotate".into(),
        ..Default::default()
    };
    let out = runtime::edit(PATH, BLANK, &files(BLANK), &request).expect("annotates");
    let lock = out
        .files
        .iter()
        .find(|f| f.path == lock_path)
        .expect("a lock")
        .text
        .clone();
    let places = |index: &runmat_circuit::index::CircuitIndex| -> Vec<(String, f64, f64)> {
        index.schematic.sheets[0]
            .symbols
            .iter()
            .map(|s| (s.designator.clone(), s.x_mm, s.y_mm))
            .collect()
    };
    let blank = compile(BLANK, &lock);
    let wired = compile(&wired_regulator(), &lock);
    assert_eq!(places(&blank), places(&wired));
    if let Ok(dir) = std::env::var("SCHEMATIC_SHOTS_OUT") {
        let pins: serde_json::Map<String, Value> = blank.schematic.sheets[0]
            .symbols
            .iter()
            .flat_map(|s| {
                s.pins.iter().map(move |p| {
                    (
                        format!("{}.{}", s.designator, p.name),
                        json!([p.x_mm, p.y_mm]),
                    )
                })
            })
            .collect();
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(format!("{dir}/reg.circuit"), BLANK).unwrap();
        std::fs::write(format!("{dir}/reg.circuit.lock"), &lock).unwrap();
        std::fs::write(format!("{dir}/reg-wired.circuit"), wired_regulator()).unwrap();
        std::fs::write(
            format!("{dir}/pins.json"),
            serde_json::to_string_pretty(&pins).unwrap(),
        )
        .unwrap();
    }
}

/// The Desktop's circuit worker edits through a kept `Session`: schematic commands reach the
/// circuit file there too, with or without a board beside it.
#[test]
fn a_session_runs_the_schematic_tools() {
    let mut session = runtime::Session::new();
    let request = EditRequest {
        replace: None,
        command: "schematic.place-wire".into(),
        values: json!({ "from": ["pin:J1.1"], "to": ["pin:U1.VIN"] })
            .as_object()
            .cloned()
            .unwrap(),
        ..Default::default()
    };
    let out = session
        .edit(PATH, BLANK, &files(BLANK), &request)
        .expect("wires");
    assert!(out.files[0].text.contains(r#"connect [J1."1", U1.VIN]"#));
}

/// Outline on a circuit with no board writes the circuit's first layout, with the outline in it,
/// in the kept session (the Desktop) and in the stateless runtime (the agent and the CLI).
#[test]
fn outline_on_a_circuit_without_a_board_starts_its_layout() {
    let request = EditRequest {
        replace: None,
        command: "board.outline".into(),
        values: json!({ "source": "draw", "points": [[0.0, 0.0], [40.0, 0.0], [40.0, 30.0], [0.0, 30.0]] })
            .as_object()
            .cloned()
            .unwrap(),
        ..Default::default()
    };
    let check = |out: &runtime::EditOutput| {
        let layout = out
            .files
            .iter()
            .find(|c| c.path == "/p/reg.circuit.layout")
            .expect("writes the layout");
        assert!(layout.reprinted, "a new file");
        assert!(
            layout
                .text
                .starts_with("import { reg } from \"./reg.circuit\"\n\nlayout reg {"),
            "{}",
            layout.text
        );
        assert!(layout.text.contains("outline"), "{}", layout.text);
        assert_eq!(layout.edits.len(), 1);
        assert_eq!(layout.edits[0].text, layout.text);
        // The written layout compiles to a board with that outline.
        let mut with = files(BLANK);
        with.insert(layout.path.clone(), layout.text.clone());
        let compiled = runtime::compile(PATH, BLANK, &with, &CompileOptions::default());
        assert!(
            compiled.diagnostics.is_empty(),
            "{:?}",
            compiled.diagnostics
        );
    };
    let mut session = runtime::Session::new();
    check(
        &session
            .edit(PATH, BLANK, &files(BLANK), &request)
            .expect("starts the board"),
    );
    check(&runtime::edit(PATH, BLANK, &files(BLANK), &request).expect("starts the board"));
    // Any other board command still asks for a board first.
    let route = EditRequest {
        replace: None,
        command: "board.place-via".into(),
        values: json!({ "points": [[6.0, 6.0]] })
            .as_object()
            .cloned()
            .unwrap(),
        ..Default::default()
    };
    let refused = runtime::Session::new()
        .edit(PATH, BLANK, &files(BLANK), &route)
        .expect_err("no board");
    assert!(
        refused.message.contains("has no board yet"),
        "{}",
        refused.message
    );
}

/// A net statement an edit reprints keeps the fields in the order the author wrote them; a field
/// the edit adds goes after them.
#[test]
fn a_reprinted_net_statement_keeps_its_written_field_order() {
    let t = wired_regulator().replace(
        "net VIN = { global = true, power_flag = true }",
        "net VIN = { power_flag = true, global = true }",
    );
    let t = step(
        &t,
        "schematic.directive",
        json!({ "type": "net_class", "nets": ["net:VIN"], "value": "power" }),
    );
    assert!(
        t.contains("net VIN = { power_flag = true, global = true, class = power }"),
        "{t}"
    );
    let t = step(
        &t,
        "schematic.net-label",
        json!({ "name": "VBUS", "on": ["net:VIN"] }),
    );
    assert!(
        t.contains(
            "net VBUS = { power_flag = true, global = true, class = power, renamed_from = VIN }"
        ),
        "{t}"
    );
}

/// A request on `text` with a selection and the item an Edit reopened (`replace`).
fn run_on(
    text: &str,
    command: &str,
    values: Value,
    selection: &[&str],
    replace: Option<&str>,
) -> String {
    let request = EditRequest {
        replace: replace.map(str::to_owned),
        command: command.into(),
        values: values.as_object().cloned().unwrap_or_default(),
        selection: selection.iter().map(|s| s.to_string()).collect(),
        options: CompileOptions::default(),
    };
    let out = runtime::edit(PATH, text, &files(text), &request)
        .unwrap_or_else(|e| panic!("{command}: {}\n{text}", e.message));
    out.files
        .iter()
        .find(|f| f.path == PATH)
        .map(|f| f.text.clone())
        .unwrap_or_else(|| text.to_owned())
}

#[test]
fn an_unbound_entry_shows_on_its_symbol_and_edits_and_deletes_from_its_row() {
    let mut t = step(
        &wired_regulator(),
        "schematic.sheet-symbol",
        json!({ "name": "led", "sheet": "indicator", "channels": 1 }),
    );
    t = step(
        &t,
        "schematic.sheet-entry",
        json!({ "symbol": ["sheet:/led"], "port": "PWR" }),
    );
    // Bound to nothing, the entry still shows on the symbol and in the hierarchy row.
    let entries = |t: &str| -> Vec<String> {
        index(t)
            .schematic
            .sheets
            .iter()
            .flat_map(|s| &s.sheet_symbols)
            .filter(|s| s.path == "/led")
            .flat_map(|s| s.pins.iter().map(|p| p.name.clone()))
            .collect()
    };
    assert_eq!(entries(&t), ["PWR"], "{t}");
    let row = index(&t)
        .hierarchy
        .into_iter()
        .find(|r| r.path == "/led")
        .expect("led");
    assert_eq!(row.ports, ["PWR"]);
    // Edit reopens Port on the entry; a new name renames the port in place.
    let form = runtime::edit_form(
        PATH,
        &t,
        &files(&t),
        &CompileOptions::default(),
        "entry:/led/PWR",
    )
    .unwrap_or_else(|e| panic!("{}", e.message));
    assert_eq!(form.command, "schematic.port");
    assert_eq!(form.values["name"], json!("PWR"));
    assert_eq!(form.values["direction"], json!("passive"));
    let mut values = Value::Object(form.values);
    values["name"] = json!("VCC");
    t = run_on(&t, "schematic.port", values, &[], Some("entry:/led/PWR"));
    assert!(
        t.contains("port VCC : passive") && !t.contains("PWR"),
        "{t}"
    );
    assert_eq!(entries(&t), ["VCC"], "{t}");
    // Delete takes the port off its sheet.
    t = run_on(&t, "circuit.delete", json!({}), &["entry:/led/VCC"], None);
    assert!(!t.contains("port VCC"), "{t}");
    assert!(entries(&t).is_empty(), "{t}");
}

#[test]
fn a_root_port_renames_from_its_row_and_delete_takes_it_with_its_connection() {
    let mut t = step(
        &wired_regulator(),
        "schematic.port",
        json!({ "name": "OUT", "direction": "output", "on": ["pin:C2.1"] }),
    );
    let form = runtime::edit_form(
        PATH,
        &t,
        &files(&t),
        &CompileOptions::default(),
        "port://OUT",
    )
    .unwrap_or_else(|e| panic!("{}", e.message));
    assert_eq!(form.command, "schematic.port");
    assert_eq!(form.values["direction"], json!("output"));
    let mut values = Value::Object(form.values);
    values["name"] = json!("VOUT");
    values["direction"] = json!("power");
    t = run_on(&t, "schematic.port", values, &[], Some("port://OUT"));
    assert!(
        t.contains("port VOUT : power") && t.contains("port.VOUT"),
        "{t}"
    );
    assert!(!t.contains("port OUT") && !t.contains("port.OUT"), "{t}");
    index(&t);
    t = run_on(&t, "circuit.delete", json!({}), &["port://VOUT"], None);
    assert!(!t.contains("port VOUT") && !t.contains("port.VOUT"), "{t}");
    index(&t);
}

#[test]
fn a_no_erc_mark_has_a_row_that_moves_it_and_deletes_it() {
    let marks = |t: &str| -> Vec<String> {
        index(t)
            .hierarchy
            .into_iter()
            .find(|r| r.path == "/")
            .expect("root")
            .no_erc
    };
    let before = marks(&wired_regulator());
    let mut t = step(
        &wired_regulator(),
        "schematic.no-erc",
        json!({ "pin": ["pin:J1.1"] }),
    );
    assert!(
        marks(&t).contains(&"J1.1".to_owned()) && !before.contains(&"J1.1".to_owned()),
        "{t}"
    );
    let form = runtime::edit_form(
        PATH,
        &t,
        &files(&t),
        &CompileOptions::default(),
        "no-erc://J1.1",
    )
    .unwrap_or_else(|e| panic!("{}", e.message));
    assert_eq!(form.command, "schematic.no-erc");
    assert_eq!(form.values["pin"], json!(["pin:J1.1"]));
    t = run_on(
        &t,
        "schematic.no-erc",
        json!({ "pin": ["pin:J1.2"] }),
        &[],
        Some("no-erc://J1.1"),
    );
    let now = marks(&t);
    assert!(
        now.contains(&"J1.2".to_owned()) && !now.contains(&"J1.1".to_owned()),
        "{t}"
    );
    assert_eq!(now.len(), before.len() + 1, "{t}");
    t = run_on(&t, "circuit.delete", json!({}), &["no-erc://J1.2"], None);
    assert_eq!(marks(&t), before, "{t}");
}

#[test]
fn a_power_port_has_a_row_that_moves_it_and_deletes_it() {
    let t0 = wired_regulator();
    let power = |t: &str| -> Vec<(String, String)> {
        index(t)
            .hierarchy
            .into_iter()
            .find(|r| r.path == "/")
            .expect("root")
            .power
            .into_iter()
            .map(|p| (p.pin, p.rail))
            .collect()
    };
    let before = power(&t0);
    let (pin, _) = before
        .iter()
        .find(|(p, rail)| rail == "GND" && p.starts_with("C1."))
        .cloned()
        .unwrap_or_else(|| panic!("C1 has no pin on GND: {before:?}"));
    // A pin on another named net isn't joined to a rail: the drawing would carry two names.
    let refused = run(
        &t0,
        "schematic.power-port",
        json!({ "net": "GND", "on": ["pin:U1.VOUT"] }),
    )
    .expect_err("a power port on +3V3's pin");
    assert!(
        refused.contains("+3V3") && refused.contains("GND"),
        "{refused}"
    );
    let id = format!("power://{pin}");
    let form = runtime::edit_form(PATH, &t0, &files(&t0), &CompileOptions::default(), &id)
        .unwrap_or_else(|e| panic!("{}", e.message));
    assert_eq!(form.command, "schematic.power-port");
    assert_eq!(form.values["net"], json!("GND"));
    assert_eq!(form.values["on"], json!([format!("pin:{pin}")]));
    // Confirming the form unchanged changes nothing; another rail moves the pin to it.
    let same = run_on(
        &t0,
        "schematic.power-port",
        Value::Object(form.values.clone()),
        &[],
        Some(&id),
    );
    assert_eq!(same, t0);
    let moved = run_on(
        &t0,
        "schematic.power-port",
        json!({ "net": "+3V3", "on": [format!("pin:{pin}")] }),
        &[],
        Some(&id),
    );
    let now = power(&moved);
    assert!(now.contains(&(pin.clone(), "+3V3".to_owned())), "{moved}");
    assert_eq!(now.len(), before.len(), "{moved}");
    let deleted = run_on(&t0, "circuit.delete", json!({}), &[id.as_str()], None);
    let now = power(&deleted);
    assert!(!now.iter().any(|(p, _)| *p == pin), "{deleted}");
    assert_eq!(now.len() + 1, before.len(), "{deleted}");
}

#[test]
fn a_directive_has_a_row_that_edits_it_in_place_and_deletes_it() {
    let t0 = wired_regulator();
    let vin = net_of(&t0, "U1", "VIN");
    let rows = |t: &str| index(t).directives;
    let base = rows(&t0).len();
    let t = step(
        &t0,
        "schematic.directive",
        json!({ "type": "parameters", "nets": [vin], "value": "max_length = 50 mm" }),
    );
    let row = rows(&t)
        .into_iter()
        .find(|r| r.kind == "parameters")
        .unwrap_or_else(|| panic!("no parameter row\n{t}"));
    assert_eq!(row.params, "max_length = 50 mm");
    let form = runtime::edit_form(PATH, &t, &files(&t), &CompileOptions::default(), &row.id)
        .unwrap_or_else(|e| panic!("{}", e.message));
    assert_eq!(form.command, "schematic.directive");
    assert_eq!(form.values["type"], json!("parameters"));
    assert_eq!(form.values["value"], json!("max_length = 50 mm"));
    let edited = run_on(
        &t,
        "schematic.directive",
        json!({ "type": "parameters", "nets": form.values["nets"], "value": "max_length = 40 mm" }),
        &[],
        Some(&row.id),
    );
    let now = rows(&edited);
    assert_eq!(now.len(), base + 1, "{edited}");
    assert!(
        now.iter()
            .any(|r| r.id == row.id && r.params == "max_length = 40 mm"),
        "{edited}"
    );
    // Another type is refused: Edit keeps the directive's type.
    let request = EditRequest {
        replace: Some(row.id.clone()),
        command: "schematic.directive".into(),
        values: json!({ "type": "net_class", "nets": [vin], "value": "power" })
            .as_object()
            .cloned()
            .unwrap_or_default(),
        ..Default::default()
    };
    let refused = runtime::edit(PATH, &t, &files(&t), &request).expect_err("a type change");
    assert!(refused.message.contains("type"), "{}", refused.message);
    // Delete takes the parameters off; the power flag the net's power port set stays.
    let deleted = run_on(
        &edited,
        "circuit.delete",
        json!({}),
        &[row.id.as_str()],
        None,
    );
    assert_eq!(rows(&deleted).len(), base, "{deleted}");
    assert!(!deleted.contains("max_length"), "{deleted}");
    assert_eq!(
        deleted.matches("power_flag").count(),
        t0.matches("power_flag").count(),
        "{deleted}"
    );
}

#[test]
fn a_drawn_wire_has_a_row_that_reopens_it_and_deletes_its_path() {
    let lock_path = "/p/reg.circuit.lock";
    let t0 = wired_regulator();
    let edit =
        |lock: &str, command: &str, values: Value, selection: &[&str], replace: Option<&str>| {
            let files: Files = [
                (PATH.to_owned(), t0.clone()),
                (lock_path.to_owned(), lock.to_owned()),
            ]
            .into_iter()
            .collect();
            let request = EditRequest {
                replace: replace.map(str::to_owned),
                command: command.into(),
                values: values.as_object().cloned().unwrap_or_default(),
                selection: selection.iter().map(|s| s.to_string()).collect(),
                options: CompileOptions::default(),
            };
            let out = runtime::edit(PATH, &t0, &files, &request)
                .unwrap_or_else(|e| panic!("{command}: {}", e.message));
            assert!(
                out.files.iter().all(|f| f.path != PATH),
                "{command} changed the circuit"
            );
            out.files
                .iter()
                .find(|f| f.path == lock_path)
                .map(|f| f.text.clone())
                .unwrap_or_else(|| lock.to_owned())
        };
    let wires = |lock: &str| {
        let files: Files = [
            (PATH.to_owned(), t0.clone()),
            (lock_path.to_owned(), lock.to_owned()),
        ]
        .into_iter()
        .collect();
        let out = runtime::compile(PATH, &t0, &files, &CompileOptions::default());
        (out.index.expect("compiles").hand_wires, files)
    };
    // J1.1 and C1.1 are both on VIN: the wire between them is its drawn path alone.
    let lock = edit(
        "",
        "schematic.place-wire",
        json!({ "from": ["pin:J1.1"], "to": ["pin:C1.1"], "path": ["point:20.32,50.8", "point:20.32,40.64"] }),
        &[],
        None,
    );
    let (rows, files) = wires(&lock);
    let [row] = rows.as_slice() else {
        panic!("{rows:?}\n{lock}")
    };
    assert_eq!(
        (row.a.as_str(), row.b.as_str(), row.corners),
        ("C1.1", "J1.1", 2)
    );
    let form = runtime::edit_form(PATH, &t0, &files, &CompileOptions::default(), &row.id)
        .unwrap_or_else(|e| panic!("{}", e.message));
    assert_eq!(form.command, "schematic.place-wire");
    assert_eq!(form.values["from"], json!(["pin:C1.1"]));
    assert_eq!(form.values["to"], json!(["pin:J1.1"]));
    assert_eq!(form.values["path"].as_array().map(Vec::len), Some(2));
    // Confirming the reopened form keeps one wire; Delete takes its path out of the lock.
    let again = edit(
        &lock,
        "schematic.place-wire",
        Value::Object(form.values.clone()),
        &[],
        Some(&row.id),
    );
    assert_eq!(wires(&again).0.len(), 1);
    let gone = edit(&lock, "circuit.delete", json!({}), &[row.id.as_str()], None);
    assert!(wires(&gone).0.is_empty(), "{gone}");
}
