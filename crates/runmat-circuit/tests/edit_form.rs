//! Edit on an item: the form reopens with the item's values (`edit_form`), and Confirm with
//! `replace` changes that item in place. Delete on a component of a repeated sheet takes every
//! channel's copy; Delete on the board outline removes it. A form's empty Net is no net.
use runmat_circuit::runtime::{self, CompileOptions, EditRequest, Files};
use runmat_circuit::syntax::board::parse_board;
use serde_json::{json, Value};

const CIRCUIT: &str = "/p/io.circuit";
const LAYOUT: &str = "/p/io.circuit.layout";

fn files() -> Files {
    ["io.circuit", "io.circuit.layout", "io.circuit.lock"]
        .iter()
        .map(|n| {
            let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/projects/io/");
            (
                format!("/p/{n}"),
                std::fs::read_to_string(format!("{dir}{n}")).unwrap(),
            )
        })
        .collect()
}

fn form(files: &Files, path: &str, id: &str) -> runtime::EditForm {
    runtime::edit_form(path, &files[path], files, &CompileOptions::default(), id)
        .unwrap_or_else(|e| panic!("{id}: {}", e.message))
}

fn run(files: &mut Files, path: &str, request: EditRequest) -> runtime::EditOutput {
    let out = runtime::edit(path, &files[path], files, &request)
        .unwrap_or_else(|e| panic!("{}: {}", request.command, e.message));
    for f in &out.files {
        files.insert(f.path.clone(), f.text.clone());
    }
    out
}

fn reopened(form: runtime::EditForm, replace: &str) -> EditRequest {
    EditRequest {
        command: form.command,
        values: form.values,
        selection: Vec::new(),
        options: CompileOptions::default(),
        replace: Some(replace.into()),
    }
}

fn compiles(files: &Files) {
    let out = runtime::compile(CIRCUIT, &files[CIRCUIT], files, &CompileOptions::default());
    let said: Vec<&str> = out.diagnostics.iter().map(|d| d.message.as_str()).collect();
    assert!(out.diagnostics.is_empty(), "{said:?}");
}

#[test]
fn a_track_reopens_in_edit_track_and_confirm_changes_it_in_place() {
    let mut files = files();
    let board = parse_board(LAYOUT, &files[LAYOUT]).board.unwrap();
    let Some((&id, track)) = board.tracks.iter().next() else {
        return;
    };
    let tracks = board.tracks.len();
    let item = format!("track:{}", id.0);
    let mut reopen = form(&files, LAYOUT, &item);
    assert_eq!(reopen.command, "board.edit-track");
    assert!(reopen.values.contains_key("width"), "{:?}", reopen.values);
    assert!(reopen.values.contains_key("layer"), "{:?}", reopen.values);
    let wider = track.width as f64 / 1.0e6 + 0.1;
    reopen.values.insert("width".into(), json!(wider));
    run(&mut files, LAYOUT, reopened(reopen, &item));
    let board = parse_board(LAYOUT, &files[LAYOUT]).board.unwrap();
    assert_eq!(
        board.tracks.len(),
        tracks,
        "the edit changed the track, it added none"
    );
    assert_eq!(board.tracks[&id].width, runmat_circuit::geom::mm(wider));
}

#[test]
fn nets_vias_pours_and_sheet_symbols_reopen_filled() {
    let files = files();
    let net = form(&files, CIRCUIT, "net:GND");
    assert_eq!(net.command, "circuit.edit-net");
    assert_eq!(net.values["name"], json!("GND"));
    let board = parse_board(LAYOUT, &files[LAYOUT]).board.unwrap();
    if let Some(id) = board.vias.keys().next() {
        let via = form(&files, LAYOUT, &format!("via:{}", id.0));
        assert_eq!(via.command, "board.edit-via");
        assert!(via.values.contains_key("diameter") && via.values.contains_key("drill"));
    }
    if let Some(id) = board.zones.keys().next() {
        let pour = form(&files, LAYOUT, &format!("zone:{}", id.0));
        assert_eq!(pour.command, "board.edit-zone");
        assert!(pour.values.contains_key("layer"), "{:?}", pour.values);
    }
    let symbol = form(&files, CIRCUIT, "sheet:/ch[1]");
    assert_eq!(symbol.command, "schematic.edit-sheet-symbol");
    assert_eq!(symbol.values["name"], json!("ch"));
    assert_eq!(symbol.values["sheet"], json!("channel"));
    assert!(symbol.values["channels"].as_u64().unwrap() >= 2);
    let outline = form(&files, LAYOUT, "board:outline");
    assert_eq!(outline.command, "board.outline");
    assert!(outline.values["points"].as_array().unwrap().len() >= 3);
    let refused = runtime::edit_form(
        CIRCUIT,
        &files[CIRCUIT],
        &files,
        &CompileOptions::default(),
        "net:NOPE",
    );
    assert!(refused.is_err());
}

#[test]
fn a_placed_component_reopens_in_place_from_pool_with_its_part_and_designator() {
    let mut files = files();
    let reopen = form(&files, CIRCUIT, "component:C900");
    assert_eq!(reopen.command, "library.place");
    assert_eq!(reopen.values["designator"], json!("C900"));
    assert_eq!(reopen.values["part"]["mpn"], json!("C0805-10U"));
    // Confirm as reopened changes nothing; a new designator renames it in place.
    let same = run(
        &mut files,
        CIRCUIT,
        reopened(reopen.clone(), "component:C900"),
    );
    assert!(same.files.is_empty(), "{}", same.summary);
    let mut renamed = reopen;
    renamed.values.insert("designator".into(), json!("C901"));
    let before = files[CIRCUIT].matches("component ").count();
    run(&mut files, CIRCUIT, reopened(renamed, "component:C900"));
    let text = &files[CIRCUIT];
    assert!(text.contains("component C901 : \"C0805-10U\""), "{text}");
    assert!(!text.contains("component C900 "), "{text}");
    assert_eq!(text.matches("component ").count(), before);
    compiles(&files);
}

#[test]
fn deleting_a_component_of_a_repeated_sheet_takes_every_channels_copy() {
    let mut files = files();
    let out = runtime::compile(CIRCUIT, &files[CIRCUIT], &files, &CompileOptions::default());
    let index = out.index.expect("compiles");
    let copies: Vec<String> = index
        .components
        .iter()
        .filter(|c| c.path.ends_with("/RG"))
        .map(|c| c.designator.clone())
        .collect();
    assert!(copies.len() >= 2, "{copies:?}");
    let delete = EditRequest {
        command: "circuit.delete".into(),
        values: Default::default(),
        selection: vec![format!("component:{}", copies[0])],
        options: CompileOptions::default(),
        replace: None,
    };
    let out = run(&mut files, CIRCUIT, delete);
    for copy in &copies {
        assert!(out.summary.contains(copy.as_str()), "{}", out.summary);
    }
    assert!(
        !files[CIRCUIT].contains("component RG "),
        "{}",
        files[CIRCUIT]
    );
    compiles(&files);
}

#[test]
fn deleting_the_board_outline_removes_it() {
    let mut files = files();
    let delete = EditRequest {
        command: "circuit.delete".into(),
        values: Default::default(),
        selection: vec!["board:outline".into()],
        options: CompileOptions::default(),
        replace: None,
    };
    run(&mut files, LAYOUT, delete);
    let board = parse_board(LAYOUT, &files[LAYOUT]).board.unwrap();
    assert!(board.outline.outer.is_empty());
}

#[test]
fn a_pour_whose_net_field_was_left_empty_refuses_instead_of_taking_the_selection() {
    let files = files();
    let board = parse_board(LAYOUT, &files[LAYOUT]).board.unwrap();
    let Some(id) = board.tracks.keys().next() else {
        return;
    };
    let pour = |values: Value| EditRequest {
        command: "board.pour".into(),
        values: values.as_object().cloned().unwrap(),
        selection: vec![format!("track:{}", id.0)],
        options: CompileOptions::default(),
        replace: None,
    };
    let corners = json!([[1.0, 1.0], [6.0, 1.0], [6.0, 6.0], [1.0, 6.0]]);
    let refused = runtime::edit(
        LAYOUT,
        &files[LAYOUT],
        &files,
        &pour(json!({ "action": "draw", "points": corners, "net": [], "layer": "Top" })),
    );
    assert!(
        refused.is_err(),
        "an empty Net took the selected track's net"
    );
    // A request without the field (an agent's) takes the selected item's net.
    let taken = runtime::edit(
        LAYOUT,
        &files[LAYOUT],
        &files,
        &pour(json!({ "action": "draw", "points": corners, "layer": "Top" })),
    );
    assert!(taken.is_ok(), "{:?}", taken.err().map(|e| e.message));
}

/// The io circuit with the ribbon seed's simulation: source VIN, analysis `response`, probe OUT.
fn simulated() -> Files {
    let mut files = files();
    let text = files[CIRCUIT].clone();
    let end = text.rfind('}').unwrap();
    let bench = "    simulation bench {\n        sheet = channel\n        source VIN = { p = net.IN, ac = 1 V }\n        analysis response : ac = { from = 10 Hz, to = 1 MHz, points = 20 }\n        probe = [net.OUT]\n    }\n";
    files.insert(
        CIRCUIT.into(),
        format!("{}{bench}{}", &text[..end], &text[end..]),
    );
    compiles(&files);
    files
}

fn delete(files: &mut Files, path: &str, ids: &[&str]) -> runtime::EditOutput {
    let request = EditRequest {
        command: "circuit.delete".into(),
        values: Default::default(),
        selection: ids.iter().map(|s| s.to_string()).collect(),
        options: CompileOptions::default(),
        replace: None,
    };
    run(files, path, request)
}

#[test]
fn an_analysis_reopens_in_its_command_and_confirm_changes_or_renames_it_in_place() {
    let mut files = simulated();
    let reopen = form(&files, CIRCUIT, "analysis:bench/response");
    assert_eq!(reopen.command, "simulate.ac");
    assert_eq!(reopen.values["name"], json!("response"));
    assert_eq!(reopen.values["start"], json!(10.0));
    assert_eq!(reopen.values["stop"], json!(1.0e6));
    assert_eq!(reopen.values["points"], json!(20));
    let mut wider = reopen.clone();
    wider.values.insert("stop".into(), json!(1.0e7));
    run(
        &mut files,
        CIRCUIT,
        reopened(wider, "analysis:bench/response"),
    );
    let text = files[CIRCUIT].clone();
    assert_eq!(text.matches("analysis response").count(), 1, "{text}");
    assert!(text.contains("10 MHz"), "{text}");
    let mut renamed = reopen;
    renamed.values.insert("name".into(), json!("sweep"));
    run(
        &mut files,
        CIRCUIT,
        reopened(renamed, "analysis:bench/response"),
    );
    let text = &files[CIRCUIT];
    assert!(!text.contains("analysis response"), "{text}");
    assert_eq!(text.matches("analysis sweep").count(), 1, "{text}");
    compiles(&files);
}

#[test]
fn a_probe_reopens_on_its_net_and_confirm_swaps_it_in_place() {
    let mut files = simulated();
    let reopen = form(&files, CIRCUIT, "probe:bench/OUT");
    assert_eq!(reopen.command, "simulate.probe");
    assert_eq!(reopen.values["at"], json!(["net:OUT"]));
    let mut moved = reopen;
    moved.values.insert("at".into(), json!(["net:IN"]));
    run(&mut files, CIRCUIT, reopened(moved, "probe:bench/OUT"));
    let text = &files[CIRCUIT];
    assert!(text.contains("probe = [net.IN]"), "{text}");
    compiles(&files);
}

#[test]
fn deleting_an_analysis_or_a_probe_takes_its_line_out_of_the_simulation() {
    let mut files = simulated();
    delete(&mut files, CIRCUIT, &["analysis:bench/response"]);
    assert!(
        !files[CIRCUIT].contains("analysis response"),
        "{}",
        files[CIRCUIT]
    );
    delete(&mut files, CIRCUIT, &["probe:bench/OUT"]);
    assert!(!files[CIRCUIT].contains("probe ="), "{}", files[CIRCUIT]);
    assert!(files[CIRCUIT].contains("simulation bench"));
    compiles(&files);
}

#[test]
fn a_room_reopens_in_room_and_a_new_name_renames_it_in_place() {
    let mut files = files();
    let reopen = form(&files, LAYOUT, "room:ch[0]");
    assert_eq!(reopen.command, "board.room");
    assert_eq!(reopen.values["name"], json!("ch[0]"));
    assert_eq!(reopen.values["points"].as_array().unwrap().len(), 4);
    assert!(reopen.values["components"]
        .as_array()
        .unwrap()
        .contains(&json!("component:U1")));
    let rooms = parse_board(LAYOUT, &files[LAYOUT])
        .board
        .unwrap()
        .rooms
        .len();
    let mut renamed = reopen;
    renamed.values.insert("name".into(), json!("input"));
    run(&mut files, LAYOUT, reopened(renamed, "room:ch[0]"));
    let board = parse_board(LAYOUT, &files[LAYOUT]).board.unwrap();
    assert_eq!(board.rooms.len(), rooms);
    assert!(board
        .rooms
        .iter()
        .any(|r| r.name == "input" && r.members.contains(&"U1".to_string())));
    assert!(!board.rooms.iter().any(|r| r.name == "ch[0]"));
    delete(&mut files, LAYOUT, &["room:input"]);
    assert_eq!(
        parse_board(LAYOUT, &files[LAYOUT])
            .board
            .unwrap()
            .rooms
            .len(),
        rooms - 1
    );
}

#[test]
fn a_keepout_and_a_dimension_reopen_filled_and_confirm_redraws_them_in_place() {
    let mut files = files();
    let new = |command: &str, values: Value| EditRequest {
        command: command.into(),
        values: values.as_object().unwrap().clone(),
        selection: Vec::new(),
        options: CompileOptions::default(),
        replace: None,
    };
    let square = json!(["point:10,10", "point:20,10", "point:20,20", "point:10,20"]);
    run(
        &mut files,
        LAYOUT,
        new(
            "board.keepout",
            json!({ "name": "mount", "points": square, "tracks": false, "vias": true, "pads": false, "pours": false, "components": false }),
        ),
    );
    run(
        &mut files,
        LAYOUT,
        new(
            "board.dimension",
            json!({ "points": ["point:30,10", "point:60,10"] }),
        ),
    );
    let board = parse_board(LAYOUT, &files[LAYOUT]).board.unwrap();
    let (keepouts, dimensions) = (board.keepouts.len(), board.dimensions.len());
    let keepout = format!("keepout:{}", board.keepouts.keys().last().unwrap().0);
    let dimension = format!("dimension:{}", board.dimensions.keys().last().unwrap().0);

    let reopen = form(&files, LAYOUT, &keepout);
    assert_eq!(reopen.command, "board.keepout");
    assert_eq!(reopen.values["name"], json!("mount"));
    assert_eq!(reopen.values["points"].as_array().unwrap().len(), 4);
    assert_eq!(reopen.values["vias"], json!(true));
    assert_eq!(reopen.values["tracks"], json!(false));
    let mut wider = reopen;
    wider.values.insert("tracks".into(), json!(true));
    run(&mut files, LAYOUT, reopened(wider, &keepout));

    let reopen = form(&files, LAYOUT, &dimension);
    assert_eq!(reopen.command, "board.dimension");
    assert_eq!(
        reopen.values["points"],
        json!(["point:30,10", "point:60,10"])
    );
    let mut longer = reopen;
    longer
        .values
        .insert("points".into(), json!(["point:30,10", "point:70,10"]));
    run(&mut files, LAYOUT, reopened(longer, &dimension));

    let board = parse_board(LAYOUT, &files[LAYOUT]).board.unwrap();
    assert_eq!(
        board.keepouts.len(),
        keepouts,
        "the keepout changed in place"
    );
    assert_eq!(
        board.dimensions.len(),
        dimensions,
        "the dimension changed in place"
    );
    assert!(board
        .keepouts
        .values()
        .any(|k| k.name == "mount" && k.rules.tracks && k.rules.vias));
}

#[test]
fn a_note_reopens_in_text_and_confirm_rewrites_it_then_delete_takes_its_line() {
    let mut files = files();
    let place = EditRequest {
        command: "schematic.text".into(),
        values: json!({ "text": "check the bias", "sheet": "sheet:/ch[0]" })
            .as_object()
            .cloned()
            .unwrap(),
        selection: Vec::new(),
        options: CompileOptions::default(),
        replace: None,
    };
    run(&mut files, CIRCUIT, place);
    assert!(files[CIRCUIT].contains("text note1 = \"check the bias\""));
    // The Outline names the note by the page it is on; the canvas by its sheet.
    for id in ["text:/ch[0]/note1", "text:channel/note1"] {
        let reopened_form = form(&files, CIRCUIT, id);
        assert_eq!(reopened_form.command, "schematic.text");
        assert_eq!(reopened_form.values["text"], json!("check the bias"));
    }
    let mut again = form(&files, CIRCUIT, "text:/ch[0]/note1");
    again.values.insert("text".into(), json!("bias at 2.5 V"));
    run(&mut files, CIRCUIT, reopened(again, "text:/ch[0]/note1"));
    assert!(files[CIRCUIT].contains("text note1 = \"bias at 2.5 V\""));
    assert!(!files[CIRCUIT].contains("check the bias"));
    assert_eq!(files[CIRCUIT].matches("text note").count(), 1);
    compiles(&files);
    delete(&mut files, CIRCUIT, &["text:/ch[0]/note1"]);
    assert!(!files[CIRCUIT].contains("text note1"));
    compiles(&files);
}

#[test]
fn a_test_point_reopens_from_its_pad_in_place_and_delete_takes_it_off_the_board() {
    let mut files = files();
    let place = EditRequest {
        command: "board.test-points".into(),
        values: json!({ "nets": ["net:GND"], "side": "bottom", "diameter": 1.0 })
            .as_object()
            .cloned()
            .unwrap(),
        selection: Vec::new(),
        options: CompileOptions::default(),
        replace: None,
    };
    run(&mut files, LAYOUT, place);
    let board = parse_board(LAYOUT, &files[LAYOUT]).board.unwrap();
    let at = board.footprint_by_ref("TP1").expect("TP1 placed").at;
    let mut again = form(&files, LAYOUT, "pad:TP1.1");
    assert_eq!(again.command, "board.test-points");
    assert_eq!(again.values["nets"], json!(["net:GND"]));
    assert_eq!(again.values["side"], json!("bottom"));
    assert_eq!(again.values["diameter"], json!(1.0));
    again.values.insert("side".into(), json!("top"));
    again.values.insert("diameter".into(), json!(1.5));
    run(&mut files, LAYOUT, reopened(again, "pad:TP1.1"));
    let board = parse_board(LAYOUT, &files[LAYOUT]).board.unwrap();
    let tp = board
        .footprint_by_ref("TP1")
        .expect("TP1 kept its designator");
    assert_eq!(tp.at, at, "the test point stays where it was");
    assert_eq!(tp.side, runmat_circuit::layout::Side::Top);
    assert!(board.footprint_by_ref("TP2").is_none(), "Edit replaced TP1");
    // A component's pad reopens nothing.
    let refused = runtime::edit_form(
        LAYOUT,
        &files[LAYOUT],
        &files,
        &CompileOptions::default(),
        "pad:C900.1",
    );
    assert!(refused.is_err());
    delete(&mut files, LAYOUT, &["pad:TP1.1"]);
    let board = parse_board(LAYOUT, &files[LAYOUT]).board.unwrap();
    assert!(board.footprint_by_ref("TP1").is_none());
    compiles(&files);
}

#[test]
fn a_bus_and_a_harness_are_rows_that_reopen_filled_and_delete_takes_their_line() {
    let mut files = files();
    let text = files[CIRCUIT].replace(
        "    sheet main {",
        "    interface usb2 = { members = [DP, DN] }\n    sheet main {",
    );
    files.insert(CIRCUIT.into(), text);
    let place = |command: &str, values: Value| EditRequest {
        command: command.into(),
        values: values.as_object().cloned().unwrap_or_default(),
        selection: Vec::new(),
        options: CompileOptions::default(),
        replace: None,
    };
    run(
        &mut files,
        CIRCUIT,
        place("schematic.place-bus", json!({ "name": "D[0..7]" })),
    );
    run(
        &mut files,
        CIRCUIT,
        place(
            "schematic.place-harness",
            json!({ "name": "USB", "interface": "usb2" }),
        ),
    );
    compiles(&files);
    let index = runtime::compile(CIRCUIT, &files[CIRCUIT], &files, &CompileOptions::default())
        .index
        .expect("compiles");
    let ids: Vec<&str> = index.buses.iter().map(|b| b.id.as_str()).collect();
    assert_eq!(
        ids,
        [
            "bus:main/AIN",
            "bus:main/ADC",
            "bus:main/D",
            "harness:main/USB"
        ]
    );

    // Edit reopens Bus as it was written; Confirm with a new range rewrites it in place.
    let bus = form(&files, CIRCUIT, "bus:main/D");
    assert_eq!(bus.command, "schematic.place-bus");
    assert_eq!(bus.values["name"], json!("D[0..7]"));
    let mut again = reopened(bus, "bus:main/D");
    again.values.insert("name".into(), json!("D[0..3]"));
    run(&mut files, CIRCUIT, again);
    assert!(
        files[CIRCUIT].contains("bus D = [D0, D1, D2, D3]"),
        "{}",
        files[CIRCUIT]
    );
    assert_eq!(files[CIRCUIT].matches("bus D =").count(), 1);
    let harness = form(&files, CIRCUIT, "harness:main/USB");
    assert_eq!(harness.command, "schematic.place-harness");
    assert_eq!(harness.values["interface"], json!("usb2"));

    // Delete takes each declaration out; a bus an instance binds is refused.
    let delete = |id: &str| EditRequest {
        command: "circuit.delete".into(),
        values: Default::default(),
        selection: vec![id.into()],
        options: CompileOptions::default(),
        replace: None,
    };
    run(&mut files, CIRCUIT, delete("bus:main/D"));
    run(&mut files, CIRCUIT, delete("harness:main/USB"));
    assert!(!files[CIRCUIT].contains("bus D ="), "{}", files[CIRCUIT]);
    assert!(
        !files[CIRCUIT].contains("harness USB"),
        "{}",
        files[CIRCUIT]
    );
    compiles(&files);
    let refused = runtime::edit(CIRCUIT, &files[CIRCUIT], &files, &delete("bus:main/AIN"))
        .expect_err("AIN is bound to the channels' IN");
    assert!(
        refused.message.contains("bound to ch.IN"),
        "{}",
        refused.message
    );
}

#[test]
fn each_power_port_row_names_one_pin_and_reopens_on_it() {
    let files = files();
    let index = runtime::compile(CIRCUIT, &files[CIRCUIT], &files, &CompileOptions::default())
        .index
        .expect("compiles");
    // U1 is a quad amplifier: units B, C and D each have an IN+ on GND.
    let mut ids: Vec<String> = index
        .hierarchy
        .iter()
        .flat_map(|s| {
            s.power
                .iter()
                .map(move |p| format!("power:{}/{}", s.path, p.pin))
        })
        .collect();
    assert!(
        ids.iter().any(|id| id == "power:/ch[0]/U1.B.IN+"),
        "{ids:?}"
    );
    let all = ids.len();
    ids.sort();
    ids.dedup();
    assert_eq!(ids.len(), all, "two power rows name the same pin");
    let reopened = form(&files, CIRCUIT, "power:/ch[0]/U1.C.IN+");
    assert_eq!(reopened.values["on"], json!(["pin:U1.C.IN+"]));
    assert_eq!(reopened.values["net"], json!("GND"));
}
