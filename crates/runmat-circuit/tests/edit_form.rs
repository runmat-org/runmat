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
