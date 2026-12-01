//! Edit net, Edit track, Edit pour and Edit sheet symbol from a row's Outline menu on the io
//! project: each field the form fills is set as Properties sets it, and the files written
//! compile. Delete on a sheet symbol takes it and the connections to its entries.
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

fn request(command: &str, values: Value, selection: &str) -> EditRequest {
    EditRequest {
        replace: None,
        command: command.into(),
        values: values.as_object().cloned().unwrap_or_default(),
        selection: vec![selection.into()],
        options: CompileOptions::default(),
    }
}

fn apply(files: &mut Files, out: runtime::EditOutput) {
    for f in out.files {
        files.insert(f.path, f.text);
    }
}

#[test]
fn edit_net_renames_the_net_and_sets_its_class_in_one_step() {
    let mut files = files();
    let out = runtime::edit(
        CIRCUIT,
        &files[CIRCUIT],
        &files,
        &request(
            "circuit.edit-net",
            json!({ "name": "CHASSIS", "class": "power" }),
            "net:SHIELD",
        ),
    )
    .unwrap_or_else(|e| panic!("{}", e.message));
    assert!(!out.files.is_empty(), "{}", out.summary);
    apply(&mut files, out);
    let circuit = &files[CIRCUIT];
    assert!(circuit.contains("CHASSIS"), "{circuit}");
    let compiled = runtime::compile(CIRCUIT, circuit, &files, &CompileOptions::default());
    assert!(
        compiled.diagnostics.is_empty(),
        "{:?}",
        compiled.diagnostics
    );
    // The same values again change nothing.
    let again = runtime::edit(
        CIRCUIT,
        &files[CIRCUIT],
        &files,
        &request(
            "circuit.edit-net",
            json!({ "name": "CHASSIS", "class": "" }),
            "net:CHASSIS",
        ),
    )
    .unwrap_or_else(|e| panic!("{}", e.message));
    assert!(again.files.is_empty(), "{}", again.summary);
    // Edit net acts on a net only.
    assert!(runtime::edit(
        CIRCUIT,
        &files[CIRCUIT],
        &files,
        &request("circuit.edit-net", json!({ "name": "X" }), "component:C900")
    )
    .is_err());
}

#[test]
fn edit_track_sets_the_tracks_width() {
    let mut files = files();
    let board = parse_board(LAYOUT, &files[LAYOUT]).board.unwrap();
    let id = *board.tracks.keys().next().expect("the io board has tracks");
    let out = runtime::edit(
        LAYOUT,
        &files[LAYOUT],
        &files,
        &request(
            "board.edit-track",
            json!({ "width": 0.3 }),
            &format!("track:{}", id.0),
        ),
    )
    .unwrap_or_else(|e| panic!("{}", e.message));
    apply(&mut files, out);
    let board = parse_board(LAYOUT, &files[LAYOUT]).board.unwrap();
    assert_eq!(board.tracks[&id].width, runmat_circuit::geom::mm(0.3));
}

#[test]
fn edit_pour_sets_its_clearance_priority_and_pad_connection() {
    let mut files = files();
    let board = parse_board(LAYOUT, &files[LAYOUT]).board.unwrap();
    let id = *board.zones.keys().next().expect("the io board has pours");
    let out = runtime::edit(
        LAYOUT,
        &files[LAYOUT],
        &files,
        &request(
            "board.edit-zone",
            json!({ "clearance": 0.4, "priority": 2, "connect": "solid" }),
            &format!("zone:{}", id.0),
        ),
    )
    .unwrap_or_else(|e| panic!("{}", e.message));
    apply(&mut files, out);
    let board = parse_board(LAYOUT, &files[LAYOUT]).board.unwrap();
    let zone = &board.zones[&id];
    assert_eq!(zone.clearance, Some(runmat_circuit::geom::mm(0.4)));
    assert_eq!(zone.priority, 2);
    assert_eq!(zone.connect, runmat_circuit::layout::PadConnect::Solid);
    // Edit pour acts on a pour only.
    let err = runtime::edit(
        LAYOUT,
        &files[LAYOUT],
        &files,
        &request("board.edit-zone", json!({ "priority": 1 }), "track:1"),
    )
    .expect_err("a track isn't a pour");
    assert_eq!(err.message, "select one pour");
}

#[test]
fn edit_sheet_symbol_renames_it_and_sets_its_channels() {
    let mut files = files();
    let out = runtime::edit(
        CIRCUIT,
        &files[CIRCUIT],
        &files,
        &request(
            "schematic.edit-sheet-symbol",
            json!({ "name": "chan", "sheet": "channel", "channels": 2 }),
            "sheet:/ch[1]",
        ),
    )
    .unwrap_or_else(|e| panic!("{}", e.message));
    apply(&mut files, out);
    let circuit = &files[CIRCUIT];
    assert!(circuit.contains("instance chan = {"), "{circuit}");
    assert!(circuit.contains("repeat = 2"), "{circuit}");
    // The board keeps the channel's parts under the old name.
    assert!(circuit.contains("renamed_from = ch"), "{circuit}");
    let compiled = runtime::compile(CIRCUIT, circuit, &files, &CompileOptions::default());
    assert!(
        compiled.diagnostics.is_empty(),
        "{:?}",
        compiled.diagnostics
    );
    // The same values again change nothing; a name the sheet already uses is refused.
    let again = runtime::edit(
        CIRCUIT,
        &files[CIRCUIT],
        &files,
        &request(
            "schematic.edit-sheet-symbol",
            json!({ "name": "chan", "channels": 2 }),
            "sheet:/chan[0]",
        ),
    )
    .unwrap_or_else(|e| panic!("{}", e.message));
    assert!(again.files.is_empty(), "{}", again.summary);
    let taken = runtime::edit(
        CIRCUIT,
        &files[CIRCUIT],
        &files,
        &request(
            "schematic.edit-sheet-symbol",
            json!({ "name": "C900" }),
            "sheet:/chan[0]",
        ),
    )
    .expect_err("C900 is a component of main");
    assert_eq!(taken.message, "sheet `main` already has `C900`");
}

#[test]
fn delete_takes_a_sheet_symbol_and_its_entries_connections() {
    let mut files = files();
    let out = runtime::edit(
        CIRCUIT,
        &files[CIRCUIT],
        &files,
        &request("circuit.delete", json!({}), "sheet:/ch[0]"),
    )
    .unwrap_or_else(|e| panic!("{}", e.message));
    assert_eq!(out.summary, "Deleted ch");
    apply(&mut files, out);
    let circuit = &files[CIRCUIT];
    assert!(!circuit.contains("instance ch"), "{circuit}");
    // The sheet it showed stays in the file.
    assert!(circuit.contains("sheet channel {"), "{circuit}");
    let compiled = runtime::compile(CIRCUIT, circuit, &files, &CompileOptions::default());
    assert!(
        compiled.diagnostics.is_empty(),
        "{:?}",
        compiled.diagnostics
    );
}

#[test]
fn edit_via_shrinks_or_grows_the_via_whichever_field_must_go_first() {
    let mut files = files();
    let board = parse_board(LAYOUT, &files[LAYOUT]).board.unwrap();
    let Some(id) = board.vias.keys().next().copied() else {
        return;
    };
    let mm = runmat_circuit::geom::mm;
    for (diameter, drill) in [(1.2, 0.8), (0.5, 0.25)] {
        let out = runtime::edit(
            LAYOUT,
            &files[LAYOUT],
            &files,
            &request(
                "board.edit-via",
                json!({ "diameter": diameter, "drill": drill }),
                &format!("via:{}", id.0),
            ),
        )
        .unwrap_or_else(|e| panic!("{}", e.message));
        apply(&mut files, out);
        let board = parse_board(LAYOUT, &files[LAYOUT]).board.unwrap();
        assert_eq!(board.vias[&id].diameter, mm(diameter));
        assert_eq!(board.vias[&id].drill, mm(drill));
    }
}

#[test]
fn a_sheet_symbol_places_on_the_root_when_the_selected_page_is_gone() {
    let mut files = files();
    let out = runtime::edit(
        CIRCUIT,
        &files[CIRCUIT],
        &files,
        &request(
            "schematic.sheet-symbol",
            json!({ "name": "pwr", "sheet": "power", "channels": 1 }),
            "sheet:/gone",
        ),
    )
    .unwrap_or_else(|e| panic!("{}", e.message));
    apply(&mut files, out);
    assert!(
        files[CIRCUIT].contains("instance pwr"),
        "{}",
        files[CIRCUIT]
    );
}
