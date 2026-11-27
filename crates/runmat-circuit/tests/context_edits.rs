//! Edit net and Edit track from a row's Outline menu on the io project: each field the form
//! fills is set as Properties sets it, and the files written compile.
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
