//! A session's recompile tells a client holding the last projection what changed
//! ([`Session::since`]): nothing when the files are the same, a patch's own delta after an item
//! change, and the delta from the projection it replaced after a whole recompile. Each delta is
//! the one comparing the whole projections gives, and applying it gives the new projection.

use runmat_circuit::index::CircuitIndex;
use runmat_circuit::runtime::{self, CompileOptions, Files, Session, Since};
use runmat_types::plane::{Scene, SceneEdit, ScenePart};

/// A route record's line without its id: `{ id = 12, layer = … }` reads `{ layer = … }`.
fn without_id(line: &str) -> String {
    let t = line.trim_start();
    match t
        .strip_prefix("{ id = ")
        .and_then(|rest| rest.split_once(", "))
    {
        Some((_, rest)) => format!("{{ {rest}"),
        None => t.to_owned(),
    }
}

const CIRCUIT: &str = "/p/io.circuit";
const LAYOUT: &str = "/p/io.circuit.layout";

fn files() -> Files {
    ["io.circuit", "io.circuit.layout", "io.circuit.lock"]
        .iter()
        .map(|name| {
            let text = std::fs::read_to_string(format!(
                "{}/tests/projects/io/{name}",
                env!("CARGO_MANIFEST_DIR")
            ))
            .unwrap();
            (format!("/p/{name}"), text)
        })
        .collect()
}

/// Recompiles `files` and checks the delta from the projection before.
fn recompile(session: &mut Session, files: &Files, expect_whole: bool) {
    let before: CircuitIndex = session.index().cloned().expect("compiled");
    let since = session.generation();
    let out = session.compile(LAYOUT, &files[LAYOUT], files, &CompileOptions::default());
    assert!(out.diagnostics.is_empty(), "{:?}", out.diagnostics);
    assert_eq!(session.timings.whole, expect_whole, "{:?}", session.timings);
    let Since::Delta(delta) = session.since(since) else {
        panic!(
            "a recompile after a change has a delta: {:?}",
            session.since(since)
        );
    };
    let after = session.index().unwrap();
    assert_eq!(*delta, runtime::delta::index_delta(&before, after));
    assert!(runtime::delta::apply_index_delta(&before, delta).unwrap() == *after);
    assert_eq!(session.since(since + 1), Since::Same);
}

/// `text` with the first line starting with `word` changed by `f`.
fn change_line(text: &str, word: &str, f: impl Fn(&str) -> String) -> String {
    let mut done = false;
    text.split_inclusive('\n')
        .map(|l| {
            if !done && without_id(l).starts_with(word) {
                done = true;
                f(l)
            } else {
                l.to_owned()
            }
        })
        .collect()
}

#[test]
fn recompiles_send_what_changed_since_the_projection_a_client_holds() {
    let mut files = files();
    let mut session = Session::new();
    let first = session.compile(LAYOUT, &files[LAYOUT], &files, &CompileOptions::default());
    assert!(first.diagnostics.is_empty(), "{:?}", first.diagnostics);
    let g = session.generation();
    assert_eq!(
        session.since(g - 1),
        Since::Whole,
        "the first projection has no delta"
    );
    // The same files: the projection is the one the client holds.
    session.compile(LAYOUT, &files[LAYOUT], &files, &CompileOptions::default());
    assert_eq!(session.generation(), g);
    assert_eq!(session.since(g), Since::Same);

    // An item change patches the board, and the patch keeps its delta.
    let moved = change_line(&files[LAYOUT], "footprint", |l| {
        l.replacen("at = [", "at = [1", 1)
    });
    files.insert(LAYOUT.into(), moved);
    recompile(&mut session, &files, false);
    let wider = change_line(&files[LAYOUT], "{ layer = ", |l| {
        let w = l.find("width = ").unwrap() + "width = ".len();
        let end = w + l[w..].find([',', ' ', '}']).unwrap();
        format!("{}0.333{}", &l[..w], &l[end..])
    });
    files.insert(LAYOUT.into(), wider);
    recompile(&mut session, &files, false);
    let without_via = change_line(&files[LAYOUT], "{ at = ", |_| String::new());
    files.insert(LAYOUT.into(), without_via);
    recompile(&mut session, &files, false);

    // A schematic change recompiles whole, with the delta from the projection it replaced.
    let circuit = format!("{}\n// a note\n", files[CIRCUIT]);
    files.insert(CIRCUIT.into(), circuit);
    recompile(&mut session, &files, true);

    // A client two projections behind gets the projection whole.
    assert_eq!(session.since(session.generation() - 2), Since::Whole);
    // An error is a new projection with none.
    let broken = format!("{}\n}}}}\n", files[LAYOUT]);
    let out = session.compile(LAYOUT, &broken, &files, &CompileOptions::default());
    assert!(!out.diagnostics.is_empty());
    assert!(session.index().is_none() || session.since(session.generation() - 1) == Since::Whole);
}

/// The flat drawing a client holds after `edit`.
fn drawn(held: &Scene, edit: SceneEdit) -> Scene {
    let items = edit.parts.into_iter().flat_map(|part| match part {
        ScenePart::Keep(first, count) => held.items[first..first + count].to_vec(),
        ScenePart::New(items) => items,
    });
    Scene {
        items: items.collect(),
        layers: edit.layers,
        bounds: edit.bounds,
        notes: edit.notes,
    }
}

#[test]
fn a_recompile_sends_the_flat_board_as_an_edit_of_the_one_a_client_holds() {
    let mut files = files();
    let mut session = Session::new();
    let options = CompileOptions::default();
    let send = |session: &mut Session, files: &Files, since: Option<u64>| {
        let out = session.compile_since(LAYOUT, &files[LAYOUT], files, &options, since);
        let out: serde_json::Value = serde_json::from_str(&out).unwrap();
        let edit = out["scene"].as_str().map(str::to_owned);
        (out["seq"].as_u64(), edit)
    };
    let (seq, edit) = send(&mut session, &files, None);
    let whole = edit.expect("a board");
    let first = drawn(&Scene::default(), serde_json::from_str(&whole).unwrap());
    assert_eq!(Some(&first), session.board_scene().as_ref());
    // The client has this one.
    assert_eq!(send(&mut session, &files, seq), (seq, None));

    let moved = change_line(&files[LAYOUT], "footprint", |l| {
        l.replacen("at = [", "at = [1", 1)
    });
    files.insert(LAYOUT.into(), moved);
    let (next, edit) = send(&mut session, &files, seq);
    let edit = edit.expect("a changed board");
    assert!(
        edit.len() * 3 < whole.len(),
        "{} of {}",
        edit.len(),
        whole.len()
    );
    let second = drawn(&first, serde_json::from_str(&edit).unwrap());
    assert_eq!(Some(&second), session.board_scene().as_ref());
    assert!(second != first);

    // Each change draws only the rows it rebuilt again, and the client still has the whole board.
    let (mut held, mut at) = (second, next);
    let text = files[LAYOUT].clone();
    let without = |word: &str| change_line(&text, word, |_| String::new());
    let steps = [
        (
            "a wider track",
            change_line(&text, "{ layer = ", |l| {
                l.replacen("width = ", "width = 1", 1)
            }),
        ),
        ("the track as it was", text.clone()),
        ("a via less", without("{ at = ")),
        ("the via back", text.clone()),
        ("a track less", without("{ layer = ")),
        ("a part moved and a track less", {
            change_line(&without("{ layer = "), "footprint", |l| {
                l.replacen("at = [1", "at = [2", 1)
            })
        }),
        ("all as it was", text.clone()),
    ];
    for (what, text) in steps {
        assert_ne!(files[LAYOUT], text, "{what} changes the board");
        files.insert(LAYOUT.into(), text);
        let (seq, edit) = send(&mut session, &files, at);
        let edit = edit.unwrap_or_else(|| panic!("{what}: no edit"));
        assert!(edit.len() * 2 < whole.len(), "{what}: {}", edit.len());
        held = drawn(&held, serde_json::from_str(&edit).unwrap());
        assert_eq!(Some(&held), session.board_scene().as_ref(), "{what}");
        at = seq;
    }
    let next = at;

    // A client that holds an older one, or none, gets all of it.
    for since in [seq, None] {
        let (_, edit) = send(&mut session, &files, since);
        let edit: SceneEdit = serde_json::from_str(&edit.expect("a board")).unwrap();
        assert!(edit.parts.iter().all(|p| matches!(p, ScenePart::New(_))));
    }
    assert!(next > seq);
}
