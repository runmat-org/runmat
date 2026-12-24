//! What an edit leaves on the board is what the edited files compile to: the checks and the
//! designators beside the edit are worked out again, not kept from before it.

use runmat_circuit::index::{BoardIndex, CheckRow};
use runmat_circuit::runtime::{self, CompileOptions, EditRequest, Files, Session};

const LAYOUT: &str = "/p/ddr_lane.circuit.layout";

fn board(session: &Session) -> &BoardIndex {
    let index = session.index().expect("compiled");
    index.board.as_ref().expect("has a board")
}

/// The board the files compile to with nothing kept.
fn fresh(files: &Files) -> BoardIndex {
    let out = runtime::compile(LAYOUT, &files[LAYOUT], files, &CompileOptions::default());
    out.index.expect("compiles").board.expect("has a board")
}

fn rows<'a>(board: &'a BoardIndex, code: &str) -> Vec<&'a CheckRow> {
    board.drc.iter().filter(|r| r.code == code).collect()
}

/// The text of `part`'s designator and where it is.
fn designator(board: &BoardIndex, part: &str) -> (f64, f64) {
    let row = board.footprints.iter().find(|f| f.reference == part);
    let texts = &row.expect("the part").texts;
    let text = texts
        .iter()
        .find(|t| t.text == part && t.layer.ends_with("SilkS"));
    let text = text.expect("the package has no designator of its own");
    (text.x_mm, text.y_mm)
}

/// The memory lane, with `change` made to its layout, open in a session.
fn open(change: impl Fn(String) -> String) -> (Session, Files) {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/projects/ddr");
    let read = |ext: &str| std::fs::read_to_string(dir.join(format!("ddr_lane.{ext}"))).unwrap();
    let files = Files::from([
        ("/p/ddr_lane.circuit".to_owned(), read("circuit")),
        ("/p/ddr_lane.circuit.lock".to_owned(), read("circuit.lock")),
        (LAYOUT.to_owned(), change(read("circuit.layout"))),
    ]);
    let mut session = Session::new();
    recompile(&mut session, &files);
    (session, files)
}

fn recompile(session: &mut Session, files: &Files) {
    let out = session.compile(LAYOUT, &files[LAYOUT], files, &CompileOptions::default());
    assert!(out.diagnostics.is_empty(), "{:?}", out.diagnostics);
}

/// `part` moved by (`dx`, `dy`) mm, as dragging it does.
fn drag(session: &mut Session, files: &mut Files, part: &str, dx: f64, dy: f64) {
    let values = serde_json::json!({ "dx": dx, "dy": dy });
    let request = EditRequest {
        replace: None,
        command: "board.move".into(),
        values: values.as_object().cloned().unwrap_or_default(),
        selection: vec![format!("component:{part}")],
        options: CompileOptions::default(),
    };
    let out = session.edit(LAYOUT, &files[LAYOUT], files, &request);
    for f in out.expect("the part moves").files {
        files.insert(f.path, f.text);
    }
    recompile(session, files);
    assert!(!session.timings.whole, "a move patches the board");
}

/// `from` in the layout replaced by `to`, as typing it does.
fn retype(session: &mut Session, files: &mut Files, from: &str, to: &str) {
    let text = files[LAYOUT].replacen(from, to, 1);
    assert_ne!(text, files[LAYOUT], "`{from}` is in the layout");
    files.insert(LAYOUT.into(), text);
    recompile(session, files);
    assert!(!session.timings.whole, "the change patches the board");
}

#[test]
fn a_part_moved_twice_is_checked_only_where_it_is() {
    let (mut session, mut files) = open(|t| t);
    // Clear of everything, then along by the distance between its two pads: pad 1 comes to where
    // pad 2 was.
    drag(&mut session, &mut files, "R1", 0.0, 1.75);
    let pad = |name: &str| {
        let pads = &board(&session).pads;
        pads.iter().find(|p| p.id == name).expect("the pad").x_mm
    };
    let pitch = pad("R1.2") - pad("R1.1");
    drag(&mut session, &mut files, "R1", pitch, 0.0);
    let whole = fresh(&files);
    for code in ["clearance", "silk-to-pad"] {
        assert_eq!(rows(board(&session), code), rows(&whole, code), "{code}");
        assert_eq!(rows(&whole, code), Vec::<&CheckRow>::new(), "{code}");
    }
}

#[test]
fn a_matched_group_follows_its_longest_net() {
    // With no target written, each net is matched to the longest one.
    let (mut session, mut files) = open(|t| t.replacen(" match_target = 250 ps,", "", 1));
    let group = |b: &BoardIndex| b.length_groups[0].target;
    let before = group(board(&session));
    // DQ0's first track gets a detour's length.
    let text = &files[LAYOUT];
    let route = text.find("route DQ0 = {").expect("DQ0's route");
    let at = route + text[route..].find("            { id = ").expect("a track");
    let line = text[at..at + text[at..].find('\n').unwrap() + 1].to_owned();
    let from = line.find("from = [").expect("a start") + "from = [".len();
    let (x, y) = line[from..from + line[from..].find(']').unwrap()]
        .split_once(", ")
        .expect("a point");
    let (x, y): (f64, f64) = (x.parse().unwrap(), y.parse().unwrap());
    let detour = format!(
        "{line}            {{ id = 9001, layer = B.Cu, width = 0.1 mm, from = [{x}, {y}] mm, to = [{}, {y}] mm }},\n",
        x - 25.0
    );
    retype(&mut session, &mut files, &line, &detour);
    assert!(group(board(&session)) > before + 50.0, "DQ0 is the longest");
    let whole = fresh(&files);
    let errors = rows(&whole, "length-match");
    assert!(errors.len() >= 6, "the others are short: {errors:#?}");
    assert_eq!(rows(board(&session), "length-match"), errors);
}

#[test]
fn a_cut_plane_is_reported_under_the_nets_that_cross_it() {
    let rule = "    rule lane = { select = \":net(DQ*)\", return_path = true }\n";
    let (mut session, mut files) =
        open(|t| t.replacen("    net DQ0\n", &format!("{rule}    net DQ0\n"), 1));
    let count = |b: &BoardIndex| rows(b, "return-path").len();
    let first = count(board(&session));
    // The ground plane is cut back to the header's end of the board, then made whole again.
    let (whole, cut) = (
        "[[-19.6, -11.6], [19.6, -11.6], [19.6, 11.6], [-19.6, 11.6]]",
        "[[5, -11.6], [19.6, -11.6], [19.6, 11.6], [5, 11.6]]",
    );
    retype(&mut session, &mut files, whole, cut);
    let expected = fresh(&files);
    assert!(count(&expected) > first, "the tracks leave the plane");
    assert_eq!(
        rows(board(&session), "return-path"),
        rows(&expected, "return-path")
    );
    retype(&mut session, &mut files, cut, whole);
    assert_eq!(count(board(&session)), first);
}

#[test]
fn a_part_moved_beside_another_moves_its_designator() {
    let (mut session, mut files) = open(|t| t);
    let before = designator(board(&session), "R1");
    // R2 onto R1's designator.
    let (r1, r2) = (8.75, 6.25);
    let up = before.1 - r2;
    assert!(before.1 > r1, "the designator is above R1");
    drag(&mut session, &mut files, "R2", 0.0, up);
    let whole = fresh(&files);
    assert_ne!(designator(&whole, "R1"), before, "it makes room for R2");
    for part in ["R1", "R2", "R3"] {
        let (now, then) = (designator(board(&session), part), designator(&whole, part));
        assert_eq!(now, then, "{part}");
    }
    // And back when R2 leaves.
    drag(&mut session, &mut files, "R2", 0.0, -up);
    assert_eq!(designator(board(&session), "R1"), before);
}
