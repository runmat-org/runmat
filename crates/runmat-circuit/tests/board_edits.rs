//! What an edit leaves on the board is what the edited files compile to: the checks and the
//! designators beside the edit are worked out again, not kept from before it.

use runmat_circuit::index::{BoardIndex, CheckRow, CircuitIndex, EcoImpact};
use runmat_circuit::runtime::{self, CompileOptions, EditRequest, Files, Session};

const LAYOUT: &str = "/p/board.circuit.layout";

fn board(session: &Session) -> &BoardIndex {
    let index = session.index().expect("compiled");
    index.board.as_ref().expect("has a board")
}

/// What the files compile to with nothing kept.
fn compiled(files: &Files) -> CircuitIndex {
    let out = runtime::compile(LAYOUT, &files[LAYOUT], files, &CompileOptions::default());
    out.index.expect("compiles")
}

/// The board the files compile to with nothing kept.
fn fresh(files: &Files) -> BoardIndex {
    compiled(files).board.expect("has a board")
}

/// What the pending schematic change `id` touches on the board.
fn impact<'a>(index: &'a CircuitIndex, id: &str) -> &'a EcoImpact {
    let mut rows = index.eco.groups.iter().flat_map(|g| &g.rows);
    &rows
        .find(|r| r.id == id)
        .expect("the change is pending")
        .impact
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
    open_project("ddr/ddr_lane", change)
}

/// A test project, with `change` made to its layout, open in a session.
fn open_project(path: &str, change: impl Fn(String) -> String) -> (Session, Files) {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/projects");
    let name = path.rsplit('/').next().unwrap();
    let read = |ext: &str| std::fs::read_to_string(dir.join(format!("{path}.{ext}"))).unwrap();
    // A layout is named as its file is.
    let layout = read("circuit.layout").replacen(&format!("layout {name} "), "layout board ", 1);
    let files = Files::from([
        (format!("/p/{name}.circuit"), read("circuit")),
        (format!("/p/{name}.circuit.lock"), read("circuit.lock")),
        (LAYOUT.to_owned(), change(layout)),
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

/// The board the schematic's C3 is not on yet, with `room` as its channel's outline.
fn without_c3(room: &str) -> (Session, Files) {
    open_project("io/io", |t| {
        let kept = |l: &&str| !l.trim_start().starts_with("footprint C3 ");
        let text: String = t.split_inclusive('\n').filter(kept).collect();
        text.replacen(ROOM, room, 1)
    })
}

const ROOM: &str = "[[33.21, 16.32], [46.79, 16.32], [46.79, 23.68], [33.21, 23.68]]";
const ADD_C3: &str = "add_component:/ch[0]/CF";

#[test]
fn a_pending_part_is_offered_a_free_place_in_its_room() {
    let (mut session, mut files) = without_c3(ROOM);
    let place = |index: &CircuitIndex| {
        let place = impact(index, ADD_C3).placement.clone();
        let place = place.expect("a place for it");
        assert!(!place.staged, "in its room");
        // Its courtyard is 1.58 by 0.88 mm about its middle.
        let (x, y) = (place.x_mm, place.y_mm);
        assert!(x - 0.79 >= 33.21 && x + 0.79 <= 46.79, "{x}");
        assert!(y - 0.44 >= 16.32 && y + 0.44 <= 23.68, "{y}");
        for p in &index.board.as_ref().unwrap().pads {
            let clear = (p.x_mm - x).abs() > 0.79 || (p.y_mm - y).abs() > 0.44;
            assert!(clear, "{} is at ({x}, {y})", p.id);
        }
        (x, y)
    };
    let first = place(session.index().unwrap());
    // R1 goes to that place: another is offered.
    let r1 = board(&session)
        .footprints
        .iter()
        .find(|f| f.reference == "R1");
    let (dx, dy) = r1.map(|f| (first.0 - f.x_mm, first.1 - f.y_mm)).unwrap();
    drag(&mut session, &mut files, "R1", dx, dy);
    let whole = place(&compiled(&files));
    assert_ne!(whole, first, "R1 is there now");
    assert_eq!(place(session.index().unwrap()), whole);
}

#[test]
fn a_pending_part_with_no_place_left_in_its_room_says_so() {
    // The room is cut back to U1.
    let (session, _) = without_c3("[[36, 17], [44, 17], [44, 23], [36, 23]]");
    let index = session.index().unwrap();
    let mut rows = index.eco.groups.iter().flat_map(|g| &g.rows);
    let row = rows
        .find(|r| r.id == ADD_C3)
        .expect("the change is pending");
    let place = row.impact.placement.as_ref().expect("a place for it");
    assert!(place.staged && place.x_mm > 107.0, "beside the board");
    assert_eq!(row.status, "warning");
    let says = |r: &str| r.contains("room ch[0] has no free place for C3");
    assert!(
        row.issues.iter().any(|i| says(&i.reason)),
        "{:?}",
        row.issues
    );
}

#[test]
fn a_pending_net_change_lists_the_copper_the_net_has_now() {
    // The schematic calls the board's `-5V` net `VNEG`: the change lists the net's tracks.
    let (mut session, mut files) = open_project("io/io", |t| t);
    let renamed = "rename_net:-5V";
    let before = impact(session.index().unwrap(), renamed).tracks;
    let text = &files[LAYOUT];
    let route = text.find("    route \"-5V\" = {").expect("its route");
    let at = route + text[route..].find("            { id = ").expect("a track");
    let track = text[at..at + text[at..].find('\n').unwrap() + 1].to_owned();
    retype(&mut session, &mut files, &track, "");
    let whole = compiled(&files);
    assert_eq!(impact(&whole, renamed).tracks, before - 1, "one is deleted");
    let now = impact(session.index().unwrap(), renamed);
    assert_eq!(now, impact(&whole, renamed));
}

#[test]
fn pads_that_touch_are_marked_at_the_same_one() {
    let (mut session, mut files) = open(|t| t);
    // The first two-pad package's first pad goes onto its second, a little past it.
    let line = |x: &str| format!("at = [{x}, 0] mm, layers = smd }}");
    retype(&mut session, &mut files, &line("-0.3775"), &line("0.6"));
    let whole = fresh(&files);
    let touching = rows(&whole, "clearance");
    assert!(!touching.is_empty(), "the pads touch");
    assert_eq!(rows(board(&session), "clearance"), touching);
}

#[test]
fn a_piece_of_a_pour_goes_with_the_via_that_held_it() {
    // A ground pour on the back, around one ground via.
    let outline = "[[-10, -7], [-7.5, -7], [-7.5, -4.5], [-10, -4.5]] mm";
    let pour =
        format!("    pour GND = {{ id = 900, layers = [B.Cu], outline = {outline} }}\n    pour ");
    let (mut session, mut files) = open(|t| t.replacen("    pour ", &pour, 1));
    let of = |board: &BoardIndex| {
        let zone = board.zones.iter().find(|z| z.id == 900).expect("the pour");
        serde_json::to_value(zone).unwrap()
    };
    let before = of(board(&session));
    let via = "            { id = 29, at = [-8.75, -5.53] mm, size = 0.45 mm, drill = 0.2 mm },\n";
    retype(&mut session, &mut files, via, "");
    let whole = of(&fresh(&files));
    assert_ne!(whole, before, "nothing of its net is left there");
    assert_eq!(of(board(&session)), whole);
}

#[test]
fn a_pad_deleted_beside_a_pour_leaves_the_others_counted() {
    // The pours reach the header's two ground pads and stop short of its third pad.
    let (mut session, mut files) = open_project("io/io", |t| {
        t.replace("[106, 48], [1, 48]] mm", "[106, 8], [1, 8]] mm")
    });
    let text = &files[LAYOUT];
    let header = text
        .find("package \"PinHeader_2x05_P2.54mm_Vertical\" = {")
        .expect("its package");
    let at = header + text[header..].find("            { number = \"3\"").unwrap();
    let pad = text[at..at + text[at..].find('\n').unwrap() + 1].to_owned();
    assert_eq!(text.find(&pad), Some(at), "the header's own");
    retype(&mut session, &mut files, &pad, "");
    let whole = fresh(&files);
    for code in ["min-spokes", "unrouted"] {
        assert_eq!(rows(board(&session), code), rows(&whole, code), "{code}");
    }
}

#[test]
fn a_pad_added_before_another_leaves_its_missing_spokes_reported() {
    // The header's ground pad is just past the pour's edge, so no spoke reaches it.
    let ground = "at = [1.27, -5.08] mm, layers = through";
    let past = "at = [1.27, -12.9] mm, layers = through";
    let (mut session, mut files) = open(|t| t.replacen(ground, past, 1));
    let before = rows(board(&session), "min-spokes").len();
    assert!(before > 0, "no spoke reaches it");
    // Another pad goes in before it, away from the pour.
    let first = "            { number = \"1\", shape = rect, size = [1.7, 1.7] mm";
    let added = "            { number = \"3\", shape = oval, size = [1.7, 1.7] mm, at = [9, 0] mm, layers = through, drill = 1 mm },\n";
    retype(&mut session, &mut files, first, &format!("{added}{first}"));
    let whole = fresh(&files);
    let missing = rows(&whole, "min-spokes");
    assert_eq!(missing.len(), before, "it is still there");
    assert_eq!(rows(board(&session), "min-spokes"), missing);
}

#[test]
fn a_pour_stays_clear_of_a_via_that_a_whole_read_gives_another_net() {
    let (mut session, mut files) = open_project("io/io", |t| t);
    let via = "            { id = 61, at = [16, 25] mm, size = 0.5 mm, drill = 0.25 mm },\n";
    let text = files[LAYOUT].replacen(via, "", 1);
    let ground = "            { id = 192, at = [20, 23] mm";
    let given = text.replacen(ground, &format!("{via}{ground}"), 1);
    assert_eq!(
        given.len(),
        files[LAYOUT].len(),
        "the via is among the ground net's"
    );
    // A package changes with it, so the layout is read whole.
    let given = given.replacen("at = [-0.3775, 0] mm", "at = [-0.3780, 0] mm", 1);
    files.insert(LAYOUT.into(), given);
    recompile(&mut session, &files);
    assert!(session.timings.whole);
    let pours = |board: &BoardIndex| serde_json::to_value(&board.zones).unwrap();
    assert!(pours(board(&session)) == pours(&fresh(&files)), "the pours");
}
