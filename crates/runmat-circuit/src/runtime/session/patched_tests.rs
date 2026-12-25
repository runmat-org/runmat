//! A patched board is the board checked whole. Random edits of real boards go through one session;
//! after each, its fills, every finding and the whole projection equal those of the same board with
//! new rules, new fills and a full design-rule run.

use super::*;
use crate::geom::poly::PolySet;

/// xorshift64*: the same edits on every run.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn below(&mut self, n: usize) -> usize {
        ((self.next() >> 33) as usize) % n.max(1)
    }
    /// A distance in mm: mostly small, now and then across the board.
    fn step(&mut self) -> f64 {
        let reach = [0.05, 0.3, 1.0, 8.0][self.below(4)];
        ((self.below(2001) as f64 / 1000.0 - 1.0) * reach * 1e4).round() / 1e4
    }
}

/// `line` with the first point after `key` moved.
fn moved(line: &str, key: &str, random: &mut Random) -> Option<String> {
    let at = line.find(key)? + key.len();
    let end = at + line[at..].find(']')?;
    let (x, y) = line[at..end].split_once(", ")?;
    let (x, y): (f64, f64) = (x.parse().ok()?, y.parse().ok()?);
    let (x, y) = (x + random.step(), y + random.step());
    Some(format!("{}{x:.4}, {y:.4}{}", &line[..at], &line[end..]))
}

/// `line` with the length after `key` scaled.
fn scaled(line: &str, key: &str, random: &mut Random) -> Option<String> {
    let at = line.find(key)? + key.len();
    let end = at + line[at..].find(' ')?;
    let v: f64 = line[at..end].parse().ok()?;
    let v = v * [0.5, 0.8, 1.3, 2.0][random.below(4)];
    Some(format!("{}{v:.4}{}", &line[..at], &line[end..]))
}

/// A track's or via's line without its id, so the reader numbers it as a new item.
fn fresh(line: &str) -> String {
    match line
        .split_once("id = ")
        .map(|(a, b)| (a, b.split_once(", ")))
    {
        Some((a, Some((_, b)))) => format!("{a}{b}"),
        _ => line.to_owned(),
    }
}

/// The text of `line` after `key`, up to `end`.
fn between<'a>(line: &'a str, key: &str, end: &str) -> Option<&'a str> {
    let at = line.find(key)? + key.len();
    Some(&line[at..at + line[at..].find(end)?])
}

const TRACK: &str = "from = [";
const VIA: &str = "drill = ";

/// A track of via line `i`'s net drawn to that via on `layer`, and the line it goes before.
fn drawn_to(lines: &[String], i: usize, layer: &str) -> Option<(usize, String)> {
    let to = between(&lines[i], "at = [", "]")?;
    let heads = |l: &String| l.starts_with("    ") && !l[4..].starts_with(' ');
    let route = lines[..i].iter().rposition(heads)?;
    let k = route + lines[route..i].iter().rposition(|l| l.contains(TRACK))?;
    let line = fresh(&lines[k]);
    let line = line.replacen(between(&line, TRACK, "]")?, to, 1);
    let line = line.replacen(between(&line, "layer = ", ",")?, layer, 1);
    Some((k, line))
}

/// One random edit of a layout's text: what it was, and the text after it.
fn edited(text: &str, random: &mut Random) -> Option<(&'static str, String)> {
    let mut lines: Vec<String> = text.split_inclusive('\n').map(str::to_owned).collect();
    let find = |random: &mut Random, want: &dyn Fn(&str) -> bool| {
        let all: Vec<usize> = (0..lines.len()).filter(|&i| want(&lines[i])).collect();
        (!all.is_empty()).then(|| all[random.below(all.len())])
    };
    let part = |l: &str| l.trim_start().starts_with("footprint ");
    let track = |l: &str| l.contains("layer = ") && l.contains(TRACK);
    let via = |l: &str| l.trim_start().starts_with('{') && l.contains("at = [") && l.contains(VIA);
    let pour = |l: &str| l.trim_start().starts_with("pour ");
    let what = match random.below(15) {
        0..=2 => {
            let i = find(random, &part)?;
            lines[i] = moved(&lines[i], "at = [", random)?;
            "a part moved"
        }
        3 => {
            let i = find(random, &via)?;
            lines[i] = moved(&lines[i], "at = [", random)?;
            "a via moved"
        }
        4 => {
            let i = find(random, &track)?;
            lines[i] = moved(&lines[i], TRACK, random)?;
            "a track's end moved"
        }
        5 => {
            let i = find(random, &track)?;
            lines[i] = scaled(&lines[i], "width = ", random)?;
            "a track's width"
        }
        6 => {
            let i = find(random, &|l| track(l) || via(l))?;
            lines.remove(i);
            "a track or via deleted"
        }
        7 => {
            let i = find(random, &track)?;
            let line = moved(&fresh(&lines[i]), TRACK, random)?;
            lines.insert(i, line);
            "a track added"
        }
        8 => {
            let i = find(random, &via)?;
            let line = moved(&fresh(&lines[i]), "at = [", random)?;
            lines.insert(i, line);
            "a via added"
        }
        9 => {
            // Copper of another net: the line goes to another route's list of the same kind.
            let vias = random.below(2) == 0;
            let like = |l: &str| if vias { via(l) } else { track(l) };
            let (i, j) = (find(random, &like)?, find(random, &like)?);
            let line = lines.remove(i);
            lines.insert(j.min(lines.len()), line);
            "a track or via on another net"
        }
        10 => {
            let i = find(random, &pour)?;
            lines[i] = moved(&lines[i], "outline = [[", random)?;
            "a pour's corner moved"
        }
        11 => {
            let i = find(random, &|l| l.trim_start().starts_with("keepout "))?;
            lines[i] = moved(&lines[i], "outline = [[", random)?;
            "a keepout's corner moved"
        }
        12 => {
            // A pad of a package: every part that uses it changes.
            let i = find(random, &|l| l.contains("{ number = "))?;
            lines[i] = moved(&lines[i], "at = [", random)?;
            "a package's pad moved"
        }
        13 => {
            let i = find(random, &via)?;
            let layer = between(&lines[find(random, &track)?], "layer = ", ",")?.to_owned();
            let (k, line) = drawn_to(&lines, i, &layer)?;
            lines.insert(k, line);
            "a track drawn to a via"
        }
        _ => {
            let i = find(random, &part)?;
            let turned = lines[i].replacen(" mm, ", " mm, rotation = 30 deg, ", 1);
            lines[i] = if lines[i].contains("rotation = ") {
                scaled(&lines[i], "rotation = ", random)?
            } else {
                turned
            };
            "a part turned"
        }
    };
    Some((what, lines.concat()))
}

type Fills = Vec<(ItemId, BTreeMap<CopperIndex, PolySet>)>;

fn fills(board: &Board) -> Fills {
    let of = |z: &crate::layout::Zone| (z.id, z.fill.clone());
    board.zones.values().map(of).collect()
}

/// The session's board with new rules, new fills and a full run: its fills, findings, projection.
fn whole(session: &Session) -> (Fills, Drc, CircuitIndex) {
    let (state, schematic) = (
        session.board.as_ref().expect("a board"),
        session.schematic.as_ref().expect("a schematic"),
    );
    let mut board = state.parsed.board.clone().expect("read");
    let pairs = state.drc.diff_pairs().to_vec();
    let (mut rules, _) = BoardRules::for_board(&board);
    rules.rebuild(&BoardGraph::new(&board, &pairs));
    let everywhere = FillDirty::everywhere();
    let mut cache = FillCache::default();
    let (reports, _) = fill_zones_cached(&mut board, &rules, &pairs, &mut cache, &everywhere);
    let drc = Drc::run(&board, &rules, &pairs, &reports);
    let mut index = schematic.index.clone();
    add_board(&mut index, &board, &rules, &drc);
    let plans = crate::runtime::plans(&schematic.project, &board, None);
    add_eco(&mut index, &plans.0, &plans.1, &board);
    (fills(&board), drc, index)
}

/// Where two projections first differ, with the patched and the whole value.
fn differs(a: &serde_json::Value, b: &serde_json::Value, at: String) -> Option<String> {
    use serde_json::Value::{Array, Object};
    match (a, b) {
        _ if a == b => None,
        (Object(x), Object(y)) if x.keys().eq(y.keys()) => {
            let mut fields = x.iter();
            fields.find_map(|(k, v)| differs(v, &y[k], format!("{at}.{k}")))
        }
        (Array(x), Array(y)) if x.len() == y.len() => {
            let mut pairs = x.iter().zip(y).enumerate();
            pairs.find_map(|(i, (v, w))| differs(v, w, format!("{at}[{i}]")))
        }
        _ => {
            let short = |v: &serde_json::Value| v.to_string().chars().take(600).collect::<String>();
            Some(format!("{at}: {} | {}", short(a), short(b)))
        }
    }
}

fn check(session: &Session, what: &str) {
    let (filled, drc, index) = whole(session);
    let state = session.board.as_ref().expect("a board");
    let board = state.parsed.board.as_ref().expect("read");
    assert!(filled == fills(board), "{what}: the pours differ");
    let (now, then) = (state.drc.findings(), drc.findings());
    for f in &now {
        assert!(
            then.contains(f),
            "{what}: only after the patch: {f:#?}\nwhole: {:#?}",
            then.iter()
                .filter(|t| t.code == f.code && t.items == f.items)
                .collect::<Vec<_>>()
        );
    }
    for f in &then {
        assert!(now.contains(f), "{what}: missing after the patch: {f:#?}");
    }
    assert_eq!(now, then, "{what}: the findings' order");
    if state.index != index {
        let json = |i: &CircuitIndex| serde_json::to_value(i).expect("writes");
        let at = differs(&json(&state.index), &json(&index), String::new());
        panic!("{what}: the projection differs from the whole one: {at:?}");
    }
}

/// `edits` random edits of `layout`, each checked. An edit the reader refuses is
/// left out; every fifth goes back to an earlier text.
fn run(files: &mut Files, layout: &str, seed: u64, edits: usize) {
    run_with(files, layout, seed, edits, edited);
}

/// [`run`] with the edits `edit` makes. Returns what each one was, and whether the file was read
/// whole.
fn run_with(
    files: &mut Files,
    layout: &str,
    seed: u64,
    edits: usize,
    edit: impl Fn(&str, &mut Random) -> Option<(&'static str, String)>,
) -> Vec<(&'static str, bool)> {
    let mut made = Vec::new();
    let mut random = Random(seed);
    let options = CompileOptions::default();
    let mut session = Session::new();
    let first = session.compile(layout, &files[layout], files, &options);
    assert!(first.diagnostics.is_empty(), "{:?}", first.diagnostics);
    check(&session, "as opened");
    let mut past = vec![files[layout].clone()];
    let (mut done, mut tries) = (0, 0);
    while done < edits {
        tries += 1;
        assert!(tries < edits * 20, "{done} of {edits} edits could be made");
        let back = random.below(5) == 0;
        let next = if back {
            let to = past.len().saturating_sub(2 + random.below(3));
            Some(("an earlier text", past[to].clone()))
        } else {
            edit(&files[layout], &mut random)
        };
        let Some((what, text)) = next.filter(|(_, t)| *t != files[layout]) else {
            continue;
        };
        let read = crate::syntax::board::parse_board(layout, &text);
        if !read.diagnostics.is_empty() {
            continue;
        }
        files.insert(layout.to_owned(), text.clone());
        let out = session.compile(layout, &text, files, &options);
        assert!(out.diagnostics.is_empty(), "{:?}", out.diagnostics);
        done += 1;
        let how = if session.timings.whole {
            "read whole"
        } else {
            "patched"
        };
        check(
            &session,
            &format!("seed {seed}, edit {done} ({what}, {how})"),
        );
        made.push((what, session.timings.whole));
        past.push(text);
    }
    made
}

fn read(dir: &str, name: &str) -> (Files, String) {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(dir);
    let mut files = Files::new();
    for kind in ["circuit", "circuit.layout", "circuit.lock"] {
        if let Ok(text) = std::fs::read_to_string(dir.join(format!("{name}.{kind}"))) {
            files.insert(format!("/p/{name}.{kind}"), text);
        }
    }
    (files, format!("/p/{name}.circuit.layout"))
}

const KEEPOUT: &str = "    keepout \"k\" = { outline = [[-4, -4], [2, -4], [2, 3], [-4, 3]] mm }\n";

/// `rules` written before the first net statement.
fn with_rules(files: &mut Files, layout: &str, rules: &str) {
    let text = &files[layout];
    let at = text.find("\n    net ").expect("a net statement") + 1;
    let text = format!("{}{rules}{}", &text[..at], &text[at..]);
    files.insert(layout.to_owned(), text);
}

#[test]
fn random_edits_of_matched_nets_with_back_drills_equal_the_whole_check() {
    let (mut files, layout) = read("tests/projects/ddr", "ddr_lane");
    with_rules(
        &mut files,
        &layout,
        "    rule stub = { select = via, stub_max = 0.2 mm, backdrill = true }\n",
    );
    with_rules(&mut files, &layout, KEEPOUT);
    for seed in [7, 8] {
        run(&mut files, &layout, seed, 40);
    }
}

#[test]
fn random_edits_of_a_pair_on_a_controlled_stack_equal_the_whole_check() {
    let (mut files, layout) = read("tests/projects/usb", "usb_bridge");
    with_rules(
        &mut files,
        &layout,
        "    rule pair = { select = \":net(USB_D*)\", skew_max = 1 ps, impedance = 50 ohm, stub_max = 0.3 mm }\n",
    );
    with_rules(&mut files, &layout, KEEPOUT);
    for seed in [11, 12] {
        run(&mut files, &layout, seed, 40);
    }
}

#[test]
fn random_edits_of_a_board_with_pours_equal_the_whole_check() {
    let params = crate::fixture::LargeParams {
        channels: 2,
        copper_layers: 8,
        route_every: 1,
        pours: true,
    };
    let (mut files, _) = crate::fixture::large_files(&params);
    run(&mut files, crate::fixture::LARGE_LAYOUT, 13, 25);
}

#[test]
fn random_edits_with_schematic_changes_pending_equal_the_whole_check() {
    let (mut files, layout) = read("tests/projects/io", "io");
    // C3 is not on the board yet: its change says where it would go.
    let text = &files[&layout];
    let kept = |l: &&str| !l.trim_start().starts_with("footprint C3 ");
    let without: String = text.split_inclusive('\n').filter(kept).collect();
    assert_ne!(&without, text, "C3 was on the board");
    files.insert(layout.clone(), without);
    run(&mut files, &layout, 17, 12);
}

/// The two-channel board with each kind of change pending that lists copper or offers a place.
fn with_all_pending() -> (Files, String) {
    let (mut files, layout) = read("tests/projects/io", "io");
    let mut text = files[&layout].clone();
    let mut put = |from: &str, to: &str| {
        assert!(text.contains(from), "{from}");
        text = text.replacen(from, to, 1);
    };
    // A part to add with a room to go in, and one without.
    let before = files[&layout].clone();
    for start in [
        "    footprint C3 = {",
        "        footprint C3 = ",
        "    footprint C6 = {",
        "        footprint C6 = ",
        "    room \"ch[1]\" = {",
        // A part the schematic doesn't have.
        "        footprint R900 = ",
    ] {
        let line = before.split_inclusive('\n').find(|l| l.starts_with(start));
        put(line.expect("the line"), "");
    }
    put("footprint R900 = {", "footprint R901 = {");
    // Another package.
    put(
        "footprint C900 = { package = C_0402_1005Metric_IPCN",
        "footprint C900 = { package = R_0402_1005Metric_IPCN",
    );
    // Two pins swapped on the board.
    put(
        "pads = { \"1\" = \"/ch[1]/FBK\", \"2\" = ADC1 }, properties",
        "pads = { \"1\" = ADC1, \"2\" = \"/ch[1]/FBK\" }, properties",
    );
    // A net the schematic doesn't have.
    put(
        "    net GND : power\n",
        "    net GND : power\n    net OLD\n",
    );
    put(
        "    route AIN1 = {\n",
        "    route OLD = {\n        tracks = [\n            { id = 9001, layer = F.Cu, width = 0.15 mm, from = [80, 30] mm, to = [84, 30] mm },\n        ]\n    }\n    route AIN1 = {\n",
    );
    files.insert(layout.clone(), text);
    (files, layout)
}

/// What each pending change that depends on copper or places says now, by its kind and id.
fn followed(session: &Session) -> BTreeMap<(&'static str, String), String> {
    use crate::eco::ChangeKind::*;
    let plans = &session.board.as_ref().expect("a board").plans;
    let changes = plans.0.changes.iter().chain(&plans.1.changes);
    let depends = changes.filter(|c| {
        matches!(
            c.kind,
            AddComponent
                | RemoveComponent
                | ChangeFootprint
                | ChangePinNet
                | RenameNet
                | RemoveNet
                | AddRoom
                | SwapPins
                | SwapGates
        )
    });
    depends
        .map(|c| {
            (
                (c.kind.as_str(), format!("{:?} {}", c.direction, c.id)),
                format!("{:?}", c.impact),
            )
        })
        .collect()
}

/// Makes each edit `wanted` names (a layout's line, and the route it is in) and takes it back: a
/// part moves, a track or via goes. The plans have to equal new ones each time. Returns the kinds
/// of change that followed, and the ones that never said anything else.
fn follow(
    files: &mut Files,
    layout: &str,
    wanted: impl Fn(&str, &str) -> bool,
) -> (BTreeSet<&'static str>, BTreeSet<&'static str>) {
    let options = CompileOptions::default();
    let mut session = Session::new();
    let first = session.compile(layout, &files[layout], files, &options);
    assert!(first.diagnostics.is_empty(), "{:?}", first.diagnostics);
    let opened = files[layout].clone();
    let lines: Vec<&str> = opened.split_inclusive('\n').collect();
    let mut last = followed(&session);
    let mut still: BTreeSet<&str> = last.keys().map(|(kind, _)| *kind).collect();
    let mut moving = BTreeSet::new();
    let mut random = Random(1);
    let mut route = "";
    for (i, line) in lines.iter().enumerate() {
        if let Some(name) = line.strip_prefix("    route ") {
            route = name.split(" = ").next().unwrap_or_default();
        }
        let part = line.starts_with("    footprint ");
        if !(part || line.contains("{ id = ")) || !wanted(line, route) {
            continue;
        }
        let edited = if part {
            moved(line, "at = [", &mut random).expect("a place")
        } else {
            String::new()
        };
        let next = [lines[..i].concat(), edited, lines[i + 1..].concat()].concat();
        for text in [next, opened.clone()] {
            files.insert(layout.to_owned(), text);
            session.compile(layout, &files[layout], files, &options);
            assert!(!session.timings.whole, "{line} patches the board");
            let state = session.board.as_ref().expect("a board");
            let board = state.parsed.board.as_ref().expect("read");
            let project = &session.schematic.as_ref().expect("a schematic").project;
            let whole = crate::runtime::plans(project, board, None);
            assert!(state.plans == whole, "the plans differ after {line}");
            let now = followed(&session);
            for (change, said) in &now {
                if last.get(change) != Some(said) {
                    still.remove(change.0);
                    moving.insert(change.0);
                }
            }
            last = now;
        }
    }
    (moving, still)
}

#[test]
fn every_kind_of_pending_change_follows_the_edit_beside_it() {
    let (mut files, layout) = with_all_pending();
    let (moving, still) = follow(&mut files, &layout, |line, route| {
        let part = line.starts_with("    footprint ");
        // At the part to remove, the one with another package and the gates swapped; the net's own.
        let ids = [56, 55, 185, 9001];
        let named = ids
            .iter()
            .any(|id| line.contains(&format!("{{ id = {id},")));
        part || named || route == "\"-5V\"" || route.starts_with("\"/ch[1]/")
    });
    assert_eq!(still, BTreeSet::new(), "no edit changed what these say");
    assert_eq!(moving.len(), 9, "{moving:?}");
}

#[test]
fn random_edits_with_every_kind_of_change_pending_equal_the_whole_check() {
    let (mut files, layout) = with_all_pending();
    run(&mut files, &layout, 19, 12);
}

/// A room's or the board's outline: one corner moved, or a room taken out.
fn edited_area(text: &str, random: &mut Random) -> Option<(&'static str, String)> {
    let mut lines: Vec<String> = text.split_inclusive('\n').map(str::to_owned).collect();
    let line = |start: &str| lines.iter().position(|l| l.starts_with(start));
    let what = match random.below(5) {
        0 | 1 => {
            let i = line("    room ")?;
            lines[i] = moved(&lines[i], "outline = [[", random)?;
            "a room's corner moved"
        }
        2 => {
            let i = line("    room ")?;
            lines.remove(i);
            "a room taken out"
        }
        _ => {
            let i = line("    outline = [[")?;
            // The far corner: new parts without a room go beside it.
            lines[i] = moved(&lines[i], "], [", random)?;
            "the board's corner moved"
        }
    };
    Some((what, lines.concat()))
}

#[test]
fn places_of_new_parts_follow_the_rooms_and_the_outline() {
    let (mut files, layout) = with_all_pending();
    let options = CompileOptions::default();
    let opened = files[&layout].clone();
    let room = opened.lines().find(|l| l.starts_with("    room "));
    let room = format!("{}\n", room.expect("a room"));
    let outline = "    outline = [[0, 0], [107, 0], [107, 49], [0, 49]] mm\n";
    let smaller = "    outline = [[0, 0], [107, 0], [107, 49], [0, 49], [0, 1]] mm\n";
    let wider = "    outline = [[0, 0], [120, 0], [120, 49], [0, 49]] mm\n";
    let right = room.replace("[33.21, ", "[40, ");
    assert!(opened.contains(outline) && right != room);
    let mut session = Session::new();
    session.compile(&layout, &opened, &files, &options);
    let as_opened = followed(&session);
    for (what, from, to, others) in [
        ("a room is narrower", room.as_str(), right.as_str(), true),
        ("a room goes", room.as_str(), "", true),
        ("the board is wider", outline, wider, true),
        ("the outline has a point more", outline, smaller, false),
    ] {
        for (text, back) in [
            (opened.replacen(from, to, 1), false),
            (opened.clone(), true),
        ] {
            files.insert(layout.clone(), text);
            session.compile(&layout, &files[&layout], &files, &options);
            check(&session, what);
            assert!(session.timings.whole, "{what}: the file is read whole");
            let same = followed(&session) == as_opened;
            assert_eq!(same, back || !others, "{what}, taken back: {back}");
        }
    }
}

#[test]
fn random_edits_of_rooms_and_the_outline_with_changes_pending_equal_the_whole_check() {
    let (mut files, layout) = with_all_pending();
    // Every other edit is one that patches the board.
    let turn = std::cell::Cell::new(false);
    let either = |text: &str, random: &mut Random| {
        turn.set(!turn.get());
        if turn.get() {
            edited_area(text, random)
        } else {
            edited(text, random)
        }
    };
    let made = run_with(&mut files, &layout, 23, 16, either);
    let area = |what: &str| what.contains("room") || what.contains("the board's");
    let (areas, items): (Vec<_>, Vec<_>) = made.iter().partition(|(what, _)| area(what));
    assert!(areas.len() > 3, "{made:?}");
    assert!(areas.iter().all(|(_, whole)| *whole), "{made:?}");
    assert!(items.iter().any(|(_, whole)| !whole), "{made:?}");
}

/// `opened`, then `from` as `to`, then back: at each step the session's pours are those of the
/// board filled afresh and of the fabrication export, and the last are the first. Returns the
/// number of clearance findings at each step; they too are those of the board checked afresh.
fn pours_follow(files: &mut Files, layout: &str, what: &str, from: &str, to: &str) -> Vec<usize> {
    let options = CompileOptions::default();
    let opened = files[layout].clone();
    assert!(opened.contains(from), "{what}: {from}");
    let mut session = Session::new();
    let (mut seen, mut near) = (Vec::new(), Vec::new());
    for text in [opened.clone(), opened.replace(from, to), opened] {
        files.insert(layout.to_owned(), text);
        session.compile(layout, &files[layout], files, &options);
        let state = session.board.as_ref().expect("a board");
        let now = fills(state.parsed.board.as_ref().expect("read"));
        let request = crate::fab::set::FabRequest {
            gerber: false,
            drawing: false,
            ipc2581: false,
            odb: false,
            assembly_drawing: false,
            ..Default::default()
        };
        let set = export_fabrication(layout, &files[layout], files, &options, &request, None);
        let exported = fills(&set.expect("exports").filled);
        assert!(
            now == exported,
            "{what}: the pours differ from the export's"
        );
        check(&session, what);
        let found = state.drc.findings();
        near.push(found.iter().filter(|f| f.code == "clearance").count());
        seen.push(now);
    }
    assert!(seen[0] != seen[1], "{what}: the pours change");
    assert!(seen[0] == seen[2], "{what}: taken back, they are the first");
    near
}

const OUTLINE: &str = "    outline = [[0, 0], [107, 0], [107, 49], [0, 49]] mm\n";

#[test]
fn pours_follow_the_board_outline_and_its_cutouts() {
    let (mut files, layout) = read("tests/projects/io", "io");
    let narrower = "    outline = [[0, 0], [100, 0], [100, 49], [0, 49]] mm\n";
    pours_follow(&mut files, &layout, "a narrower board", OUTLINE, narrower);
    let hole = "    cutout = [[70, 34], [70, 44], [80, 44], [80, 34]] mm\n";
    let with_hole = format!("{OUTLINE}{hole}");
    pours_follow(&mut files, &layout, "a cutout", OUTLINE, &with_hole);
}

/// A rule that keeps pours `of` 2 mm from the board's edge.
fn far_from_the_edge(of: &str) -> String {
    format!("    rule far = {{ between = [\"{of}\", \"edge\"], edge_clearance = 2 mm }}\n")
}

#[test]
fn pours_follow_the_boards_clearance_to_its_edge() {
    let (mut files, layout) = read("tests/projects/io", "io");
    let (from, to) = ("copper_to_edge = 0.3 mm", "copper_to_edge = 3 mm");
    pours_follow(&mut files, &layout, "the limit", from, to);
}

#[test]
fn pours_follow_the_clearance_to_the_edge_in_a_nets_rule() {
    let (mut files, layout) = read("tests/projects/io", "io");
    with_rules(&mut files, &layout, &far_from_the_edge("zone:net(GND)"));
    let (from, to) = ("edge_clearance = 2 mm", "edge_clearance = 4 mm");
    pours_follow(&mut files, &layout, "a net's rule", from, to);
}

#[test]
fn pours_follow_the_clearance_to_the_edge_in_a_regions_rule() {
    let (mut files, layout) = read("tests/projects/io", "io");
    let text = &files[&layout];
    let start = text.find("    stackup rigid {").expect("a stack-up");
    let end = start + text[start..].find("\n    }\n").expect("its end") + 7;
    let stack = text[start..end].replace("stackup rigid", "stackup other");
    let area = "[[80, 0], [107, 0], [107, 49], [80, 49]] mm";
    let region = format!("    region part = {{ stackup = other, outline = {area} }}\n");
    let text = format!("{}{stack}{region}{}", &text[..end], &text[end..]);
    files.insert(layout.clone(), text);
    let rule = far_from_the_edge("zone:in-region(part)");
    with_rules(&mut files, &layout, &rule);
    let (from, to) = ("edge_clearance = 2 mm", "edge_clearance = 4 mm");
    pours_follow(&mut files, &layout, "a region's rule", from, to);
}

#[test]
fn pours_and_findings_follow_a_net_renamed_out_of_its_rules() {
    let (mut files, layout) = read("tests/projects/io", "io");
    with_rules(&mut files, &layout, &far_from_the_edge("zone:net(GN*)"));
    let own = "    rule own = { between = [\":net(GN*)\", \"copper\"], clearance = 0.6 mm }\n";
    with_rules(&mut files, &layout, own);
    // The pour keeps its own name, and with it everything it says itself.
    let text = files[&layout].replace("name = GND", "name = plane");
    files.insert(layout.clone(), text);
    let near = pours_follow(&mut files, &layout, "a net renamed", "GND", "EARTH");
    assert!(near[1] < near[0] && near[2] == near[0], "{near:?}");
}
