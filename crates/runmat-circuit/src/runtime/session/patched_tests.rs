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
    // A patch keeps the change plans while no part's identity, nets or room changed, so where they
    // would put a new part is as of then. Review and apply work the plans out afresh.
    index.eco = state.index.eco.clone();
    index.back_annotation = state.index.back_annotation.clone();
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

/// `edits` random edits of `layout`, each checked. An edit the reader refuses, or reads whole, is
/// left out; every fifth goes back to an earlier text.
fn run(files: &mut Files, layout: &str, seed: u64, edits: usize) {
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
            edited(&files[layout], &mut random)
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
        if session.timings.whole {
            continue;
        }
        done += 1;
        check(&session, &format!("seed {seed}, edit {done} ({what})"));
        past.push(text);
    }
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

/// The board with `text` as its layout, compiled by a session that held the one before it.
fn step(session: &mut Session, files: &mut Files, layout: &str, text: String, what: &str) {
    files.insert(layout.to_owned(), text);
    let options = CompileOptions::default();
    let out = session.compile(layout, &files[layout], files, &options);
    assert!(out.diagnostics.is_empty(), "{what}: {:?}", out.diagnostics);
    assert_eq!(session.timings.whole, what == "opened", "{what}");
    check(session, what);
}

#[test]
fn copper_that_reaches_or_leaves_a_via_works_its_stub_out_again() {
    let (mut files, layout) = read("tests/projects/ddr", "ddr_lane");
    with_rules(
        &mut files,
        &layout,
        "    rule stub = { select = via, stub_max = 0.2 mm, backdrill = true }\n",
    );
    let first = files[&layout].clone();
    let lines: Vec<String> = first.split_inclusive('\n').map(str::to_owned).collect();
    let layers: BTreeSet<&str> = lines
        .iter()
        .filter(|l| l.contains(TRACK))
        .filter_map(|l| between(l, "layer = ", ","))
        .collect();
    let vias = (0..lines.len()).filter(|&i| lines[i].contains(VIA) && lines[i].contains("at = ["));
    let mut session = Session::new();
    step(&mut session, &mut files, &layout, first.clone(), "opened");
    let mut stubs = BTreeSet::new();
    let count = |s: &Session| s.board.as_ref().map(|b| b.drc.via_stubs().count());
    for i in vias.step_by(5).take(6) {
        for layer in &layers {
            let Some((k, line)) = drawn_to(&lines, i, layer) else {
                continue;
            };
            let mut now = lines.clone();
            now.insert(k, line);
            step(
                &mut session,
                &mut files,
                &layout,
                now.concat(),
                "a track drawn to a via",
            );
            stubs.insert(count(&session));
            step(
                &mut session,
                &mut files,
                &layout,
                first.clone(),
                "the track gone",
            );
            stubs.insert(count(&session));
        }
    }
    // Each pour cut to the half on one side of its diagonal, then whole again.
    for i in (0..lines.len()).filter(|&i| lines[i].trim_start().starts_with("pour ")) {
        let Some(outline) = between(&lines[i], "outline = [", "]]") else {
            continue;
        };
        let corners: Vec<&str> = outline.split("], ").collect();
        let mut now = lines.clone();
        now[i] = lines[i].replacen(outline, &corners[..3.min(corners.len())].join("], "), 1);
        step(
            &mut session,
            &mut files,
            &layout,
            now.concat(),
            "half a pour",
        );
        stubs.insert(count(&session));
        step(
            &mut session,
            &mut files,
            &layout,
            first.clone(),
            "the pour whole",
        );
    }
    assert!(stubs.len() > 2, "the edits change no stub: {stubs:?}");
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
