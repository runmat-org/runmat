//! Flex and rigid-flex boards: construction, materials, folding, coverlay and stiffeners,
//! regional rules and bend checks, on the two boards of `fixture::flex`. Each limit is tried
//! just inside, at and just outside.

use runmat_circuit::board_rules::{BItem, BoardGraph, BoardRules};
use runmat_circuit::drc::{layer_fragment, Drc, DrcFinding};
use runmat_circuit::elab::Severity;
use runmat_circuit::fixture::{RIGID_FLEX_LAYOUT, SIDE_KEY_LAYOUT};
use runmat_circuit::flex::construction::Construction;
use runmat_circuit::flex::{FlexModel, Subject};
use runmat_circuit::geom::poly::{PolySet, Polygon};
use runmat_circuit::geom::{mm, Point};
use runmat_circuit::layout::*;
use runmat_circuit::syntax::board::{canonical, parse_board, print_board, ParsedBoard};
use runmat_circuit::zone::fill_zones;

mod construction;
mod materials;
mod motion;
mod folding;
mod coverlay;
mod copper;
mod rules;
mod bends;
mod limits;
mod incremental;
mod edit;
mod pose;
mod solid;
mod readback;
mod fabrication;
mod drawings;

/// Reads `text` as the file its layout is named for.
fn read(text: &str) -> ParsedBoard {
    let name = text.split_whitespace().nth(1).unwrap();
    parse_board(&format!("{name}.circuit.layout"), text)
}

fn diagnostics(text: &str) -> Vec<(String, String)> {
    read(text)
        .diagnostics
        .into_iter()
        .map(|d| (d.code.unwrap_or_default(), d.message))
        .collect()
}

/// `text` with each `(from, to)` replaced; every `from` must be there.
fn edited(text: &str, edits: &[(&str, &str)]) -> String {
    edits.iter().fold(text.to_owned(), |t, (from, to)| {
        assert!(t.contains(from), "no `{from}` in the layout");
        t.replace(from, to)
    })
}

/// The board, which prints and reads back as itself.
fn board(text: &str, edits: &[(&str, &str)]) -> Board {
    let text = edited(text, edits);
    let parsed = read(&text);
    assert!(parsed.diagnostics.is_empty(), "{:#?}", parsed.diagnostics);
    let b = parsed.board.unwrap();
    let again = read(&print_board(&b, &[]));
    assert!(again.diagnostics.is_empty(), "{:#?}", again.diagnostics);
    assert_eq!(canonical(&again.board.unwrap()), canonical(&b));
    b
}

const PAIR: [(&str, &str); 1] = [("CAM_P", "CAM_N")];

fn pairs(b: &Board) -> Vec<(NetId, NetId)> {
    PAIR.iter()
        .filter_map(|(p, n)| Some((b.net(p)?, b.net(n)?)))
        .collect()
}

fn check(b: &mut Board) -> Vec<DrcFinding> {
    let (mut rules, errors) = BoardRules::for_board(b);
    assert!(errors.is_empty(), "{errors:?}");
    let pairs = pairs(b);
    rules.rebuild(&BoardGraph::new(b, &pairs));
    let spokes = fill_zones(b, &rules, &pairs);
    let drc = Drc::run(b, &rules, &pairs, &spokes);
    drc.findings()
        .into_iter()
        .filter(|f| f.code != "unrouted")
        .cloned()
        .collect()
}

fn found(text: &str, edits: &[(&str, &str)]) -> Vec<DrcFinding> {
    check(&mut board(text, edits))
}

fn show(f: &[DrcFinding]) -> String {
    f.iter()
        .map(|f| format!("{} {:?} {:?} {}\n", f.code, f.items, f.severity, f.message))
        .collect()
}

#[track_caller]
fn assert_clean(f: &[DrcFinding]) {
    assert!(f.is_empty(), "{}", show(f));
}

#[track_caller]
fn assert_only(f: &[DrcFinding], code: &str) -> DrcFinding {
    assert!(
        !f.is_empty() && f.iter().all(|f| f.code == code),
        "expected only {code}:\n{}",
        show(f)
    );
    f[0].clone()
}

#[track_caller]
fn assert_has(f: &[DrcFinding], code: &str) -> DrcFinding {
    f.iter()
        .find(|f| f.code == code)
        .unwrap_or_else(|| panic!("no {code}:\n{}", show(f)))
        .clone()
}

fn has(f: &[DrcFinding], code: &str) -> bool {
    f.iter().any(|f| f.code == code)
}

#[test]
fn the_fixtures_are_clean() {
    assert_clean(&found(RIGID_FLEX_LAYOUT, &[]));
    assert_clean(&found(SIDE_KEY_LAYOUT, &[]));
}

/// The rigid-flex board with one more net and `copper` on it.
fn with_copper(copper: &str) -> Board {
    let to = format!("    route SDA = {{ {copper} }}\n    route CAM_P = {{");
    board(RIGID_FLEX_LAYOUT, &[("    route CAM_P = {", &to)])
}

fn rules_of(b: &Board) -> BoardRules {
    let (mut rules, errors) = BoardRules::for_board(b);
    assert!(errors.is_empty(), "{errors:?}");
    rules.rebuild(&BoardGraph::new(b, &pairs(b)));
    rules
}
