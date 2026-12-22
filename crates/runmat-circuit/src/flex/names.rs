//! References a layout makes that name nothing, and names it gives twice. The reader reports
//! them where they are written; the checks report them for a board built in code.

use super::Subject;
use crate::board_rules::regional::IN_REGION;
use crate::layout::Board;
use crate::syntax::layout::words;
use runmat_rules::SourceKey;
use std::collections::BTreeSet;

/// How the layout writes a subject: its statement's word, and its name if it has one.
pub fn written(board: &Board, subject: Subject) -> Option<(&'static str, &str)> {
    let f = &board.flex;
    Some(match subject {
        Subject::Stackup(0) => (words::STACKUP, &board.stackup.name),
        Subject::Stackup(k) => (
            words::STACKUP,
            board.stackups.values().nth(k as usize - 1)?.name.as_str(),
        ),
        Subject::Region(k) => (words::REGION, &board.regions.get(k as usize)?.name),
        Subject::Bend(k) => (words::BEND, &f.bends.get(k as usize)?.name),
        Subject::Folding => (words::FOLDING, ""),
        Subject::State(k) => (words::FOLD_STATE, &f.states.get(k as usize)?.name),
        Subject::Coverlay(k) => (words::COVERLAY, &f.coverlays.get(k as usize)?.name),
        Subject::Stiffener(k) => {
            let s = f.stiffeners.get(k as usize)?;
            let word = if s.plate.is_some() {
                words::STIFFENER
            } else {
                words::TAPE
            };
            (word, &s.name)
        }
    })
}

/// How many statements before `subject` have its word and name.
pub fn repeats(board: &Board, subject: Subject) -> usize {
    let of = |k: u32| match subject {
        Subject::Stackup(_) => Subject::Stackup(k),
        Subject::Region(_) => Subject::Region(k),
        Subject::Bend(_) => Subject::Bend(k),
        Subject::Folding => Subject::Folding,
        Subject::State(_) => Subject::State(k),
        Subject::Coverlay(_) => Subject::Coverlay(k),
        Subject::Stiffener(_) => Subject::Stiffener(k),
    };
    let own = written(board, subject);
    (0..)
        .map(of)
        .take_while(|s| *s < subject)
        .filter(|s| written(board, *s) == own)
        .count()
}

/// Each fault with the statement it is in, in statement order.
pub fn faults(board: &Board) -> Vec<(Subject, String)> {
    let mut out = Vec::new();
    let foils = board.stackup.copper_names();
    for (k, s) in std::iter::once(&board.stackup)
        .chain(board.stackups.values())
        .enumerate()
    {
        let at = Subject::Stackup(k as u32);
        let mut seen = BTreeSet::new();
        for l in &s.layers {
            if !seen.insert(l.name.as_str()) {
                out.push((
                    at,
                    format!("stackup `{}` has two layers named `{}`", s.name, l.name),
                ));
            } else if l.is_copper() && !foils.contains(&l.name) {
                out.push((
                    at,
                    format!(
                        "stackup `{}` has a foil `{}` that `{}` doesn't list; the first stackup lists every foil: {}",
                        s.name,
                        l.name,
                        board.stackup.name,
                        foils.join(", ")
                    ),
                ));
            }
        }
        for name in s.lamination.iter().flatten() {
            if !s.layers.iter().any(|l| l.name == *name) {
                out.push((
                    at,
                    format!(
                        "stackup `{}` presses `{name}`, which it doesn't have",
                        s.name
                    ),
                ));
            }
        }
    }
    let mut twice = |what: &str, names: Vec<&str>, subject: fn(u32) -> Subject| {
        let mut seen = BTreeSet::new();
        for (k, n) in names.iter().enumerate() {
            if !seen.insert(*n) {
                out.push((subject(k as u32), format!("{what} `{n}` is given twice")));
            }
        }
    };
    let f = &board.flex;
    twice(
        "region",
        board.regions.iter().map(|r| r.name.as_str()).collect(),
        Subject::Region,
    );
    twice(
        "bend",
        f.bends.iter().map(|r| r.name.as_str()).collect(),
        Subject::Bend,
    );
    twice(
        "fold state",
        f.states.iter().map(|r| r.name.as_str()).collect(),
        Subject::State,
    );
    twice(
        "coverlay",
        f.coverlays.iter().map(|r| r.name.as_str()).collect(),
        Subject::Coverlay,
    );
    twice(
        "stiffener or tape",
        f.stiffeners.iter().map(|r| r.name.as_str()).collect(),
        Subject::Stiffener,
    );
    for (k, r) in board.regions.iter().enumerate() {
        if board.stackup_named(&r.stackup).is_none() {
            out.push((
                Subject::Region(k as u32),
                format!(
                    "region `{}` uses stackup `{}`, which the board doesn't have",
                    r.name, r.stackup
                ),
            ));
        }
    }
    for (k, r) in board.regions.iter().enumerate() {
        if r.name == board.stackup.name {
            out.push((
                Subject::Region(k as u32),
                format!(
                    "region `{}` has the name of the first stackup, which rules use for the rest of the board",
                    r.name
                ),
            ));
        }
    }
    let known = |name: &str| f.bends.iter().any(|b| b.name == name);
    if let Some(folding) = &f.folding {
        for name in folding.steps.iter().flat_map(|s| &s.bends) {
            if !known(name) {
                out.push((
                    Subject::Folding,
                    format!("a folding step names bend `{name}`, which the board doesn't have"),
                ));
            }
        }
    }
    for (k, s) in f.states.iter().enumerate() {
        for (name, _) in &s.angles {
            if !known(name) {
                out.push((
                    Subject::State(k as u32),
                    format!(
                        "fold state `{}` sets bend `{name}`, which the board doesn't have",
                        s.name
                    ),
                ));
            }
        }
    }
    out
}

/// Rules that name a region or a bend the board doesn't have, with where each is written.
pub fn rule_faults(board: &Board) -> Vec<(SourceKey, String)> {
    let mut regions: Vec<&str> = board.regions.iter().map(|r| r.name.as_str()).collect();
    regions.push(&board.stackup.name);
    let bends: Vec<&str> = board.flex.bends.iter().map(|b| b.name.as_str()).collect();
    let mut out = Vec::new();
    for rule in &board.rules {
        for (pseudo, name) in rule.places_named() {
            let (what, known) = if pseudo == IN_REGION {
                ("region", &regions)
            } else {
                ("bend", &bends)
            };
            if !known.contains(&name) {
                let known = if known.is_empty() {
                    "none".to_owned()
                } else {
                    known.join(", ")
                };
                out.push((
                    rule.source.clone(),
                    format!(
                        "rule `{}` names {what} `{name}`, which the board doesn't have; it has {known}",
                        rule.id
                    ),
                ));
            }
        }
    }
    out
}
