//! Authored text in rewritten layout statements.
//!
//! The printer writes lengths in millimetres (`0.25 mm`, `[10, 20] mm`) and angles in degrees.
//! When an edit rewrites a statement, [`keep_written`] puts back every value the engineer wrote
//! that still reads the same: `width = 12 mil` stays `12 mil` when only the track's layer
//! changed, and `at = [0.3 in, 20 mm]` keeps its `0.3 in` when only the y moved. A printed list
//! with one trailing unit that keeps a value in another unit is written with a unit on each
//! number (`[10, 20] mm` becomes `[0.3 in, 21 mm]`).
//!
//! [`write_literal`] writes one value as the user typed it (`0.3 in`, `12 mil`), and
//! [`edit_board_written`] runs a board edit that way: Properties keeps a typed literal in
//! another unit as written.
//!
//! Callers check that the edited file reads back as the edited board, so a merge that would
//! change the board is never kept.

use super::read::head;
use super::*;
use crate::syntax::board_edit::{edit_parsed, EditFailure, SourceChange};
use runmat_language::ast::{Item, Statement};
use runmat_language::edit::apply_edits;

/// One step from a statement's value to a value inside it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step<'a> {
    /// A record field (`width`).
    Key(&'a str),
    /// A list element (`at`'s x is `Index(0)`).
    Index(usize),
}

/// `text` read as one layout statement: its value and the offset of `text` in the wrapper the
/// reader saw.
fn statement_value(text: &str) -> Option<(Val, usize)> {
    const OPEN: &str = "layout probe {\n    ";
    let wrapped = format!("{OPEN}{text}\n}}\n");
    let syntax = parse_source(Dialect::CircuitLayout, &wrapped);
    if !syntax.diagnostics.is_empty() {
        return None;
    }
    let statement: Statement = syntax
        .file()
        .items()
        .into_iter()
        .find_map(|item| match item {
            Item::Declaration(d) => d.block().and_then(|b| b.statements().into_iter().next()),
            _ => None,
        })?;
    let value = head(&statement).ok()??.value?;
    Some((value, OPEN.len()))
}

/// Whether the written value `old` reads as the printed value `new`.
fn reads_the_same(old: &Val, new: &Val) -> bool {
    match (&old.v, &new.v) {
        (V::Num(a), V::Num(b)) => a == b || a.parse::<f64>().ok() == b.parse::<f64>().ok(),
        (V::Qty(..), V::Num(_)) => {
            if let (Ok(a), Ok(b)) = (len(old), len(new)) {
                return a == b;
            }
            matches!((angle(old), angle(new)), (Ok(a), Ok(b)) if (a - b).abs() <= 1e-9 * b.abs().max(1.0))
        }
        (V::Qty(a, u), V::Qty(b, w)) => {
            if a == b && u == w {
                return true;
            }
            if let (Ok(a), Ok(b)) = (len(old), len(new)) {
                return a == b;
            }
            matches!((angle(old), angle(new)), (Ok(a), Ok(b)) if (a - b).abs() <= 1e-9 * b.abs().max(1.0))
        }
        _ => false,
    }
}

/// The text of `v` as written in `text`, its unit included: a number of a list with one
/// trailing unit (`20` in `[10, 20] mm`) takes that unit.
fn written_with_unit(v: &Val, text: &str, at: usize) -> Option<String> {
    let span = trim_span(text, shift(v.span, at));
    let written = text.get(span.start..span.end)?;
    Some(match &v.v {
        V::Qty(_, unit) if written.parse::<f64>().is_ok() => format!("{written} {unit}"),
        _ => written.to_owned(),
    })
}

/// Whether the list `v` is written with one trailing unit (`[10, 20] mm`).
fn trailing_unit(v: &Val, text: &str, at: usize) -> bool {
    let span = trim_span(text, shift(v.span, at));
    text.get(span.start..span.end)
        .is_some_and(|t| t.starts_with('[') && !t.ends_with(']'))
}

/// `v` written with a unit on each number, taking the replacements in `kept` by span.
fn per_number(v: &Val, text: &str, at: usize, kept: &[(Span, String)]) -> Option<String> {
    match &v.v {
        V::Qty(t, u) => {
            let span = trim_span(text, shift(v.span, at));
            Some(
                kept.iter()
                    .find(|(s, _)| *s == span)
                    .map(|(_, w)| w.clone())
                    .unwrap_or_else(|| format!("{t} {u}")),
            )
        }
        V::List(items) => {
            let parts = items
                .iter()
                .map(|item| per_number(item, text, at, kept))
                .collect::<Option<Vec<_>>>()?;
            Some(format!("[{}]", parts.join(", ")))
        }
        _ => None,
    }
}

/// The replacements (span in the new text → written text) that keep `old`'s values in `new`.
fn kept(old: (&Val, &str, usize), new: (&Val, &str, usize), out: &mut Vec<(Span, String)>) {
    let ((o, old_text, old_at), (n, new_text, new_at)) = (old, new);
    match (&o.v, &n.v) {
        (V::Rec(olds), V::Rec(news)) => {
            for (key, nv) in news {
                if let Some((_, ov)) = olds.iter().find(|(k, _)| k == key) {
                    kept((ov, old_text, old_at), (nv, new_text, new_at), out);
                }
            }
        }
        (V::List(olds), V::List(news)) if olds.len() == news.len() => {
            let mut inner = Vec::new();
            for (ov, nv) in olds.iter().zip(news) {
                kept((ov, old_text, old_at), (nv, new_text, new_at), &mut inner);
            }
            inner.retain(|(span, with)| new_text.get(span.start..span.end) != Some(with.as_str()));
            // A kept value in its own unit can't sit in a list of one trailing unit.
            let own_unit = inner.iter().any(|(_, with)| with.parse::<f64>().is_err());
            if own_unit && trailing_unit(n, new_text, new_at) {
                if let Some(text) = per_number(n, new_text, new_at, &inner) {
                    out.push((trim_span(new_text, shift(n.span, new_at)), text));
                    return;
                }
            }
            out.extend(inner);
        }
        (V::Num(_) | V::Qty(..), V::Num(_) | V::Qty(..)) if reads_the_same(o, n) => {
            let to = trim_span(new_text, shift(n.span, new_at));
            let Some(mut written) = written_with_unit(o, old_text, old_at) else {
                return;
            };
            // A number of a printed list with one trailing unit stays bare in that unit.
            if let (Some(printed), V::Qty(_, unit)) = (new_text.get(to.start..to.end), &n.v) {
                if printed.parse::<f64>().is_ok() {
                    if let Some(bare) = written.strip_suffix(&format!(" {unit}")) {
                        written = bare.to_owned();
                    }
                }
            }
            out.push((to, written));
        }
        _ => {}
    }
}

fn shift(span: Span, by: usize) -> Span {
    Span {
        start: span.start.saturating_sub(by),
        end: span.end.saturating_sub(by),
    }
}

/// `text` with each span replaced; spans don't overlap.
fn replaced(text: &str, mut spans: Vec<(Span, String)>) -> Option<String> {
    spans.sort_by_key(|(s, _)| s.start);
    let mut out = String::with_capacity(text.len());
    let mut at = 0;
    for (span, with) in spans {
        if span.start < at || span.end > text.len() {
            return None;
        }
        out.push_str(text.get(at..span.start)?);
        out.push_str(&with);
        at = span.end;
    }
    out.push_str(text.get(at..)?);
    Some(out)
}

/// `printed`, the printer's text for a statement whose source text was `written`, with every
/// value that reads the same as the written one kept as written. `printed` unchanged when
/// either text doesn't read as one statement.
pub fn keep_written(written: &str, printed: &str) -> String {
    let (Some((old, old_at)), Some((new, new_at))) =
        (statement_value(written), statement_value(printed))
    else {
        return printed.to_owned();
    };
    let mut spans = Vec::new();
    // Spans are in the wrappers' coordinates; `kept` shifts them back into each text.
    kept((&old, written, old_at), (&new, printed, new_at), &mut spans);
    spans.retain(|(span, with)| printed.get(span.start..span.end) != Some(with.as_str()));
    if spans.is_empty() {
        return printed.to_owned();
    }
    replaced(printed, spans).unwrap_or_else(|| printed.to_owned())
}

/// The statement `text` with the value at `at` written as `literal`, or `None` when the
/// statement has no value there.
pub fn write_literal(text: &str, at: &[Step], literal: &str) -> Option<String> {
    let (value, offset) = statement_value(text)?;
    let mut v = &value;
    for step in at {
        v = match (step, &v.v) {
            (Step::Key(key), V::Rec(entries)) => &entries.iter().find(|(k, _)| k == key)?.1,
            (Step::Index(i), V::List(items)) => items.get(*i)?,
            _ => return None,
        };
    }
    if !matches!(v.v, V::Num(_) | V::Qty(..)) {
        return None;
    }
    let span = trim_span(text, shift(v.span, offset));
    // A number of a list with one trailing unit: the list takes a unit on each number.
    if let [parent_path @ .., Step::Index(_)] = at {
        let mut parent = &value;
        for step in parent_path {
            parent = match (step, &parent.v) {
                (Step::Key(key), V::Rec(entries)) => &entries.iter().find(|(k, _)| k == key)?.1,
                (Step::Index(i), V::List(items)) => items.get(*i)?,
                _ => return None,
            };
        }
        // A literal in the list's own unit is written bare: `30 mm` in `[97, 24] mm`.
        if let (V::Qty(_, unit), Some(number)) = (&v.v, literal.split_once(' ')) {
            if number.1 == unit
                && number.0.parse::<f64>().is_ok()
                && trailing_unit(parent, text, offset)
            {
                return replaced(text, vec![(span, number.0.to_owned())]);
            }
        }
        if trailing_unit(parent, text, offset) && literal.parse::<f64>().is_err() {
            let whole = per_number(parent, text, offset, &[(span, literal.to_owned())])?;
            return replaced(
                text,
                vec![(trim_span(text, shift(parent.span, offset)), whole)],
            );
        }
    }
    replaced(text, vec![(span, literal.to_owned())])
}

/// A value written as the user typed it: the item, where in its statement, and the text.
#[derive(Clone, Copy, Debug)]
pub struct Written<'a> {
    pub item: ItemId,
    pub at: &'a [Step<'a>],
    pub text: &'a str,
}

/// [`edit_parsed`](crate::syntax::board_edit::edit_parsed) on `source`, then `written`'s value
/// written as typed in the item's rewritten statement. The typed text is kept only when the
/// file still reads as the edited board; otherwise the printed value stands.
pub fn edit_board_written<T>(
    path: &str,
    source: &str,
    parsed: &ParsedBoard,
    written: Option<Written<'_>>,
    edit: impl FnOnce(&mut Board) -> Result<T, String>,
) -> Result<(SourceChange, T), EditFailure> {
    let (change, out) = edit_parsed(path, source, parsed, edit)?;
    let Some(written) = written.filter(|_| !change.reprinted) else {
        return Ok((change, out));
    };
    let Some(span) = parsed
        .statements
        .iter()
        .find(|s| s.item == Some(written.item))
        .map(|s| s.span)
    else {
        return Ok((change, out));
    };
    let mut edits = change.edits.clone();
    let Some(edit) = edits.iter_mut().find(|e| e.span == span) else {
        return Ok((change, out));
    };
    let Some(text) = write_literal(&edit.text, written.at, written.text) else {
        return Ok((change, out));
    };
    edit.text = text;
    let Ok(typed) = apply_edits(source, &edits) else {
        return Ok((change, out));
    };
    let board = |text: &str| parse_board(path, text).board.map(|b| canonical(&b));
    if board(&typed).is_some() && board(&typed) == board(&change.source) {
        return Ok((
            SourceChange {
                edits,
                source: typed,
                reprinted: false,
            },
            out,
        ));
    }
    Ok((change, out))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_rewritten_statement_keeps_the_values_that_did_not_change() {
        let written =
            "track GND = { layer = F.Cu, width = 12 mil, from = [0.1 in, 20 mm], to = [30, 20] mm }";
        let printed =
            "track GND = { layer = B.Cu, width = 0.3048 mm, from = [2.54, 20] mm, to = [31, 20] mm }";
        assert_eq!(
            keep_written(written, printed),
            "track GND = { layer = B.Cu, width = 12 mil, from = [0.1 in, 20 mm], to = [31, 20] mm }"
        );
    }

    #[test]
    fn a_list_in_another_trailing_unit_keeps_each_number_with_its_unit() {
        let written = "via GND = { at = [0.2, 0.3] in, size = 0.6 mm, drill = 0.3 mm }";
        let printed = "via GND = { at = [5.08, 8] mm, size = 0.6 mm, drill = 0.3 mm }";
        assert_eq!(
            keep_written(written, printed),
            "via GND = { at = [0.2 in, 8 mm], size = 0.6 mm, drill = 0.3 mm }"
        );
    }

    #[test]
    fn a_changed_value_takes_the_printed_text() {
        let written =
            "track GND = { layer = F.Cu, width = 12 mil, from = [0, 0] mm, to = [1, 0] mm }";
        let printed =
            "track GND = { layer = F.Cu, width = 0.5 mm, from = [0, 0] mm, to = [1, 0] mm }";
        assert_eq!(keep_written(written, printed), printed);
    }

    #[test]
    fn angles_in_another_unit_are_kept() {
        let written =
            "footprint R1 = { package = R0402, at = [1, 2] mm, rotation = 1.5707963267948966 rad }";
        let printed = "footprint R1 = { package = R0402, at = [1, 3] mm, rotation = 90 deg }";
        assert!(keep_written(written, printed).ends_with("rotation = 1.5707963267948966 rad }"));
    }

    #[test]
    fn a_literal_is_written_where_the_step_points() {
        let text = "via GND = { at = [5, 5] mm, size = 0.6 mm, drill = 0.3048 mm }";
        assert_eq!(
            write_literal(text, &[Step::Key("drill")], "12 mil").as_deref(),
            Some("via GND = { at = [5, 5] mm, size = 0.6 mm, drill = 12 mil }")
        );
        assert_eq!(
            write_literal(text, &[Step::Key("at"), Step::Index(1)], "0.2 in").as_deref(),
            Some("via GND = { at = [5 mm, 0.2 in], size = 0.6 mm, drill = 0.3048 mm }")
        );
        assert_eq!(write_literal(text, &[Step::Key("width")], "1 mm"), None);
    }
}
