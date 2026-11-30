//! Comments through printing: [`keep_comments`] carries the comments and blank-line grouping of
//! a design source onto a printed form of the same design.
//!
//! The document printers write a model, which holds no comments. A formatter or a structured
//! edit that reprints a file passes the old source and the printed text here, and gets the
//! printed text back with:
//!
//! - each comment line (`//` or `///`) above the line it was written above, at that line's
//!   indentation;
//! - each trailing comment at the end of its line;
//! - a blank line before each line that had one, except first in a block;
//! - comments before a closing `}` before that `}`.
//!
//! Lines are matched by where they are (the heads of the blocks, records and lists around them)
//! and what they say: first by their whole code, then by their head (`width = 0.25`), then by
//! their short head (`width =`), each in source order. The comments of a line that the printed
//! text no longer has move to the next line that it does have, or to the end of the file, so no
//! comment is lost.

use crate::lexical::{tokenize_design, FeaTokenKind, FeaTriviaKind};
use std::collections::{BTreeMap, VecDeque};

/// One thing written between two code lines.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Item {
    Blank,
    Comment(String),
}

/// One line of a source.
#[derive(Debug, Clone, Default)]
struct Line {
    /// The line as written, without its trailing comment or end-of-line spaces.
    text: String,
    /// Its code tokens' texts joined by one space; empty for a blank or comment-only line.
    code: String,
    /// The code up to the token after its first `=` (or the whole code when shorter).
    head: String,
    /// The code up to its first `=`, `{`, `[` or `(`, at most three tokens.
    short: String,
    /// A comment after the code.
    trailing: Option<String>,
    /// The comments on a line with no code.
    comments: Vec<String>,
    /// The short heads of the blocks, records and lists open at the line's start.
    path: String,
    /// How many blocks, records and lists are open at the line's start.
    depth: usize,
    /// Whether the line's code starts with `}`, `]` or `)`.
    closes: bool,
}

impl Line {
    fn is_code(&self) -> bool {
        !self.code.is_empty()
    }
}

fn lines_of(source: &str) -> Vec<Line> {
    let stream = tokenize_design(source);
    let mut lines = Vec::new();
    let mut line = Line::default();
    let mut tokens: Vec<(FeaTokenKind, String)> = Vec::new();
    let mut line_start = 0usize;
    let mut code_end: Option<usize> = None;
    let mut stack: Vec<String> = Vec::new();
    let mut opened_here = 0usize;
    let finish = |line: &mut Line,
                  tokens: &mut Vec<(FeaTokenKind, String)>,
                  start: usize,
                  end: usize,
                  code_end: Option<usize>,
                  lines: &mut Vec<Line>| {
        let raw = &source[start..end.min(source.len())];
        let kept = match code_end {
            Some(code_end) => &source[start..code_end],
            None => raw,
        };
        line.text = if line.trailing.is_some() || code_end.is_some() {
            kept.trim_end().to_string()
        } else {
            raw.trim_end().to_string()
        };
        let texts: Vec<&str> = tokens.iter().map(|(_, t)| t.as_str()).collect();
        line.code = texts.join(" ");
        let eq = tokens.iter().position(|(k, _)| *k == FeaTokenKind::Equal);
        line.head = match eq {
            Some(at) => texts[..(at + 2).min(texts.len())].join(" "),
            None => line.code.clone(),
        };
        let stop = tokens
            .iter()
            .position(|(k, _)| {
                matches!(
                    k,
                    FeaTokenKind::Equal
                        | FeaTokenKind::LeftBrace
                        | FeaTokenKind::LeftBracket
                        | FeaTokenKind::LeftParen
                )
            })
            .map_or(texts.len(), |at| at + 1)
            .min(3);
        line.short = texts[..stop.min(texts.len())].join(" ");
        line.closes = matches!(
            tokens.first().map(|(k, _)| *k),
            Some(FeaTokenKind::RightBrace | FeaTokenKind::RightBracket | FeaTokenKind::RightParen)
        );
        lines.push(std::mem::take(line));
        tokens.clear();
    };
    line.path = String::new();
    for token in &stream.tokens {
        let text = &source[token.span.start..token.span.end];
        match token.kind {
            FeaTokenKind::Trivia(FeaTriviaKind::Newline) => {
                finish(
                    &mut line,
                    &mut tokens,
                    line_start,
                    token.span.start,
                    code_end,
                    &mut lines,
                );
                line_start = token.span.end;
                code_end = None;
                opened_here = 0;
                line.path = stack.join("\u{1}");
                line.depth = stack.len();
            }
            FeaTokenKind::Trivia(FeaTriviaKind::Whitespace) => {}
            FeaTokenKind::Trivia(FeaTriviaKind::Comment) => {
                if tokens.is_empty() {
                    line.comments.push(text.trim_end().to_string());
                } else {
                    line.trailing = Some(text.trim_end().to_string());
                    code_end.get_or_insert(token.span.start);
                }
            }
            FeaTokenKind::EndOfFile => {}
            kind => {
                tokens.push((kind, text.to_string()));
                match kind {
                    FeaTokenKind::LeftBrace
                    | FeaTokenKind::LeftBracket
                    | FeaTokenKind::LeftParen => {
                        let texts: Vec<&str> = tokens.iter().map(|(_, t)| t.as_str()).collect();
                        let first = texts.len().min(3);
                        stack.push(format!("{}#{opened_here}", texts[..first].join(" ")));
                        opened_here += 1;
                    }
                    FeaTokenKind::RightBrace
                    | FeaTokenKind::RightBracket
                    | FeaTokenKind::RightParen => {
                        stack.pop();
                    }
                    _ => {}
                }
            }
        }
    }
    if line_start < source.len() || !tokens.is_empty() || !line.comments.is_empty() {
        finish(
            &mut line,
            &mut tokens,
            line_start,
            source.len(),
            code_end,
            &mut lines,
        );
    }
    lines
}

/// Appends to `order` the lines `lo..hi` of `lines`, whose statements open at `depth`, with each
/// block's statements in the order their source lines came (`source_line`). A statement the
/// source didn't have keeps its place after the statement printed before it. A list's items keep
/// their order unless the source wrote them in another.
fn source_order(
    lines: &[Line],
    source_line: &[Option<usize>],
    lo: usize,
    hi: usize,
    depth: usize,
    order: &mut Vec<usize>,
) {
    // Each statement: its first line, its last line (exclusive) and where its source came.
    let mut statements: Vec<(usize, usize, usize)> = Vec::new();
    let mut close = Vec::new();
    let mut previous = 0usize;
    let mut i = lo;
    while i < hi {
        let line = &lines[i];
        let blank = !line.is_code() && line.comments.is_empty();
        if blank {
            i += 1;
            continue;
        }
        if line.depth <= depth && line.closes {
            close.extend(i..hi);
            break;
        }
        let mut end = i + 1;
        while end < hi && lines[end].depth > depth {
            end += 1;
        }
        let key = source_line[i].unwrap_or(previous);
        previous = key;
        statements.push((i, end, key));
        i = end;
    }
    statements.sort_by_key(|&(_, _, key)| key);
    for (start, end, _) in statements {
        order.push(start);
        source_order(lines, source_line, start + 1, end, depth + 1, order);
    }
    order.extend(close);
}

fn indentation(text: &str) -> &str {
    &text[..text.len() - text.trim_start().len()]
}

/// `printed` with the comments and blank-line grouping of `source` (an earlier text of the same
/// design) carried onto it. See the module documentation.
pub fn keep_comments(source: &str, printed: &str) -> String {
    let old = lines_of(source);
    let new = lines_of(printed);

    // What each old code line carries: the items above it and its trailing comment.
    let mut carried: Vec<(usize, Vec<Item>, Option<String>)> = Vec::new();
    let mut pending: Vec<Item> = Vec::new();
    for (index, line) in old.iter().enumerate() {
        if line.is_code() {
            carried.push((index, std::mem::take(&mut pending), line.trailing.clone()));
        } else if line.comments.is_empty() {
            if pending.last() != Some(&Item::Blank) {
                pending.push(Item::Blank);
            }
        } else {
            pending.extend(line.comments.iter().cloned().map(Item::Comment));
        }
    }
    let tail = pending;

    // Old code lines to new lines, in three passes.
    let mut matched: BTreeMap<usize, usize> = BTreeMap::new();
    let mut taken = vec![false; new.len()];
    type Key = fn(&Line) -> &str;
    let keys: [Key; 3] = [|l| &l.code, |l| &l.head, |l| &l.short];
    for key in keys {
        let mut queues: BTreeMap<(String, String), VecDeque<usize>> = BTreeMap::new();
        for (index, line) in old.iter().enumerate() {
            if line.is_code() && !matched.contains_key(&index) {
                queues
                    .entry((line.path.clone(), key(line).to_string()))
                    .or_default()
                    .push_back(index);
            }
        }
        for (at, line) in new.iter().enumerate() {
            if !line.is_code() || taken[at] {
                continue;
            }
            if let Some(queue) = queues.get_mut(&(line.path.clone(), key(line).to_string())) {
                if let Some(index) = queue.pop_front() {
                    matched.insert(index, at);
                    taken[at] = true;
                }
            }
        }
    }

    // The items each new line gets, in old order; an unmatched line's comments move on.
    let mut before: BTreeMap<usize, Vec<Item>> = BTreeMap::new();
    let mut trailing: BTreeMap<usize, String> = BTreeMap::new();
    let mut moving: Vec<Item> = Vec::new();
    for (index, items, trail) in carried {
        match matched.get(&index) {
            Some(&at) => {
                let mut items: Vec<Item> = moving.drain(..).chain(items).collect();
                // Comments that moved here from another line keep a blank line from this one's.
                items.dedup_by(|a, b| *a == Item::Blank && *b == Item::Blank);
                before.insert(at, items);
                if let Some(trail) = trail {
                    trailing.insert(at, trail);
                }
            }
            None => {
                moving.extend(
                    items
                        .into_iter()
                        .filter(|item| matches!(item, Item::Comment(_))),
                );
                moving.extend(trail.map(Item::Comment));
            }
        }
    }
    let tail: Vec<Item> = moving.into_iter().chain(tail).collect();

    // The printed lines in the source's order, block by block.
    let mut source_line: Vec<Option<usize>> = vec![None; new.len()];
    for (&index, &at) in &matched {
        source_line[at] = Some(index);
    }
    let mut order = Vec::with_capacity(new.len());
    source_order(&new, &source_line, 0, new.len(), 0, &mut order);

    let mut out: Vec<String> = Vec::new();
    let opens_block = |out: &Vec<String>| {
        out.last().is_none_or(|last: &String| {
            let t = last.trim_end();
            t.is_empty() || t.ends_with('{') || t.ends_with('[') || t.ends_with('(')
        })
    };
    for at in order {
        let line = &new[at];
        if !line.is_code() {
            // The printer's own blank lines give way to the source's grouping.
            if !line.comments.is_empty() {
                out.push(line.text.clone());
            }
            continue;
        }
        let indent = if line.closes {
            format!("{}{}", indentation(&line.text), crate::json::INDENT)
        } else {
            indentation(&line.text).to_string()
        };
        for item in before.remove(&at).unwrap_or_default() {
            match item {
                Item::Blank => {
                    if !opens_block(&out) && !line.closes {
                        out.push(String::new());
                    }
                }
                Item::Comment(text) => out.push(format!("{indent}{text}")),
            }
        }
        // A blank line written right before a closing `}` is dropped.
        if line.closes {
            while out.last().is_some_and(String::is_empty) {
                out.pop();
            }
        }
        match trailing.remove(&at) {
            Some(comment) => out.push(format!("{} {comment}", line.text)),
            None => out.push(line.text.clone()),
        }
    }
    while out.last().is_some_and(String::is_empty) {
        out.pop();
    }
    if !tail.is_empty() {
        for item in tail {
            match item {
                Item::Blank => {
                    if out.last().is_some_and(|l| !l.is_empty()) {
                        out.push(String::new());
                    }
                }
                Item::Comment(text) => out.push(text),
            }
        }
        while out.last().is_some_and(String::is_empty) {
            out.pop();
        }
    }
    let mut text = out.join("\n");
    if printed.ends_with('\n') || source.ends_with('\n') {
        text.push('\n');
    }
    text
}

/// The comment texts of a design source, in order: a formatter checks that its output keeps
/// every one.
pub fn comment_texts(source: &str) -> Vec<String> {
    let stream = tokenize_design(source);
    stream
        .tokens
        .iter()
        .filter(|t| t.kind == FeaTokenKind::Trivia(FeaTriviaKind::Comment))
        .map(|t| source[t.span.start..t.span.end].trim_end().to_string())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const SOURCE: &str = "// A bracket.\n\nimport { arm } from \"./arm.part\"\n\n/// The base plate.\npart bracket {\n    /// Width of the plate.\n    input width : length = 80mm // nominal\n\n    // Holes.\n    feature body = extrude(profile = sketch.s1, distance = 10 mm)\n    // end of the part\n}\n// trailing note\n";

    const PRINTED: &str = "import { arm } from \"./arm.part\"\n\npart bracket {\n    input width : length = 80 mm\n    feature body = extrude(profile = sketch.s1, distance = 10 mm)\n}\n";

    #[test]
    fn comments_and_blank_lines_follow_their_lines() {
        let kept = keep_comments(SOURCE, PRINTED);
        assert_eq!(
            kept,
            "// A bracket.\n\nimport { arm } from \"./arm.part\"\n\n/// The base plate.\npart bracket {\n    /// Width of the plate.\n    input width : length = 80 mm // nominal\n\n    // Holes.\n    feature body = extrude(profile = sketch.s1, distance = 10 mm)\n    // end of the part\n}\n// trailing note\n"
        );
        assert_eq!(comment_texts(&kept), comment_texts(SOURCE));
        // Twice gives the same text.
        assert_eq!(keep_comments(&kept, PRINTED), kept);
    }

    #[test]
    fn a_removed_line_hands_its_comments_to_the_next_line() {
        let source = "part p {\n    // about a\n    input a : length = 1 mm\n    input b : length = 2 mm\n}\n";
        let printed = "part p {\n    input b : length = 2 mm\n}\n";
        assert_eq!(
            keep_comments(source, printed),
            "part p {\n    // about a\n    input b : length = 2 mm\n}\n"
        );
    }

    #[test]
    fn a_changed_value_keeps_its_comment_and_a_reflowed_record_its_trailing_comment() {
        let source = "part p {\n    // the width\n    input w : length = 1 mm\n    output o = { body = feature.b.body, part_number = \"X\" } // out\n}\n";
        let printed = "part p {\n    input w : length = 2 mm\n    output o = {\n        body = feature.b.body\n        part_number = \"X\"\n    }\n}\n";
        assert_eq!(
            keep_comments(source, printed),
            "part p {\n    // the width\n    input w : length = 2 mm\n    output o = { // out\n        body = feature.b.body\n        part_number = \"X\"\n    }\n}\n"
        );
    }

    #[test]
    fn statements_keep_the_source_order_and_grouping() {
        let source = "circuit c {\n    net_class power = { track_width = \"1 mm\" }\n    // gates\n    net_class gate = { track_width = \"0.25 mm\" }\n\n    sheet main {\n        net B = {}\n        net A = {}\n    }\n}\n";
        let printed = "circuit c {\n    net_class gate = { track_width = \"0.25 mm\" }\n    net_class power = { track_width = \"1 mm\" }\n    sheet main {\n        net A = {}\n        net B = {}\n        net C = {}\n    }\n}\n";
        assert_eq!(
            keep_comments(source, printed),
            "circuit c {\n    net_class power = { track_width = \"1 mm\" }\n    // gates\n    net_class gate = { track_width = \"0.25 mm\" }\n\n    sheet main {\n        net B = {}\n        net C = {}\n        net A = {}\n    }\n}\n"
        );
    }

    #[test]
    fn no_comments_leaves_the_printed_text() {
        let printed = "part p {\n    input w : length = 2 mm\n}\n";
        assert_eq!(
            keep_comments("part p {\n    input w : length = 1 mm\n}\n", printed),
            printed
        );
    }
}
