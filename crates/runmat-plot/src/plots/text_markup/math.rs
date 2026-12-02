//! Stacked LaTeX math: fractions and roots as a tree of styled runs.
//!
//! The LaTeX rewriter marks each `\frac` and `\sqrt` with private-use
//! characters around its parts. After the TeX parser has styled the runs,
//! [`MathLayout::from_runs`] turns the marks into [`MathNode`]s, so every
//! part keeps the italics, symbols, colors and scripts the TeX parser gave it.

use super::{MarkupRun, MarkupStyle};

pub(super) const FRACTION_OPEN: char = '\u{e000}';
pub(super) const FRACTION_BAR: char = '\u{e001}';
pub(super) const FRACTION_CLOSE: char = '\u{e002}';
pub(super) const ROOT_OPEN: char = '\u{e003}';
pub(super) const ROOT_RADICAND: char = '\u{e004}';
pub(super) const ROOT_CLOSE: char = '\u{e005}';

pub(super) fn is_mark(ch: char) -> bool {
    ('\u{e000}'..='\u{e005}').contains(&ch)
}

/// One item of a math line.
#[derive(Clone, Debug, PartialEq)]
pub enum MathNode {
    /// Text set in one line, with scripts raised and lowered.
    Run(MarkupRun),
    /// `\frac{numerator}{denominator}`: the numerator stacked over the
    /// denominator with a bar between. `style` is the style at the
    /// fraction, whose script level and color the bar takes.
    Fraction {
        numerator: Vec<MathNode>,
        denominator: Vec<MathNode>,
        style: MarkupStyle,
    },
    /// `\sqrt[index]{radicand}`: a radical sign over the radicand, with
    /// the optional index in its notch.
    Root {
        index: Vec<MathNode>,
        radicand: Vec<MathNode>,
        style: MarkupStyle,
    },
}

/// Lines of math and text, top to bottom.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MathLayout {
    pub lines: Vec<Vec<MathNode>>,
}

enum Token {
    Text(MarkupRun),
    Mark(char, MarkupStyle),
}

impl MathLayout {
    /// Build the tree from runs whose text holds the structure marks.
    pub(super) fn from_runs(runs: &[MarkupRun]) -> Self {
        let mut tokens = Vec::new();
        for run in runs {
            let mut text = String::new();
            for ch in run.text.chars() {
                if is_mark(ch) {
                    if !text.is_empty() {
                        tokens.push(Token::Text(MarkupRun {
                            text: std::mem::take(&mut text),
                            style: run.style.clone(),
                        }));
                    }
                    tokens.push(Token::Mark(ch, run.style.clone()));
                } else {
                    text.push(ch);
                }
            }
            if !text.is_empty() {
                tokens.push(Token::Text(MarkupRun {
                    text,
                    style: run.style.clone(),
                }));
            }
        }
        let mut at = 0;
        let mut nodes = Vec::new();
        // A stray closing mark (never written by the rewriter) is skipped.
        while at < tokens.len() {
            nodes.extend(sequence(&tokens, &mut at));
            at += 1;
        }
        Self {
            lines: split_lines(nodes),
        }
    }

    /// The marks' linear reading, for hosts without the stacked layout.
    pub fn plain_text(&self) -> String {
        fn nodes_text(nodes: &[MathNode], out: &mut String) {
            for node in nodes {
                match node {
                    MathNode::Run(run) => out.push_str(&run.text),
                    MathNode::Fraction {
                        numerator,
                        denominator,
                        ..
                    } => {
                        nodes_text(numerator, out);
                        out.push('/');
                        nodes_text(denominator, out);
                    }
                    MathNode::Root {
                        index, radicand, ..
                    } => {
                        nodes_text(index, out);
                        out.push('√');
                        nodes_text(radicand, out);
                    }
                }
            }
        }
        let mut out = String::new();
        for (line, nodes) in self.lines.iter().enumerate() {
            if line > 0 {
                out.push('\n');
            }
            nodes_text(nodes, &mut out);
        }
        out
    }
}

/// Nodes up to the next closing or separating mark (left at `at`).
fn sequence(tokens: &[Token], at: &mut usize) -> Vec<MathNode> {
    let mut nodes = Vec::new();
    while let Some(token) = tokens.get(*at) {
        match token {
            Token::Text(run) => {
                nodes.push(MathNode::Run(run.clone()));
                *at += 1;
            }
            Token::Mark(FRACTION_OPEN, style) => {
                *at += 1;
                let numerator = sequence(tokens, at);
                if matches!(tokens.get(*at), Some(Token::Mark(FRACTION_BAR, _))) {
                    *at += 1;
                }
                let denominator = sequence(tokens, at);
                if matches!(tokens.get(*at), Some(Token::Mark(FRACTION_CLOSE, _))) {
                    *at += 1;
                }
                nodes.push(MathNode::Fraction {
                    numerator,
                    denominator,
                    style: style.clone(),
                });
            }
            Token::Mark(ROOT_OPEN, style) => {
                *at += 1;
                let index = sequence(tokens, at);
                if matches!(tokens.get(*at), Some(Token::Mark(ROOT_RADICAND, _))) {
                    *at += 1;
                }
                let radicand = sequence(tokens, at);
                if matches!(tokens.get(*at), Some(Token::Mark(ROOT_CLOSE, _))) {
                    *at += 1;
                }
                nodes.push(MathNode::Root {
                    index,
                    radicand,
                    style: style.clone(),
                });
            }
            Token::Mark(..) => return nodes,
        }
    }
    nodes
}

/// Split the top level at line breaks inside runs.
fn split_lines(nodes: Vec<MathNode>) -> Vec<Vec<MathNode>> {
    let mut lines = vec![Vec::new()];
    for node in nodes {
        match node {
            MathNode::Run(run) if run.text.contains('\n') => {
                for (index, part) in run.text.split('\n').enumerate() {
                    if index > 0 {
                        lines.push(Vec::new());
                    }
                    if !part.is_empty() {
                        lines
                            .last_mut()
                            .expect("one line")
                            .push(MathNode::Run(MarkupRun {
                                text: part.to_owned(),
                                style: run.style.clone(),
                            }));
                    }
                }
            }
            node => lines.last_mut().expect("one line").push(node),
        }
    }
    lines
}
