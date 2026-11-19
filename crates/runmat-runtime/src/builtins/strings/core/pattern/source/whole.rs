//! Allocation-free whole-name matching over existing Pattern sources.

use super::{DecimalRun, PatternSource};

const CHECKPOINT_BYTES: usize = 4096;

pub(crate) struct FiniteWholePattern<'a>(WholeKind<'a>);

#[derive(Clone, Copy)]
enum WholeKind<'a> {
    Literal(&'a str),
    Decimal(DecimalRun<'a>),
    LiteralAlternatives(&'a str),
}

impl<'a> PatternSource<'a> {
    /// Borrow a source that can be matched without compiling a regex. A raw
    /// regex qualifies only when every arm is a nonempty literal; all other
    /// expressions retain the existing regex engine and its admission rules.
    pub(crate) fn finite_whole<E>(
        self,
        mut checkpoint: impl FnMut() -> Result<(), E>,
    ) -> Result<Option<FiniteWholePattern<'a>>, E> {
        let kind = match self {
            Self::Literal(text) => WholeKind::Literal(text),
            Self::Decimal(run) => WholeKind::Decimal(run),
            Self::Regex(text) => {
                if !is_literal_alternation(text, &mut checkpoint)? {
                    return Ok(None);
                }
                WholeKind::LiteralAlternatives(text)
            }
        };
        Ok(Some(FiniteWholePattern(kind)))
    }
}

impl FiniteWholePattern<'_> {
    pub(crate) fn matches<E>(
        &self,
        text: &str,
        mut checkpoint: impl FnMut() -> Result<(), E>,
    ) -> Result<bool, E> {
        match self.0 {
            WholeKind::Literal(literal) => matches_literal(text, literal, &mut checkpoint),
            WholeKind::Decimal(run) => run.matches_whole(text, checkpoint),
            WholeKind::LiteralAlternatives(source) => {
                let mut start = 0;
                for (index, byte) in source.bytes().enumerate() {
                    if index.is_multiple_of(CHECKPOINT_BYTES) {
                        checkpoint()?;
                    }
                    if byte == b'|' {
                        // A "|" byte cannot be part of a multi-byte character.
                        if matches_literal(text, &source[start..index], &mut checkpoint)? {
                            return Ok(true);
                        }
                        start = index + 1;
                    }
                }
                matches_literal(text, &source[start..], &mut checkpoint)
            }
        }
    }
}

fn is_literal_alternation<E>(
    source: &str,
    checkpoint: &mut impl FnMut() -> Result<(), E>,
) -> Result<bool, E> {
    let mut nonempty_arm = false;
    for chunk in source.as_bytes().chunks(CHECKPOINT_BYTES) {
        checkpoint()?;
        for &byte in chunk {
            match byte {
                b'|' if nonempty_arm => nonempty_arm = false,
                // Reject regex metacharacters other than the arm separator.
                // This also rejects flags, escapes, and empty arms.
                b'|' | b'\\' | b'.' | b'+' | b'*' | b'?' | b'(' | b')' | b'[' | b']' | b'{'
                | b'}' | b'^' | b'$' => return Ok(false),
                _ => nonempty_arm = true,
            }
        }
    }
    Ok(nonempty_arm)
}

fn matches_literal<E>(
    text: &str,
    literal: &str,
    checkpoint: &mut impl FnMut() -> Result<(), E>,
) -> Result<bool, E> {
    checkpoint()?;
    if text.len() != literal.len() {
        return Ok(false);
    }
    for (actual, expected) in text
        .as_bytes()
        .chunks(CHECKPOINT_BYTES)
        .zip(literal.as_bytes().chunks(CHECKPOINT_BYTES))
    {
        checkpoint()?;
        if actual != expected {
            return Ok(false);
        }
    }
    Ok(true)
}
