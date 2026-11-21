//! Monotone search for a decimal run between literal prefix and suffix.

use super::{DecimalRun, Steps, Work};
use crate::builtins::strings::core::classification::is_decimal_digit;
use crate::BuiltinResult;

use super::super::folded::{Boundary, Cursor, Occurrence, Pattern};

pub(super) struct Decimal {
    prefix: Option<Pattern>,
    suffix: Option<Pattern>,
    minimum: u64,
    maximum: Option<u64>,
    scan: Scan,
}

#[derive(Default)]
struct Scan {
    prefixes: Lookahead,
    suffixes: Lookahead,
    last_suffix: Option<Occurrence>,
    digit_end: Boundary,
}

#[derive(Default)]
struct Lookahead {
    cursor: Cursor,
    next: Option<Occurrence>,
}

impl Lookahead {
    async fn peek(
        &mut self,
        pattern: &Pattern,
        subject: &str,
        steps: &mut Steps,
        work: &mut Work<'_>,
    ) -> BuiltinResult<Option<Occurrence>> {
        if self.next.is_none() {
            self.next = pattern
                .next_overlapping(subject, &mut self.cursor, steps, work)
                .await?;
        }
        Ok(self.next)
    }
}

impl Decimal {
    pub(super) async fn prepare(
        run: DecimalRun<'_>,
        ignore_case: bool,
        work: &mut Work<'_>,
    ) -> BuiltinResult<Self> {
        let (prefix, suffix, minimum, maximum) = run.parts();
        Ok(Self {
            prefix: prepare_literal(prefix, ignore_case, work).await?,
            suffix: prepare_literal(suffix, ignore_case, work).await?,
            minimum,
            maximum,
            scan: Scan::default(),
        })
    }

    pub(super) fn reset(&mut self) {
        self.scan = Scan::default();
    }

    pub(super) async fn match_at(
        &mut self,
        subject: &str,
        at: Boundary,
        steps: &mut Steps,
        work: &mut Work<'_>,
    ) -> BuiltinResult<Option<usize>> {
        let start = if let Some(prefix) = &self.prefix {
            loop {
                let Some(occurrence) = self
                    .scan
                    .prefixes
                    .peek(prefix, subject, steps, work)
                    .await?
                else {
                    return Ok(None);
                };
                if occurrence.start > at.scalar {
                    return Ok(None);
                }
                self.scan.prefixes.next = None;
                if occurrence.start == at.scalar {
                    break occurrence.end;
                }
            }
        } else {
            at
        };

        // Candidate starts and literal endpoint lengths are monotone. Every
        // digit below the saved frontier was already verified for this run.
        // A finite maximum moves the frontier by at most the new start delta.
        let upper = &mut self.scan.digit_end;
        if upper.scalar < start.scalar {
            *upper = start;
        }
        while self
            .maximum
            .is_none_or(|limit| digits(start, *upper) < limit)
        {
            let Some(scalar) = subject[upper.byte..].chars().next() else {
                break;
            };
            if !is_decimal_digit(scalar) {
                break;
            }
            steps.step(work).await?;
            upper.advance(scalar);
        }
        let upper = *upper;
        if digits(start, upper) < self.minimum {
            return Ok(None);
        }
        let Some(suffix) = &self.suffix else {
            return Ok(Some(upper.byte - at.byte));
        };

        // Greediness chooses the rightmost viable suffix start. The upper
        // bound never decreases, so each suffix occurrence is consumed once.
        while let Some(occurrence) = self
            .scan
            .suffixes
            .peek(suffix, subject, steps, work)
            .await?
        {
            if occurrence.start > upper.scalar {
                break;
            }
            self.scan.suffixes.next = None;
            self.scan.last_suffix = Some(occurrence);
        }
        Ok(self.scan.last_suffix.and_then(|occurrence| {
            let count = occurrence.start.checked_sub(start.scalar)?;
            ((count as u64) >= self.minimum).then(|| occurrence.end.byte - at.byte)
        }))
    }
}

fn digits(start: Boundary, end: Boundary) -> u64 {
    (end.scalar - start.scalar) as u64
}

async fn prepare_literal(
    text: &str,
    ignore_case: bool,
    work: &mut Work<'_>,
) -> BuiltinResult<Option<Pattern>> {
    if text.is_empty() {
        Ok(None)
    } else {
        Pattern::prepare(text, ignore_case, work).await.map(Some)
    }
}
