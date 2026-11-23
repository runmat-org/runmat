//! Allocation-free whole-name matching over existing Pattern sources.

use super::{DecimalRun, PatternSource};
use crate::builtins::strings::common::admitted_regex::{AdmittedRegex, RegexAdmission};
use crate::builtins::strings::core::classification::is_decimal_digit;
use crate::context::host_allocation::{
    host_allocation_runtime_error, HostAllocationPolicy, HostAllocationReceipt,
};
use crate::context::RuntimeContext;
use crate::execution::CpuCooperationBudget;
use crate::BuiltinResult;
use std::ops::ControlFlow::{self, Break, Continue};

const MAX_BYTE_CHUNK: usize = 4096;
const MAX_SCALAR_CHUNK: usize = 256;

/// Borrow the transform's original CPU budget and authority. Matching can span
/// a host turn even if the table contains just one variable.
pub(crate) struct WholePatternWork<'a, Check> {
    runtime: Option<&'a RuntimeContext>,
    budget: Option<&'a mut CpuCooperationBudget>,
    check: Check,
}

impl<'a, Check: Fn() -> BuiltinResult<()>> WholePatternWork<'a, Check> {
    pub(crate) fn new(
        runtime: Option<&'a RuntimeContext>,
        budget: Option<&'a mut CpuCooperationBudget>,
        check: Check,
    ) -> Self {
        Self {
            runtime,
            budget,
            check,
        }
    }

    async fn checkpoint(&mut self, completed: usize) -> BuiltinResult<()> {
        (self.check)()?;
        if let Some(budget) = &mut self.budget {
            budget
                .checkpoint(completed as u64)
                .await
                .map_err(|cause| cause.into_runtime_error_in_context(self.runtime))?;
            (self.check)()?;
        }
        Ok(())
    }

    async fn scan<I: Iterator, T>(
        &mut self,
        mut items: I,
        max_chunk: usize,
        mut visit: impl FnMut(I::Item) -> ControlFlow<T>,
    ) -> BuiltinResult<Option<T>> {
        self.checkpoint(0).await?;
        loop {
            let limit = self
                .budget
                .as_deref()
                .and_then(CpuCooperationBudget::remaining_until_turn)
                .map_or(max_chunk, |left| left.get().min(max_chunk as u64) as usize);
            for completed in 0..limit {
                let Some(item) = items.next() else {
                    self.checkpoint(completed).await?;
                    return Ok(None);
                };
                if let Break(outcome) = visit(item) {
                    self.checkpoint(completed + 1).await?;
                    return Ok(Some(outcome));
                }
            }
            self.checkpoint(limit).await?;
        }
    }
}

pub(crate) struct FiniteWholePattern<'a>(WholeKind<'a>);

pub(crate) struct WholePattern<'a>(WholeMatcher<'a>);

enum WholeMatcher<'a> {
    Borrowed(FiniteWholePattern<'a>),
    Compiled(Box<AdmittedRegex>),
}

enum WholeKind<'a> {
    Literal(&'a str),
    Decimal(DecimalRun<'a>),
    LiteralAlternatives(&'a str),
    Wildcard(WildcardRun<'a>, bool),
}

impl<'a> PatternSource<'a> {
    /// Match borrowed finite forms without compiling. Other expressions go
    /// through the shared regex owner; in a finite workspace the caller's
    /// session funds the compiled automata for the matcher's lifetime.
    pub(crate) async fn whole(
        self,
        caller: &'static str,
        work: &mut WholePatternWork<'_, impl Fn() -> BuiltinResult<()>>,
    ) -> BuiltinResult<WholePattern<'a>> {
        if let Some(pattern) = self.finite_whole(work).await? {
            return Ok(WholePattern(WholeMatcher::Borrowed(pattern)));
        }
        work.checkpoint(0).await?;
        let runtime = work.runtime;
        let allocation = |cause| {
            let mut error = host_allocation_runtime_error(
                runtime,
                &format!("RunMat:{caller}:AllocationFailed"),
                format!("{caller}: could not admit whole-name pattern compilation"),
                cause,
            );
            error.gpu_gather_retry = crate::GpuGatherRetry::Never;
            error
        };
        let managed = HostAllocationReceipt::policy(runtime).map_err(allocation)?
            == HostAllocationPolicy::Managed;
        let admission = RegexAdmission::begin(
            self.text_bytes() + 8,
            managed,
            |plan| HostAllocationReceipt::admit(runtime, plan).map_err(allocation),
            allocation,
        )?;
        let mut expression = String::from(r"\A(?:");
        self.append_regex(&mut expression, caller, false)?;
        expression.push_str(r")\z");
        let pattern = admission.compile(&expression, false, |cause| {
            crate::builtins::strings::core::compat::compat_error(
                caller,
                format!("{caller}: invalid whole-name pattern: {cause}"),
            )
        })?;
        work.checkpoint(0).await?;
        Ok(WholePattern(WholeMatcher::Compiled(Box::new(pattern))))
    }

    /// Borrow a source that can be matched without compiling a regex. Other
    /// expressions retain the existing regex engine and its admission rules.
    pub(crate) async fn finite_whole(
        self,
        work: &mut WholePatternWork<'_, impl Fn() -> BuiltinResult<()>>,
    ) -> BuiltinResult<Option<FiniteWholePattern<'a>>> {
        let kind = match self {
            Self::Literal(text) => WholeKind::Literal(text),
            Self::Decimal(run) => WholeKind::Decimal(run),
            Self::Regex(text) => return finite_regex(text, false, work).await,
            Self::Regexp {
                expression,
                options,
            } => {
                let Some(dot_all) = options.finite_whole_dot_all() else {
                    return Ok(None);
                };
                return finite_regex(expression, dot_all, work).await;
            }
        };
        Ok(Some(FiniteWholePattern(kind)))
    }
}

impl WholePattern<'_> {
    pub(crate) async fn matches(
        &self,
        text: &str,
        work: &mut WholePatternWork<'_, impl Fn() -> BuiltinResult<()>>,
    ) -> BuiltinResult<bool> {
        let matched = match &self.0 {
            WholeMatcher::Borrowed(pattern) => pattern.matches(text, work).await?,
            WholeMatcher::Compiled(regex) => {
                work.checkpoint(0).await?;
                regex.regex().is_match(text)
            }
        };
        work.checkpoint(1).await?;
        Ok(matched)
    }
}

async fn finite_regex<'a>(
    expression: &'a str,
    dot_all: bool,
    work: &mut WholePatternWork<'_, impl Fn() -> BuiltinResult<()>>,
) -> BuiltinResult<Option<FiniteWholePattern<'a>>> {
    if is_literal_alternation(expression, work).await? {
        Ok(Some(FiniteWholePattern(WholeKind::LiteralAlternatives(
            expression,
        ))))
    } else {
        Ok(WildcardRun::parse(expression, work)
            .await?
            .map(|run| FiniteWholePattern(WholeKind::Wildcard(run, dot_all))))
    }
}

impl FiniteWholePattern<'_> {
    pub(crate) async fn matches(
        &self,
        text: &str,
        work: &mut WholePatternWork<'_, impl Fn() -> BuiltinResult<()>>,
    ) -> BuiltinResult<bool> {
        match &self.0 {
            WholeKind::Literal(literal) => matches_literal(text, literal, work).await,
            WholeKind::Decimal(run) => {
                matches_run(
                    text,
                    run.prefix,
                    run.suffix,
                    (run.minimum, run.maximum),
                    is_decimal_digit,
                    work,
                )
                .await
            }
            WholeKind::LiteralAlternatives(source) => {
                matches_alternatives(text.as_bytes(), source, work).await
            }
            WholeKind::Wildcard(run, dot_all) => {
                matches_run(
                    text,
                    run.prefix,
                    run.suffix,
                    (u64::from(run.min), run.max.map(u64::from)),
                    |ch| *dot_all || ch != '\n',
                    work,
                )
                .await
            }
        }
    }
}

pub(in crate::builtins::strings::core::pattern) async fn is_literal_alternation(
    source: &str,
    work: &mut WholePatternWork<'_, impl Fn() -> BuiltinResult<()>>,
) -> BuiltinResult<bool> {
    let (mut nonempty_arm, mut escaped) = (false, false);
    let rejected = work
        .scan(source.bytes(), MAX_BYTE_CHUNK, |byte| {
            if std::mem::take(&mut escaped) {
                if !regex_syntax::is_meta_character(char::from(byte)) {
                    return Break(());
                }
                nonempty_arm = true;
            } else {
                match byte {
                    b'|' if nonempty_arm => nonempty_arm = false,
                    b'\\' => escaped = true,
                    byte if is_plain_byte(byte) => nonempty_arm = true,
                    _ => return Break(()),
                }
            }
            Continue(())
        })
        .await?
        .is_some();
    Ok(!rejected && nonempty_arm && !escaped)
}

fn is_plain_byte(byte: u8) -> bool {
    !regex_syntax::is_meta_character(char::from(byte)) || matches!(byte, b'#' | b'&' | b'-' | b'~')
}

async fn matches_alternatives(
    text: &[u8],
    source: &str,
    work: &mut WholePatternWork<'_, impl Fn() -> BuiltinResult<()>>,
) -> BuiltinResult<bool> {
    let (mut offset, mut matching, mut escaped) = (0, true, false);
    let matched = work
        .scan(source.bytes(), MAX_BYTE_CHUNK, |byte| {
            if !std::mem::take(&mut escaped) {
                match byte {
                    b'|' => {
                        if matching && offset == text.len() {
                            return Break(());
                        }
                        (offset, matching) = (0, true);
                        return Continue(());
                    }
                    b'\\' => {
                        escaped = true;
                        return Continue(());
                    }
                    _ => {}
                }
            }
            matching &= text.get(offset) == Some(&byte);
            offset += 1;
            Continue(())
        })
        .await?
        .is_some();
    Ok(matched || (matching && offset == text.len()))
}

/// The Rust regex default dot matches one Unicode scalar other than LF.
/// With literal flanks and whole-name anchoring, the run boundaries are
/// unique and greediness cannot change whether the name matches.
struct WildcardRun<'a> {
    prefix: &'a str,
    suffix: &'a str,
    min: u32,
    max: Option<u32>,
}

impl<'a> WildcardRun<'a> {
    async fn parse(
        source: &'a str,
        work: &mut WholePatternWork<'_, impl Fn() -> BuiltinResult<()>>,
    ) -> BuiltinResult<Option<Self>> {
        let dot = work
            .scan(
                source.bytes().enumerate(),
                MAX_BYTE_CHUNK,
                |(index, byte)| {
                    if byte == b'.' {
                        Break(Some(index))
                    } else if is_plain_byte(byte) {
                        Continue(())
                    } else {
                        Break(None)
                    }
                },
            )
            .await?
            .flatten();
        let Some(dot) = dot else { return Ok(None) };
        let (prefix, expression) = source.split_at(dot);
        let tail = &expression[1..];
        let (min, max, suffix) = match tail.as_bytes().first() {
            Some(b'+') => (1, None, &tail[1..]),
            Some(b'*') => (0, None, &tail[1..]),
            Some(b'?') => (0, Some(1), &tail[1..]),
            Some(b'{') => {
                // This fixed-size scalar decode inspects at most two decimal
                // u32 counts and their separators before the next turn.
                let Some((min, max, suffix)) = parse_counted_run(tail) else {
                    return Ok(None);
                };
                (min, max, suffix)
            }
            _ => (1, Some(1), tail),
        };
        let suffix = suffix.strip_prefix('?').unwrap_or(suffix);
        work.checkpoint(tail.len() - suffix.len()).await?;
        if work
            .scan(suffix.bytes(), MAX_BYTE_CHUNK, |byte| {
                if is_plain_byte(byte) {
                    Continue(())
                } else {
                    Break(())
                }
            })
            .await?
            .is_some()
        {
            return Ok(None);
        }
        Ok(Some(Self {
            prefix,
            suffix,
            min,
            max,
        }))
    }
}

fn parse_counted_run(tail: &str) -> Option<(u32, Option<u32>, &str)> {
    // A u32 regex count needs at most ten digits. The syntax recognizer never
    // searches an arbitrary suffix for a closing brace or accepts whitespace.
    fn count(bytes: &[u8]) -> Option<(u32, &[u8])> {
        let digits = bytes
            .iter()
            .take(11)
            .take_while(|byte| byte.is_ascii_digit())
            .count();
        if digits == 0 || digits > 10 {
            return None;
        }
        let (digits, tail) = bytes.split_at(digits);
        let number = std::str::from_utf8(digits).ok()?.parse().ok()?;
        Some((number, tail))
    }
    let (min, rest) = count(&tail.as_bytes()[1..])?;
    let (max, rest) = match rest {
        [b'}', rest @ ..] => (Some(min), rest),
        [b',', b'}', rest @ ..] => (None, rest),
        [b',', rest @ ..] => {
            let (max, rest) = count(rest)?;
            if max < min {
                return None;
            }
            (Some(max), rest.strip_prefix(b"}")?)
        }
        _ => return None,
    };
    Some((min, max, tail.get(tail.len() - rest.len()..)?))
}

async fn matches_run(
    text: &str,
    prefix: &str,
    suffix: &str,
    (minimum, maximum): (u64, Option<u64>),
    allowed: impl Fn(char) -> bool,
    work: &mut WholePatternWork<'_, impl Fn() -> BuiltinResult<()>>,
) -> BuiltinResult<bool> {
    work.checkpoint(0).await?;
    let start = prefix.len();
    let Some(end) = text
        .len()
        .checked_sub(suffix.len())
        .filter(|&end| end >= start)
    else {
        return Ok(false);
    };
    let (Some(head), Some(tail)) = (text.get(..start), text.get(end..)) else {
        return Ok(false);
    };
    if !matches_literal(head, prefix, work).await? || !matches_literal(tail, suffix, work).await? {
        return Ok(false);
    }
    let mut count = 0u64;
    let rejected = work
        .scan(text[start..end].chars(), MAX_SCALAR_CHUNK, |ch| {
            if !allowed(ch) || maximum == Some(count) {
                return Break(());
            }
            count += 1;
            Continue(())
        })
        .await?
        .is_some();
    Ok(!rejected && count >= minimum)
}

async fn matches_literal(
    text: &str,
    literal: &str,
    work: &mut WholePatternWork<'_, impl Fn() -> BuiltinResult<()>>,
) -> BuiltinResult<bool> {
    if text.len() != literal.len() {
        work.checkpoint(0).await?;
        return Ok(false);
    }
    Ok(work
        .scan(
            text.bytes().zip(literal.bytes()),
            MAX_BYTE_CHUNK,
            |(actual, expected)| {
                if actual == expected {
                    Continue(())
                } else {
                    Break(())
                }
            },
        )
        .await?
        .is_none())
}
