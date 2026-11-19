//! Parse the textual forms of `dbstop` before a session resolves a target.

use std::{fmt, num::NonZeroUsize};

use crate::{is_binding_identifier, ParserOptions};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DebugStopRequest<'a> {
    File {
        target: DebugStopFile<'a>,
        location: DebugStopLocation<'a>,
        condition: Option<&'a str>,
    },
    Event(DebugStopEvent<'a>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DebugStopFile<'a> {
    pub path: &'a str,
    /// Optional `>`-separated local or nested function names.
    pub function_path: Option<&'a str>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DebugStopLocation<'a> {
    First,
    Line(NonZeroUsize),
    Anonymous {
        line: NonZeroUsize,
        ordinal: NonZeroUsize,
    },
    LocalFunction(&'a str),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DebugStopEvent<'a> {
    Error(Option<&'a str>),
    CaughtError(Option<&'a str>),
    Warning(Option<&'a str>),
    Nonfinite,
    UnsuppressedOutput,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DebugStopSyntaxError(&'static str);

impl fmt::Display for DebugStopSyntaxError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.0)
    }
}

impl std::error::Error for DebugStopSyntaxError {}

/// Convert command operands or equivalent string arguments to a typed request.
/// The caller resolves the source and compiles the condition in the selected
/// frame. Restoring a saved breakpoint structure uses a separate value form.
pub fn parse_debug_stop_request<'a>(
    words: &[&'a str],
    options: ParserOptions,
) -> Result<DebugStopRequest<'a>, DebugStopSyntaxError> {
    match words {
        [head, event @ ..] if word(head, "if") => parse_event(event).map(DebugStopRequest::Event),
        [head, file, tail @ ..] if word(head, "in") => match tail {
            [at, location, condition @ ..] if word(at, "at") => {
                parse_file(file, Some(location), condition, options)
            }
            [at] if word(at, "at") => Err(DebugStopSyntaxError("expected a location after at")),
            condition => parse_file(file, None, condition, options),
        },
        [head, location, in_word, file, condition @ ..]
            if word(head, "at") && word(in_word, "in") =>
        {
            parse_file(file, Some(location), condition, options)
        }
        _ => Err(DebugStopSyntaxError(
            "expected a file location or a stop event",
        )),
    }
}

fn parse_file<'a>(
    file: &'a str,
    location: Option<&'a str>,
    tail: &[&'a str],
    options: ParserOptions,
) -> Result<DebugStopRequest<'a>, DebugStopSyntaxError> {
    let (path, function_path) = file
        .split_once('>')
        .map_or((file, None), |(path, nested)| (path, Some(nested)));
    if path.trim().is_empty() || path.contains('\0') {
        return Err(DebugStopSyntaxError("expected a nonempty source file name"));
    }
    if let Some(nested) = function_path {
        if !nested
            .split('>')
            .all(|name| is_binding_identifier(name, options))
        {
            return Err(DebugStopSyntaxError(
                "invalid local function marker in the file name",
            ));
        }
        if location.is_some() {
            return Err(DebugStopSyntaxError(
                "a file with a function marker cannot also have an at location",
            ));
        }
    }
    let location = match location {
        None => DebugStopLocation::First,
        Some(location) => parse_location(location, options)?,
    };
    let condition = match tail {
        [] => None,
        [keyword, expression] if word(keyword, "if") && !expression.trim().is_empty() => {
            Some(*expression)
        }
        _ => {
            return Err(DebugStopSyntaxError(
                "expected if followed by one condition expression",
            ))
        }
    };
    Ok(DebugStopRequest::File {
        target: DebugStopFile {
            path,
            function_path,
        },
        location,
        condition,
    })
}

fn parse_location(
    location: &str,
    options: ParserOptions,
) -> Result<DebugStopLocation<'_>, DebugStopSyntaxError> {
    let location = location.trim();
    let invalid =
        DebugStopSyntaxError("expected a positive line, line@ordinal, or local function name");
    if let Some((line, ordinal)) = location.split_once('@') {
        return Ok(DebugStopLocation::Anonymous {
            line: positive_decimal(line).ok_or(invalid)?,
            ordinal: positive_decimal(ordinal).ok_or(invalid)?,
        });
    }
    if let Some(line) = positive_decimal(location) {
        return Ok(DebugStopLocation::Line(line));
    }
    if is_binding_identifier(location, options) {
        return Ok(DebugStopLocation::LocalFunction(location));
    }
    Err(invalid)
}

fn positive_decimal(text: &str) -> Option<NonZeroUsize> {
    if text.bytes().all(|byte| byte.is_ascii_digit()) {
        text.parse().ok()
    } else {
        None
    }
}

fn parse_event<'a>(words: &[&'a str]) -> Result<DebugStopEvent<'a>, DebugStopSyntaxError> {
    match words {
        [head, tail @ ..] if word(head, "error") => Ok(DebugStopEvent::Error(event_filter(tail)?)),
        [head, tail @ ..] if word(head, "caught error") => {
            Ok(DebugStopEvent::CaughtError(event_filter(tail)?))
        }
        [caught, error, tail @ ..] if word(caught, "caught") && word(error, "error") => {
            Ok(DebugStopEvent::CaughtError(event_filter(tail)?))
        }
        [head, tail @ ..] if word(head, "warning") => {
            Ok(DebugStopEvent::Warning(event_filter(tail)?))
        }
        [head] if word(head, "naninf") => Ok(DebugStopEvent::Nonfinite),
        [head] if word(head, "unsuppressed output") => Ok(DebugStopEvent::UnsuppressedOutput),
        [head, output] if word(head, "unsuppressed") && word(output, "output") => {
            Ok(DebugStopEvent::UnsuppressedOutput)
        }
        _ => Err(DebugStopSyntaxError(
            "invalid debugger stop event or extra event arguments",
        )),
    }
}

fn event_filter<'a>(words: &[&'a str]) -> Result<Option<&'a str>, DebugStopSyntaxError> {
    match words {
        [] => Ok(None),
        [id] if !id.is_empty() && !id.chars().any(|c| c.is_whitespace() || c == '\0') => {
            Ok(Some(id))
        }
        _ => Err(DebugStopSyntaxError("expected one message identifier")),
    }
}

fn word(actual: &str, expected: &str) -> bool {
    actual.eq_ignore_ascii_case(expected)
}
