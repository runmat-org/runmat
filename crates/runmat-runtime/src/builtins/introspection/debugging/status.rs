//! List and clear breakpoints retained by the selected session.

use super::{
    debug_error, empty_value, text_value, BuiltinResult, FunctionArgumentView, Value,
    DEBUG_ERROR_INVALID_INPUT,
};
use crate::console::{record_console_line, ConsoleStream};
use crate::context::{host_allocation::require_unbounded_workspace, RuntimeContext};
use crate::debug_context::breakpoints::SourceBreakpoint;
use crate::debug_context::DebuggerCommand;
use runmat_value::{CellArray, CharArray, StructArray, StructValue, Tensor};
use std::{collections::BTreeMap, path::Path};

const FIELDS: &[&str] = &[
    "name",
    "file",
    "line",
    "anonymous",
    "expression",
    "cond",
    "identifier",
];

fn words(args: FunctionArgumentView<'_>, builtin: &'static str) -> BuiltinResult<Vec<String>> {
    args.iter()
        .map(|value| {
            text_value(value, builtin)?.ok_or_else(|| {
                debug_error(builtin, &DEBUG_ERROR_INVALID_INPUT, "expected scalar text")
            })
        })
        .collect()
}

fn required_session<'a>(
    runtime: Option<&'a RuntimeContext>,
    builtin: &'static str,
) -> BuiltinResult<&'a RuntimeContext> {
    runtime.ok_or_else(|| {
        debug_error(
            builtin,
            &DEBUG_ERROR_INVALID_INPUT,
            "requires a runtime session",
        )
    })
}

pub(super) async fn list(
    runtime: Option<&RuntimeContext>,
    args: FunctionArgumentView<'_>,
    output: bool,
) -> BuiltinResult<Value> {
    require_unbounded_workspace(
        runtime,
        "dbstatus",
        "breakpoint inspection retains a structure of recorded stops",
    )?;
    let words = words(args, "dbstatus")?;
    let mut file = None;
    let mut full = false;
    for word in &words {
        if word == "-completenames" && !full {
            full = true;
        } else if !word.is_empty() && !word.starts_with('-') && file.is_none() {
            file = Some(word.as_str());
        } else {
            return Err(debug_error(
                "dbstatus",
                &DEBUG_ERROR_INVALID_INPUT,
                "expected a file and/or -completenames",
            ));
        }
    }
    let mut breakpoints = runtime.map_or_else(Vec::new, RuntimeContext::source_breakpoints);
    if let Some(file) = file {
        let (name, function) = file
            .split_once('>')
            .map_or((file, None), |(name, function)| (name, Some(function)));
        let runtime = required_session(runtime, "dbstatus")?;
        match crate::builtins::io::repl_fs::run::resolve_debuggable_source(runtime, name).await {
            Ok(source) => {
                let path = crate::builtins::common::fs::path_to_string(&source.path);
                breakpoints.retain(|breakpoint| {
                    let site = breakpoint.site();
                    site.path() == path
                        && function.is_none_or(|name| site.function_path() == Some(name))
                });
            }
            Err(error) if error.identifier() == Some("RunMat:dbstop:FileNotFound") => {
                breakpoints.clear()
            }
            Err(error) => return Err(error),
        }
    }
    let mut groups: BTreeMap<(&str, Option<&str>), Vec<&SourceBreakpoint>> = BTreeMap::new();
    for breakpoint in &breakpoints {
        let site = breakpoint.site();
        groups
            .entry((site.path(), site.function_path()))
            .or_default()
            .push(breakpoint);
    }
    let mut rows = Vec::with_capacity(groups.len());
    for ((path, function), mut entries) in groups {
        entries.sort_by_key(|entry| {
            (
                entry.site().line(),
                entry.site().anonymous(),
                entry.site().span().start,
            )
        });
        let name = if full {
            function.map_or_else(|| path.to_owned(), |function| format!("{path}>{function}"))
        } else {
            let stem = Path::new(path)
                .file_stem()
                .and_then(|stem| stem.to_str())
                .unwrap_or(path);
            function.unwrap_or(stem).to_owned()
        };
        if !output {
            let lines = entries
                .iter()
                .map(|entry| entry.site().line().to_string())
                .collect::<Vec<_>>()
                .join(", ");
            record_console_line(
                ConsoleStream::Stdout,
                format!("Breakpoints for {name} are on lines {lines}."),
            )?;
            continue;
        }
        let line = row_vector(
            entries
                .iter()
                .map(|entry| entry.site().line() as f64)
                .collect(),
        )?;
        let anonymous = row_vector(
            entries
                .iter()
                .map(|entry| entry.site().anonymous().map_or(0, |index| index.get()) as f64)
                .collect(),
        )?;
        let expressions = entries
            .iter()
            .map(|entry| character(entry.condition().unwrap_or("")))
            .collect::<BuiltinResult<Vec<_>>>()?;
        let expression =
            Value::Cell(CellArray::new(expressions, 1, entries.len()).map_err(list_error)?);
        let identifier = Value::Cell(CellArray::new(Vec::new(), 0, 0).map_err(list_error)?);
        rows.push(StructValue::from_fields_unbounded([
            ("name".into(), character(&name)?),
            ("file".into(), character(path)?),
            ("line".into(), line),
            ("anonymous".into(), anonymous),
            ("expression".into(), expression),
            ("cond".into(), character("")?),
            ("identifier".into(), identifier),
        ]));
    }
    if file.is_none() {
        for event in runtime.map_or_else(Vec::new, RuntimeContext::event_breakpoints) {
            if output {
                let empty_cell = || {
                    CellArray::new(Vec::new(), 0, 0)
                        .map(Value::Cell)
                        .map_err(list_error)
                };
                let identifier = match event.identifier() {
                    Some(value) => CellArray::new(vec![character(value)?], 1, 1)
                        .map(Value::Cell)
                        .map_err(list_error)?,
                    None => empty_cell()?,
                };
                rows.push(StructValue::from_fields_unbounded([
                    ("name".into(), character("")?),
                    ("file".into(), character("")?),
                    ("line".into(), empty_value()),
                    ("anonymous".into(), empty_value()),
                    ("expression".into(), empty_cell()?),
                    ("cond".into(), character(event.label())?),
                    ("identifier".into(), identifier),
                ]));
            } else {
                let filter = event
                    .identifier()
                    .map_or_else(String::new, |identifier| format!(" {identifier}"));
                record_console_line(
                    ConsoleStream::Stdout,
                    format!("Stop if {}{filter}.", event.label()),
                )?;
            }
        }
    }
    if !output {
        return Ok(empty_value());
    }
    let count = rows.len();
    StructArray::normalize(
        FIELDS.iter().map(|name| (*name).to_owned()).collect(),
        rows,
        vec![count, 1],
    )
    .map_err(list_error)
}

fn character(text: &str) -> BuiltinResult<Value> {
    let units = text
        .encode_utf16()
        .map(runmat_value::Utf16CodeUnit::from)
        .collect::<Vec<_>>();
    let len = units.len();
    CharArray::from_code_units(units, 1, len)
        .map(Value::CharArray)
        .map_err(list_error)
}

fn row_vector(values: Vec<f64>) -> BuiltinResult<Value> {
    let len = values.len();
    Tensor::new(values, vec![1, len])
        .map(Value::Tensor)
        .map_err(list_error)
}

fn list_error(error: String) -> crate::RuntimeError {
    debug_error("dbstatus", &DEBUG_ERROR_INVALID_INPUT, error)
}

pub(super) async fn clear(
    runtime: Option<&RuntimeContext>,
    args: FunctionArgumentView<'_>,
) -> BuiltinResult<Value> {
    let runtime = required_session(runtime, "dbclear")?;
    require_unbounded_workspace(
        Some(runtime),
        "dbclear",
        "breakpoint selection requires an unrestricted workspace",
    )?;
    let words = words(args, "dbclear")?;
    let words = if words
        .first()
        .is_some_and(|word| word.eq_ignore_ascii_case("in"))
    {
        &words[1..]
    } else {
        &words[..]
    };
    match words {
        [all] if all.eq_ignore_ascii_case("all") => runtime.clear_debugger_breakpoints(),
        [condition, ..] if condition.eq_ignore_ascii_case("if") => {
            runtime
                .register_debugger_command(DebuggerCommand::ClearEvent(words.to_vec()))
                .await?;
        }
        [file] => {
            runtime
                .register_debugger_command(DebuggerCommand::ClearFile {
                    file: file.clone(),
                    location: None,
                })
                .await?
        }
        [file, location] | [file, _, location]
            if words.len() == 2 || words[1].eq_ignore_ascii_case("at") =>
        {
            runtime
                .register_debugger_command(DebuggerCommand::ClearFile {
                    file: file.clone(),
                    location: Some(location.clone()),
                })
                .await?
        }
        _ => {
            return Err(debug_error(
                "dbclear",
                &DEBUG_ERROR_INVALID_INPUT,
                "expected all, a file, or a file and location",
            ))
        }
    }
    Ok(empty_value())
}
