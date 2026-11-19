//! Decode the portable structure accepted by `dbstop(b)`.

use super::{integer_value, text_value, BuiltinResult, FunctionArgumentView, NumericDType, Value};
use crate::builtins::common::tensor;
use crate::debug_context::{
    breakpoints::{DebuggerMessageEvent, EventBreakpoint},
    DebuggerCommand, SavedBreakpoint, SavedFileBreakpoint,
};
use std::num::NonZeroUsize;

fn invalid(detail: &str) -> crate::RuntimeError {
    crate::build_runtime_error(format!("dbstop: {detail}"))
        .with_identifier("RunMat:dbstop:InvalidInput")
        .build()
}

pub(super) fn parse_command(args: FunctionArgumentView<'_>) -> BuiltinResult<DebuggerCommand> {
    if args.len() == 1 {
        let mut saved = Vec::new();
        match args.iter().next().expect("one argument") {
            Value::Struct(record) => append_row(|name| record.fields.get(name), &mut saved)?,
            Value::StructArray(records) => {
                for record in records.elements() {
                    append_row(|name| record.fields.get(name), &mut saved)?;
                }
            }
            _ => return parse_words(args),
        }
        return Ok(DebuggerCommand::Restore(saved));
    }
    parse_words(args)
}

fn parse_words(args: FunctionArgumentView<'_>) -> BuiltinResult<DebuggerCommand> {
    args.iter()
        .map(|arg| {
            text_value(arg, "dbstop")?
                .ok_or_else(|| invalid("expected command text or a breakpoint structure"))
        })
        .collect::<BuiltinResult<Vec<_>>>()
        .map(DebuggerCommand::Words)
}

fn append_row<'a>(
    field: impl Fn(&str) -> Option<&'a Value>,
    saved: &mut Vec<SavedBreakpoint>,
) -> BuiltinResult<()> {
    if let Some(condition) = field("cond") {
        let condition = text_value(condition, "dbstop")?
            .ok_or_else(|| invalid("saved cond must be character text"))?;
        if condition == "unsuppressed output" {
            saved.push(SavedBreakpoint::Event(EventBreakpoint::UnsuppressedOutput));
            return Ok(());
        }
        if condition == "naninf" {
            saved.push(SavedBreakpoint::Event(EventBreakpoint::Nonfinite));
            return Ok(());
        }
        if let Some(kind) = DebuggerMessageEvent::from_label(&condition) {
            let qualifiers = match field("identifier") {
                Some(Value::Cell(values)) => values.data(),
                None => &[][..],
                _ => return Err(invalid("saved message identifiers must be a cell vector")),
            };
            if qualifiers.is_empty() {
                saved.push(SavedBreakpoint::Event(EventBreakpoint::Message {
                    kind,
                    identifier: None,
                }));
            } else {
                for qualifier in qualifiers {
                    let value = text_value(qualifier, "dbstop")?
                        .filter(|value| !value.is_empty())
                        .ok_or_else(|| {
                            invalid("saved message identifiers must be nonempty character text")
                        })?;
                    saved.push(SavedBreakpoint::Event(EventBreakpoint::Message {
                        kind,
                        identifier: Some(value.into()),
                    }));
                }
            }
            return Ok(());
        }
        if !condition.is_empty() {
            return Err(crate::build_runtime_error(
                "dbstop: restoring event breakpoints is unavailable",
            )
            .with_identifier("RunMat:dbstop:EventUnavailable")
            .build());
        }
    }
    let file = field("file")
        .map(|value| text_value(value, "dbstop"))
        .transpose()?
        .flatten()
        .filter(|file| !file.is_empty())
        .ok_or_else(|| invalid("saved breakpoint must identify its source file"))?;
    let lines =
        numbers(field("line").ok_or_else(|| invalid("saved breakpoint must specify line"))?)?;
    let anonymous = field("anonymous")
        .map(numbers)
        .transpose()?
        .unwrap_or_default();
    let expressions = match field("expression") {
        None => &[][..],
        Some(Value::Cell(cell)) => cell.data(),
        Some(_) => return Err(invalid("saved expressions must be a cell vector")),
    };
    if (!anonymous.is_empty() && anonymous.len() != lines.len())
        || (!expressions.is_empty() && expressions.len() != lines.len())
    {
        return Err(invalid(
            "saved line, anonymous, and expression vectors must align",
        ));
    }
    for (index, line) in lines.into_iter().enumerate() {
        let expression = expressions
            .get(index)
            .map(|value| {
                text_value(value, "dbstop")?
                    .ok_or_else(|| invalid("saved expression must be character text"))
            })
            .transpose()?
            .filter(|value| !value.is_empty());
        saved.push(SavedBreakpoint::File(SavedFileBreakpoint {
            file: file.clone(),
            line: NonZeroUsize::new(line)
                .ok_or_else(|| invalid("saved breakpoint line must be positive"))?,
            anonymous: anonymous.get(index).copied().and_then(NonZeroUsize::new),
            expression,
        }));
    }
    Ok(())
}

fn numbers(value: &Value) -> BuiltinResult<Vec<usize>> {
    if let Some(number) = integer_value(value) {
        return Ok(vec![number]);
    }
    let Value::Tensor(vector) = value else {
        return Err(invalid(
            "saved line and anonymous fields must be numeric vectors",
        ));
    };
    if vector.numeric_dtype() != NumericDType::F64
        || vector.shape().iter().filter(|&&extent| extent > 1).count() > 1
    {
        return Err(invalid(
            "saved line and anonymous fields must be numeric vectors",
        ));
    }
    (0..tensor::tensor_element_len(vector))
        .map(|index| {
            integer_value(&Value::Num(tensor::tensor_value_f64(vector, index))).ok_or_else(|| {
                invalid("saved line and anonymous fields must contain whole numbers")
            })
        })
        .collect()
}
