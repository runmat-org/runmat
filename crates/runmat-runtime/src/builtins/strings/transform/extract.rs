use super::compat::{parse_boundary_float, parse_boundary_integer};
use crate::builtins::strings::common::text_match::{self, checkpoint, Matcher, TextArray};
use crate::context::host_allocation::{require_unbounded_workspace, HostAllocationReceipt};
use crate::context::RuntimeContext;
use crate::{BuiltinResult, RuntimeError};
use runmat_value::{CellArray, CharArray, NumericScalar, StringArray, StringElement, Value};

const NAME: &str = "extract";

#[runmat_macros::runtime_builtin(
    name = "extract",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::strings::transform::extract"
)]
pub(super) async fn extract_builtin(
    runtime: Option<RuntimeContext>,
    subject: Value,
    selector: Value,
) -> BuiltinResult<Value> {
    let runtime = runtime.as_ref();
    if crate::output_count::current_output_count_in(runtime).is_some_and(|n| n > 1) {
        return Err(invalid("expected at most one output"));
    }
    let text = TextArray::new(NAME, &subject)?;
    let cell_output = matches!(&subject, Value::CharArray(_) | Value::Cell(_));
    // Variable-width array assembly makes owned text and storage. Keep it
    // behind the allocation boundary until it has an exact retained plan.
    require_unbounded_workspace(
        runtime,
        NAME,
        "text array assembly requires an unbounded workspace",
    )?;
    let owner = HostAllocationReceipt::capture_owner(runtime)
        .map_err(|error| text_match::allocation(NAME, runtime, error))?;
    let result = match &selector {
        Value::Num(_) | Value::Int(_) | Value::Tensor(_) => {
            by_position(&subject, &text, &selector, cell_output, runtime).await
        }
        _ => by_pattern(&text, &selector, cell_output, runtime).await,
    }?;
    if let (Some(owner), Some(runtime)) = (&owner, runtime) {
        owner
            .check(runtime)
            .map_err(|error| text_match::allocation(NAME, Some(runtime), error))?;
    }
    require_unbounded_workspace(
        runtime,
        NAME,
        "host allocation policy changed during extraction",
    )?;
    Ok(result)
}

async fn by_position(
    subject: &Value,
    text: &TextArray<'_>,
    selector: &Value,
    cell_output: bool,
    runtime: Option<&RuntimeContext>,
) -> BuiltinResult<Value> {
    let (position_shape, position_count) = match selector {
        Value::Num(_) | Value::Int(_) => (&[1, 1][..], 1),
        Value::Tensor(array) => (array.shape(), array.len()),
        _ => unreachable!("numeric selector"),
    };
    let scalar = position_count == 1;
    let char_vector = matches!(subject, Value::CharArray(_));
    let (shape, count) = if char_vector && !scalar {
        (position_shape, position_count)
    } else if scalar || position_shape == text.shape {
        (text.shape, text.len)
    } else {
        return Err(invalid(
            "positions must be scalar or match the text array size",
        ));
    };
    let mut output = reserved(count)?;
    let mut budget = runtime.map(RuntimeContext::cpu_cooperation);
    let scalar_position = if scalar {
        Some(position(selector, 0)?)
    } else {
        None
    };
    let scalar_text = if char_vector {
        text.at(0, runtime)?
    } else {
        None
    };
    for index in 0..count {
        let position = match scalar_position {
            Some(position) => position,
            None => position(selector, index)?,
        };
        let value = if char_vector {
            None
        } else {
            text.at(index, runtime)?
        };
        let value = value.as_ref().or(scalar_text.as_ref());
        let content = if let Some(value) = value {
            let source = value.as_str();
            let (offset, character) = source
                .char_indices()
                .nth(position - 1)
                .ok_or_else(|| invalid("a position exceeds the text length"))?;
            Some(&source[offset..offset + character.len_utf8()])
        } else {
            None
        };
        output.push(content.map_or(StringElement::Missing, |text| {
            StringElement::text(text.to_owned())
        }));
        checkpoint(&mut budget, runtime, position as u64).await?;
    }
    finish(output, shape.to_vec(), cell_output)
}

pub(super) fn position(value: &Value, index: usize) -> BuiltinResult<usize> {
    let result = match value {
        Value::Num(value) => parse_boundary_float(*value, NAME),
        Value::Int(value) => parse_boundary_integer(value.clone(), NAME),
        Value::Tensor(array) => match array.numeric_value_at(index) {
            Some(NumericScalar::F64(value)) => parse_boundary_float(value, NAME),
            Some(NumericScalar::F32(value)) => parse_boundary_float(f64::from(value), NAME),
            Some(value) => value
                .into_int_value()
                .ok_or_else(|| invalid("expected real numeric positions"))
                .and_then(|value| parse_boundary_integer(value, NAME)),
            None => Err(invalid("expected real numeric positions")),
        },
        _ => Err(invalid("expected real numeric positions")),
    };
    result.map_err(|_| invalid("positions must be positive integers"))
}

async fn by_pattern(
    text: &TextArray<'_>,
    selector: &Value,
    cell_output: bool,
    runtime: Option<&RuntimeContext>,
) -> BuiltinResult<Value> {
    let matcher = Matcher::new(NAME, selector, false, runtime)?;
    let mut groups = reserved(text.len)?;
    let mut budget = runtime.map(RuntimeContext::cpu_cooperation);
    let mut width = None;
    for index in 0..text.len {
        let subject = text
            .at(index, runtime)?
            .ok_or_else(|| invalid("pattern extraction from missing text is not supported"))?;
        let source = subject.as_str();
        let mut matches = Vec::new();
        matcher
            .visit(NAME, source, &mut budget, runtime, |span| {
                matches
                    .try_reserve(1)
                    .map_err(|_| invalid("match storage exceeds available capacity"))?;
                matches.push(StringElement::text(source[span].to_owned()));
                Ok(())
            })
            .await?;
        if width.is_some_and(|width| width != matches.len()) {
            return Err(invalid(
                "pattern extraction requires the same number of matches in each element",
            ));
        }
        width = Some(matches.len());
        groups.push(matches.into_iter());
        checkpoint(&mut budget, runtime, 1).await?;
    }
    let width = width.unwrap_or(0);
    let shape = if text.len == 0 {
        text.shape.to_vec()
    } else if text.len == 1 {
        vec![width, 1]
    } else {
        let mut shape = text.shape.to_vec();
        while shape.last() == Some(&1) && shape.len() > 1 {
            shape.pop();
        }
        shape.push(width);
        shape
    };
    let size = text
        .len
        .checked_mul(width)
        .ok_or_else(|| invalid("match array size exceeds platform limits"))?;
    let mut output = reserved(size)?;
    for _ in 0..width {
        for group in &mut groups {
            if let Some(value) = group.next() {
                output.push(value);
            }
        }
    }
    finish(output, shape, cell_output)
}

fn reserved<T>(size: usize) -> BuiltinResult<Vec<T>> {
    let mut output = Vec::new();
    output
        .try_reserve_exact(size)
        .map_err(|_| invalid("text result exceeds available capacity"))?;
    Ok(output)
}

fn finish(
    values: Vec<StringElement>,
    shape: Vec<usize>,
    cell_output: bool,
) -> BuiltinResult<Value> {
    if cell_output {
        let mut cells = reserved(values.len())?;
        for value in values {
            let text = value
                .as_str()
                .ok_or_else(|| invalid("cell results must contain character vectors"))?;
            cells.push(Value::CharArray(CharArray::new_row(text)));
        }
        CellArray::from_column_major(cells, shape)
            .map(Value::Cell)
            .map_err(|error| invalid(&error))
    } else if values.len() == 1 && shape == [1, 1] {
        Ok(Value::String(
            values.into_iter().next().expect("one string result"),
        ))
    } else {
        StringArray::from_elements_unbounded(values, shape)
            .map(Value::StringArray)
            .map_err(|error| invalid(&error))
    }
}

fn invalid(message: &str) -> RuntimeError {
    text_match::invalid(NAME, message)
}
