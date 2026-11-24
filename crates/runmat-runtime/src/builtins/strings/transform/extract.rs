use super::compat::{parse_boundary_float, parse_boundary_integer};
use crate::builtins::strings::common::text_match::{self, checkpoint, Matcher, TextArray, Work};
use crate::builtins::strings::common::{
    try_transform_scalar_borrowed, try_transform_string_array_borrowed_indexed,
};
use crate::context::host_allocation::{
    require_unbounded_workspace, HostAllocationError, HostAllocationReceipt,
};
use crate::context::RuntimeContext;
use crate::{BuiltinResult, RuntimeError};
use runmat_value::{CellArray, CharArray, NumericScalar, StringArray, StringElement, Value};

const NAME: &str = "extract";
mod alternatives;
mod literal;
mod missing;
mod position_cells;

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
    if let Value::Object(object) = &subject {
        if object.is_class(runmat_types::standard::TALL) {
            validate_tall_selector(&selector)?;
            return crate::builtins::table::builtins::extract_tall(runtime, object, selector);
        }
    }
    extract_materialized(runtime, &subject, &selector).await
}

fn validate_tall_selector(selector: &Value) -> BuiltinResult<()> {
    use runmat_types::standard::PATTERN;
    match selector {
        Value::Num(_) | Value::Int(_) | Value::Tensor(_) => Ok(()),
        Value::Object(object) if object.is_class(PATTERN) => Ok(()),
        Value::ObjectArray(array) if array.class_name().is(PATTERN) => {
            if array.shape().first().copied() != Some(1) {
                return Err(invalid(
                    "pattern arrays for tall extraction must have first dimension 1",
                ));
            }
            Ok(())
        }
        _ => TextArray::new(NAME, selector).map(|_| ()),
    }
}

async fn extract_materialized(
    runtime: Option<&RuntimeContext>,
    subject: &Value,
    selector: &Value,
) -> BuiltinResult<Value> {
    let text = TextArray::new(NAME, subject)?;
    let owner = HostAllocationReceipt::capture_owner(runtime)
        .map_err(|error| text_match::allocation(NAME, runtime, error))?;
    let result = match selector {
        Value::Num(_) | Value::Int(_) | Value::Tensor(_) => {
            by_position(subject, &text, selector, runtime).await
        }
        _ => {
            if let Some(result) = missing::extract(runtime, subject, selector).await? {
                return Ok(result);
            }
            let cell_output = matches!(subject, Value::CharArray(_) | Value::Cell(_));
            let mut work = Work::new(NAME, runtime)?;
            let mut matcher = Matcher::new(selector, false, &mut work).await?;
            extract_patterns(&text, &mut matcher, cell_output, runtime, &mut work).await
        }
    }?;
    if let (Some(owner), Some(runtime)) = (&owner, runtime) {
        owner
            .check(runtime)
            .map_err(|error| text_match::allocation(NAME, Some(runtime), error))?;
    }
    Ok(result)
}

async fn extract_patterns(
    text: &TextArray<'_>,
    matcher: &mut Matcher<'_>,
    cell_output: bool,
    runtime: Option<&RuntimeContext>,
    work: &mut Work<'_>,
) -> BuiltinResult<Value> {
    if matches!(&*matcher, Matcher::Literal(_)) {
        literal::extract(text, matcher, cell_output, runtime, work).await
    } else if matches!(&*matcher, Matcher::Alternatives(_))
        || work
            .captured_host_allocation()?
            .is_some_and(|owner| owner.is_managed())
    {
        // A finite workspace assembles every non-literal matcher, including
        // the shared regex owner's compiled expressions, in two passes on
        // the original bounded allocation owner.
        let runtime =
            runtime.ok_or_else(|| invalid("selected match assembly requires a runtime"))?;
        alternatives::extract(text, matcher, cell_output, runtime, work).await
    } else {
        require_unbounded_workspace(
            runtime,
            NAME,
            "match array assembly requires an unbounded workspace",
        )?;
        let result = by_pattern(text, matcher, cell_output, runtime, work).await?;
        require_unbounded_workspace(
            runtime,
            NAME,
            "host allocation policy changed during pattern extraction",
        )?;
        Ok(result)
    }
}

mod tall_rows;
pub(crate) use tall_rows::{extract_retained_rows, FileCellExtraction};

async fn by_position(
    subject: &Value,
    text: &TextArray<'_>,
    selector: &Value,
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
    let scalar_position = if scalar {
        Some(position(selector, 0)?)
    } else {
        None
    };
    let position_at = |index| match scalar_position {
        Some(position) => Ok(position),
        None => position(selector, index),
    };
    let mut budget = runtime.map(RuntimeContext::cpu_cooperation);
    match subject {
        Value::String(value) => {
            let index = position_at(0)?;
            return try_transform_scalar_borrowed(
                runtime,
                value.clone(),
                |text| select_character(text, index),
                allocation,
            )
            .map(Value::String);
        }
        Value::StringArray(array) => {
            if !scalar {
                // Missing values do not call the substring selector; validate
                // their numeric controls independently.
                for (index, element) in array.data().iter().enumerate() {
                    if index.is_multiple_of(256) {
                        checkpoint(&mut budget, runtime, 256).await?;
                    }
                    if element.is_missing() {
                        position_at(index)?;
                    }
                }
            }
            return try_transform_string_array_borrowed_indexed(
                runtime,
                array.clone(),
                |index, text| select_character(text, position_at(index)?),
                allocation,
                |detail| invalid(&detail),
            )
            .map(Value::StringArray);
        }
        _ => {}
    }
    position_cells::extract(text, shape, count, char_vector, position_at, runtime).await
}

fn select_character(source: &str, position: usize) -> BuiltinResult<&str> {
    let (offset, character) = source
        .char_indices()
        .nth(position - 1)
        .ok_or_else(|| invalid("a position exceeds the text length"))?;
    Ok(&source[offset..offset + character.len_utf8()])
}

fn allocation(runtime: &RuntimeContext, error: HostAllocationError) -> RuntimeError {
    text_match::allocation(NAME, Some(runtime), error)
}

async fn match_width(
    text: &TextArray<'_>,
    matcher: &mut Matcher<'_>,
    work: &mut Work<'_>,
) -> BuiltinResult<usize> {
    let mut width = None;
    for index in 0..text.len {
        let subject = text
            .at_selected(index, work)?
            .ok_or_else(|| invalid("pattern extraction from missing text is not supported"))?;
        let mut count = 0usize;
        matcher
            .visit(subject.as_str(), work, |_| {
                count = count
                    .checked_add(1)
                    .ok_or_else(|| invalid("match count exceeds platform limits"))?;
                Ok(())
            })
            .await?;
        if width.is_some_and(|width| width != count) {
            return Err(invalid(
                "pattern extraction requires the same number of matches in each element",
            ));
        }
        width = Some(count);
        work.checkpoint(1).await?;
    }
    Ok(width.unwrap_or(0))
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
    matcher: &mut Matcher<'_>,
    cell_output: bool,
    runtime: Option<&RuntimeContext>,
    work: &mut Work<'_>,
) -> BuiltinResult<Value> {
    let mut groups = reserved(text.len)?;
    let mut width = None;
    for index in 0..text.len {
        require_unbounded_workspace(
            runtime,
            NAME,
            "host allocation policy changed during pattern extraction",
        )?;
        let subject = text
            .at_selected(index, work)?
            .ok_or_else(|| invalid("pattern extraction from missing text is not supported"))?;
        let source = subject.as_str();
        let mut matches = Vec::new();
        matcher
            .visit(source, work, |span| {
                require_unbounded_workspace(
                    runtime,
                    NAME,
                    "host allocation policy changed during pattern extraction",
                )?;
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
        work.checkpoint(1).await?;
    }
    let width = width.unwrap_or(0);
    let shape = literal::ResultShape::new(text, width, cell_output).to_vec();
    let size = text
        .len
        .checked_mul(width)
        .ok_or_else(|| invalid("match array size exceeds platform limits"))?;
    require_unbounded_workspace(
        runtime,
        NAME,
        "host allocation policy changed during pattern extraction",
    )?;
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

#[cfg(test)]
#[test]
fn tall_extract_restricts_typed_pattern_arrays_to_one_row() {
    use crate::builtins::strings::core::pattern::pattern_builtin;
    use runmat_types::standard::PATTERN;
    use runmat_value::{ObjectArray, OutputListStorage, SharedShape};

    let pattern = futures::executor::block_on(pattern_builtin(None, Value::string("a"))).unwrap();
    let selectors = |shape| {
        Value::ObjectArray(
            ObjectArray::from_shared_storage_unbounded(
                PATTERN,
                OutputListStorage::shared_unbounded(vec![pattern.clone(), pattern.clone()]),
                SharedShape::new_unmanaged(shape),
            )
            .unwrap(),
        )
    };
    assert!(validate_tall_selector(&selectors(vec![1, 2])).is_ok());
    let error = validate_tall_selector(&selectors(vec![2, 1])).unwrap_err();
    assert_eq!(error.identifier(), Some("RunMat:extract:InvalidArgument"));
}
