//! Feed the selected app renderer from the canonical table/matrix storage.

use super::*;
use crate::builtins::common::arg_tokens::scalar_keyword_eq;
use crate::builtins::plotting::{properties::select_graphics_property, state::app_table};
use crate::context::RuntimeContext;
use crate::execution::RootedValue;
use crate::RuntimeError;
use runmat_plot::plots::figure::{UiTablePresentation as Preview, UiTablePreviewText};

const BUILTIN: &str = "uitable";

pub(super) async fn try_create(
    runtime: Option<&RuntimeContext>,
    args: crate::call::FunctionArgumentView<'_>,
) -> BuiltinResult<Option<RootedValue>> {
    let positional = matches!(args.get(0), Some(Value::HandleObject(_)));
    let parent_value = if positional {
        args.get(0)
    } else {
        // Do not coerce or copy text while checking for an explicit parent.
        (0..args.len().saturating_sub(1))
            .step_by(2)
            .find(|&index| scalar_keyword_eq(&args[index], "Parent", BUILTIN).unwrap_or(false))
            .and_then(|index| args.get(index + 1))
    };
    let Some(parent_value) = parent_value else {
        return Ok(None);
    };
    let selection = match select_graphics_property(parent_value, BUILTIN)? {
        Some(selection) if app_table::accepts_parent_kind(selection.receiver().kind()) => selection,
        _ if positional => return Ok(None),
        _ => {
            return Err(invalid_argument(
                "uitable: Parent must be a live app figure or selected grid",
            ))
        }
    };
    let Some(parent) = app_table::capture_parent(runtime, selection)? else {
        return Ok(None);
    };
    let runtime = runtime.ok_or_else(|| {
        invalid_argument("uitable: a live app table requires a selected graphics session")
    })?;
    let work = app_table::CoordinateWork::admit(Some(runtime), BUILTIN)?;
    let first = if positional { 1 } else { 0 };
    if !(args.len() - first).is_multiple_of(2) {
        return Err(invalid_argument(
            "uitable: property names and values must be paired",
        ));
    }
    let mut data = None;
    let mut position = [20.0, 20.0, 400.0, 180.0];
    let mut seen_position = false;
    for index in (first..args.len()).step_by(2) {
        let (key, value) = (&args[index], &args[index + 1]);
        if !positional
            && scalar_keyword_eq(key, "Parent", BUILTIN)?
            && std::ptr::eq(parent_value, value)
        {
            continue;
        }
        if data.is_none() && scalar_keyword_eq(key, "Data", BUILTIN)? {
            data = Some(value);
        } else if !seen_position && scalar_keyword_eq(key, "Position", BUILTIN)? {
            let Value::Tensor(bounds) = value else {
                return Err(invalid_argument(
                    "uitable: Position must be a numeric row with four elements",
                ));
            };
            if bounds.shape() != [1, 4] {
                return Err(invalid_argument(
                    "uitable: Position must be a numeric row with four elements",
                ));
            }
            position = [0, 1, 2, 3].map(|index| {
                bounds
                    .numeric_value_at(index)
                    .expect("validated bounds shape")
                    .materialize_f64()
            });
            seen_position = true;
        } else {
            return Err(invalid_argument(
                "uitable: unsupported or duplicate live table property",
            ));
        }
    }
    if seen_position && app_table::is_grid_parent(&parent) {
        return Err(invalid_argument(
            "uitable: GridLayout controls the child's Position",
        ));
    }
    work.check()?;
    let data = data.cloned().unwrap_or_else(|| {
        Value::Cell(CellArray::new(Vec::new(), 0, 0).expect("empty cell array"))
    });
    app_table::create(runtime, &work, parent, data, |id, data| {
        project(id, position, data)
    })
    .await
    .map(Some)
}

/// The bounded preview of `data` for table `id`; also used when `set` replaces
/// a live table's Data.
pub(crate) fn project(id: u32, position: [f64; 4], data: &Value) -> BuiltinResult<Preview> {
    if let Some((object, fields)) = live_table_columns(data)? {
        return project_table(id, position, object, fields);
    }
    let [height, width] = matrix_shape(data)?;
    let labels = (0..width.min(Preview::MAX_COLUMNS))
        .map(|col| (col + 1).to_string())
        .collect();
    preview(id, position, height, width, labels, |row, col| {
        let index = col
            .checked_mul(height)
            .and_then(|offset| offset.checked_add(row))
            .ok_or_else(unsupported)?;
        matrix_cell(data, index)
    })
}

/// Borrow the exact Data column order, independent of preview truncation.
/// The variable storage keys are the column names, checked in order against
/// the declared VariableNames.
pub(crate) fn live_table_columns(
    data: &Value,
) -> BuiltinResult<Option<(&ObjectInstance, &StructValue)>> {
    let Value::Object(object) = data else {
        return Ok(None);
    };
    if !object.is_class(TABLE_CLASS)
        || object.selected_class().is_some()
        || object.has_native_payload()
    {
        return Ok(None);
    }
    let fields = table_variables_ref(object)?.ok_or_else(unsupported)?;
    let Some(Value::Struct(properties)) = object.property(TABLE_PROPERTIES_FIELD) else {
        return Err(unsupported());
    };
    let Some(names) = properties
        .fields
        .get(VARIABLE_NAMES)
        .and_then(crate::builtins::table::object::TextList::read)
    else {
        return Err(unsupported());
    };
    if names.len() != fields.fields.len()
        || !fields
            .fields
            .keys()
            .enumerate()
            .all(|(index, key)| names.matches(index, key))
    {
        return Err(unsupported());
    }
    Ok(Some((object, fields)))
}

fn project_table(
    id: u32,
    position: [f64; 4],
    object: &ObjectInstance,
    fields: &StructValue,
) -> BuiltinResult<Preview> {
    let height = table_height(object)?;
    let width = fields.fields.len();
    let mut labels = Vec::new();
    let mut columns = Vec::new();
    for (name, column) in fields.fields.iter().take(Preview::MAX_COLUMNS) {
        if matrix_shape(column)? != [height, 1] {
            return Err(invalid_argument(
                "uitable: the live table preview requires scalar values per variable row",
            ));
        }
        labels.push(bounded_text(name));
        columns.push(column);
    }
    preview(id, position, height, width, labels, |row, col| {
        matrix_cell(columns[col], row)
    })
}

fn preview(
    id: u32,
    position: [f64; 4],
    height: usize,
    width: usize,
    labels: Vec<String>,
    cell: impl Fn(usize, usize) -> BuiltinResult<UiTablePreviewText>,
) -> BuiltinResult<Preview> {
    let mut rows = Vec::new();
    for row in 0..height.min(Preview::MAX_DATA_ROWS) {
        let mut values = Vec::new();
        for col in 0..labels.len() {
            values.push(cell(row, col)?);
        }
        rows.push(values);
    }
    Preview::from_cell_previews(id, position, height, width, labels, rows).map_err(invalid_argument)
}

fn matrix_shape(value: &Value) -> BuiltinResult<[usize; 2]> {
    let shape = match value {
        Value::Tensor(tensor) => tensor.shape(),
        Value::LogicalArray(array) => array.shape.as_slice(),
        Value::StringArray(array) => array.shape(),
        Value::Cell(cell) => cell.shape(),
        Value::Num(_) | Value::Int(_) | Value::Bool(_) | Value::String(_) => return Ok([1, 1]),
        _ => return Err(unsupported()),
    };
    match shape {
        [height, width, tail @ ..] if tail.iter().all(|&extent| extent == 1) => {
            Ok([*height, *width])
        }
        [height] => Ok([*height, 1]),
        _ => Err(unsupported()),
    }
}

fn matrix_cell(value: &Value, index: usize) -> BuiltinResult<UiTablePreviewText> {
    match value {
        Value::Tensor(tensor) => tensor
            .numeric_value_at(index)
            .map(|number| {
                if let Some(integer) = number.into_int_value() {
                    integer.decimal_string()
                } else {
                    number.materialize_f64().to_string()
                }
            })
            .map(UiTablePreviewText::from)
            .ok_or_else(unsupported),
        Value::StringArray(array) => array
            .data()
            .get(index)
            .map(|text| UiTablePreviewText::from_literal(text.as_str().unwrap_or("<missing>")))
            .ok_or_else(unsupported),
        Value::LogicalArray(array) => array
            .data
            .get(index)
            .map(|&state| (state != 0).to_string())
            .map(UiTablePreviewText::from)
            .ok_or_else(unsupported),
        Value::Cell(array) => scalar_cell(array.get_column_major(index).ok_or_else(unsupported)?),
        scalar if index == 0 => scalar_cell(scalar),
        _ => Err(unsupported()),
    }
}

fn scalar_cell(value: &Value) -> BuiltinResult<UiTablePreviewText> {
    Ok(match value {
        Value::Num(number) => number.to_string().into(),
        Value::Int(integer) => integer.decimal_string().into(),
        Value::Bool(logical) => logical.to_string().into(),
        Value::String(text) => {
            UiTablePreviewText::from_literal(text.as_str().unwrap_or("<missing>"))
        }
        Value::CharArray(text) if matches!(text.shape(), [1, _] | [0, 0]) => {
            UiTablePreviewText::from_utf16(text.data())
                .map_err(|_| invalid_argument("uitable: invalid UTF-16 cell text"))?
        }
        _ => return Err(unsupported()),
    })
}

fn bounded_text(text: &str) -> String {
    let mut end = text.len().min(Preview::MAX_TEXT_BYTES);
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    text[..end].to_owned()
}

fn unsupported() -> RuntimeError {
    invalid_argument("uitable: this Data value has no supported live table projection")
}

#[cfg(test)]
#[test]
fn live_table_projection_keeps_exact_integers_and_caps_padding_and_geometry() {
    const HEIGHT: usize = 25;
    const WIDTH: usize = 10;
    let mut cells = vec![0_u64; HEIGHT * WIDTH];
    cells[HEIGHT + 2] = u64::MAX;
    let data = Value::Tensor(
        Tensor::new_integer(
            runmat_value::IntegerStorage::U64(cells),
            vec![HEIGHT, WIDTH],
        )
        .unwrap(),
    );
    let bounds = [20.0, 20.0, 400.0, 180.0];
    let display = project(0, bounds, &data).unwrap();
    assert_eq!(
        (display.total_rows(), display.total_columns()),
        (HEIGHT, WIDTH)
    );
    // Every row is carried; the host paints a scrolled window of them.
    assert_eq!(display.rows().len(), HEIGHT);
    assert_eq!(display.rows()[HEIGHT - 1][0], "0");
    assert_eq!(display.columns().len(), Preview::MAX_COLUMNS);
    assert_eq!(display.rows()[2][1], u64::MAX.to_string());
    assert!(project(1, [0.0, 0.0, f64::MAX, 180.0], &data).is_err());
    let long = "é".repeat(1000);
    assert_eq!(bounded_text(&long).len(), Preview::MAX_TEXT_BYTES);
    assert!(long.starts_with(&bounded_text(&long)));
    let long = format!("start {} suffix🧪", "é".repeat(500));
    let text = Value::Cell(
        CellArray::new(
            vec![
                Value::from(long.as_str()),
                Value::CharArray(CharArray::new_row(&long)),
            ],
            2,
            1,
        )
        .unwrap(),
    );
    let projected = project(0, bounds, &text).unwrap();
    for row in 0..2 {
        assert!(long.starts_with(projected.rows()[row][0].as_str()));
        let tail = projected.cell_text_tail(row, 0).unwrap();
        assert!(tail.len() <= Preview::MAX_TEXT_BYTES);
        assert!(long.ends_with(tail));
        assert!(tail.ends_with("suffix🧪"));
    }

    let table = table_from_columns(
        vec!["Amount".into()],
        vec![Value::Int(runmat_value::IntValue::U64(u64::MAX))],
    )
    .unwrap();
    let projection = project(2, bounds, &table).unwrap();
    assert_eq!(
        projection.columns().first().map(String::as_str),
        Some("Amount")
    );
    assert_eq!(projection.rows()[0][0], u64::MAX.to_string());
}
