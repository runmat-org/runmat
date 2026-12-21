use super::detection::{cleanup_has_missing, cleanup_row_mask};
use super::numeric::{is_missing_text, scalar_text, scalar_usize};
use super::*;

#[derive(Clone, Copy)]
pub(super) enum RemoveDim {
    Auto,
    Rows,
    Columns,
}

#[derive(Clone, Copy)]
pub(super) struct RemoveOptions {
    dim: RemoveDim,
    minimum: usize,
}

impl RemoveOptions {
    pub(super) fn parse(args: crate::call::FunctionArgumentView<'_>) -> BuiltinResult<Self> {
        let mut dim = RemoveDim::Auto;
        let mut minimum = 1;
        let mut idx = 0;
        while idx < args.len() {
            if let Some(text) = scalar_text(&args[idx])? {
                match text.to_ascii_lowercase().as_str() {
                    "minnummissing" => {
                        let threshold = args.get(idx + 1).ok_or_else(|| {
                            invalid_argument("rmmissing: MinNumMissing requires a value")
                        })?;
                        minimum = scalar_usize(threshold, "MinNumMissing")?;
                        idx += 2;
                        continue;
                    }
                    "dim" if idx + 1 < args.len() => {
                        dim = dim_from_value(&args[idx + 1])?;
                        idx += 2;
                        continue;
                    }
                    "dim" => return Err(invalid_argument("rmmissing: 'dim' requires a value")),
                    "rows" => {
                        dim = RemoveDim::Rows;
                        idx += 1;
                        continue;
                    }
                    "columns" | "cols" => {
                        dim = RemoveDim::Columns;
                        idx += 1;
                        continue;
                    }
                    other => {
                        return Err(invalid_argument(format!(
                            "rmmissing: unsupported option '{other}'"
                        )))
                    }
                }
            }
            if matches!(args[idx], Value::Num(_) | Value::Int(_)) {
                dim = dim_from_value(&args[idx])?;
                idx += 1;
                continue;
            }
            return Err(invalid_argument(format!(
                "rmmissing: unsupported option argument {:?}",
                args[idx]
            )));
        }
        Ok(Self { dim, minimum })
    }
}

pub(super) fn dim_from_value(value: &Value) -> BuiltinResult<RemoveDim> {
    match scalar_usize(value, "dimension")? {
        1 => Ok(RemoveDim::Rows),
        2 => Ok(RemoveDim::Columns),
        _ => Err(invalid_argument("dimension must be 1 or 2 for rmmissing")),
    }
}

pub(super) fn remove_missing_value(
    runtime: Option<&RuntimeContext>,
    value: Value,
    options: RemoveOptions,
) -> BuiltinResult<(Value, LogicalArray)> {
    let shape: &[usize] = match &value {
        Value::Tensor(t) => t.shape(),
        Value::StringArray(s) => s.shape(),
        Value::LogicalArray(l) => &l.shape,
        Value::Cell(c) => c.shape(),
        Value::CharArray(c) => &c.shape,
        Value::ComplexTensor(t) => t.shape(),
        _ => &[],
    };
    if shape.iter().skip(2).any(|&length| length != 1) {
        return Err(invalid_argument(
            "rmmissing: input must be a vector, a matrix or a table",
        ));
    }
    match value {
        Value::Object(object) if is_tabular_object(&object) => {
            remove_missing_table(runtime, object, options)
        }
        Value::Tensor(tensor) => remove_missing_tensor(tensor, options),
        Value::ComplexTensor(tensor) => remove_missing_complex(tensor, options),
        Value::StringArray(array) => remove_missing_string_array(array, options),
        Value::LogicalArray(array) => remove_missing_logical_array(array, options),
        Value::Cell(cell) => remove_missing_cell(cell, options),
        other => {
            if usize::from(cleanup_has_missing(&other)?) >= options.minimum {
                Ok((
                    empty_like(other)?,
                    LogicalArray::new(vec![1], vec![1, 1]).map_err(internal_error)?,
                ))
            } else {
                Ok((
                    other,
                    LogicalArray::new(vec![0], vec![1, 1]).map_err(internal_error)?,
                ))
            }
        }
    }
}

pub(super) fn remove_missing_table(
    runtime: Option<&RuntimeContext>,
    object: ObjectInstance,
    options: RemoveOptions,
) -> BuiltinResult<(Value, LogicalArray)> {
    let height = table_height(&object)?;
    let width = table_width(&object)?;
    let names = table_variable_names_from_object(&object)?;
    let variables = table_variables(&object)?;
    let remove_columns = matches!(options.dim, RemoveDim::Columns);
    if remove_columns {
        let mut keep_names = Vec::new();
        let mut removed = Vec::with_capacity(width);
        let mut keep_values = Vec::new();
        for name in &names {
            let value = variables
                .fields
                .get(name)
                .ok_or_else(|| internal_error(format!("table missing variable {name}")))?;
            let has_missing = cleanup_row_mask(value, height)?
                .iter()
                .filter(|&&flag| flag != 0)
                .count()
                >= options.minimum;
            removed.push(u8::from(has_missing));
            if !has_missing {
                keep_names.push(name.clone());
                keep_values.push(value.clone());
            }
        }
        let row_names = selected_row_names(&object, &(0..height).collect::<Vec<_>>())?;
        Ok((
            table_from_columns_like(runtime, &object, keep_names, keep_values, row_names, None)?,
            LogicalArray::new(removed, vec![1, width]).map_err(internal_error)?,
        ))
    } else {
        let mut counts = vec![0usize; height];
        for name in &names {
            if let Some(value) = variables.fields.get(name) {
                let mask = cleanup_row_mask(value, height)?;
                for row in 0..height {
                    if mask[row] != 0 {
                        counts[row] += 1;
                    }
                }
            }
        }
        let row_has_missing: Vec<u8> = counts
            .into_iter()
            .map(|n| u8::from(n >= options.minimum))
            .collect();
        let keep_rows: Vec<usize> = row_has_missing
            .iter()
            .enumerate()
            .filter_map(|(idx, flag)| (*flag == 0).then_some(idx))
            .collect();
        let mut values = Vec::with_capacity(names.len());
        for name in &names {
            let value = variables
                .fields
                .get(name)
                .ok_or_else(|| internal_error(format!("table missing variable {name}")))?;
            values.push(select_rows(value, &keep_rows)?);
        }
        let row_names = selected_row_names(&object, &keep_rows)?;
        Ok((
            table_from_columns_like(runtime, &object, names, values, row_names, Some(&keep_rows))?,
            LogicalArray::new(row_has_missing, vec![height, 1]).map_err(internal_error)?,
        ))
    }
}

// All dense arrays share one threshold and selection rule. Cell storage is
// row-major, so translate indices only at the storage boundary.
struct Selection {
    removed: LogicalArray,
    shape: Vec<usize>,
    columns: bool,
}
impl Selection {
    fn new(
        rows: usize,
        cols: usize,
        options: RemoveOptions,
        mut missing: impl FnMut(usize, usize) -> BuiltinResult<bool>,
    ) -> BuiltinResult<Self> {
        let columns = rows == 1 || (cols != 1 && matches!(options.dim, RemoveDim::Columns));
        let (outer, inner) = if columns { (cols, rows) } else { (rows, cols) };
        let mut removed = vec![0; outer];
        let mut retained = outer;
        for (i, flag) in removed.iter_mut().enumerate() {
            let mut needed = options.minimum;
            if needed <= inner {
                for j in 0..inner {
                    if needed == 0 {
                        break;
                    }
                    let (row, col) = if columns { (j, i) } else { (i, j) };
                    if missing(row, col)? {
                        needed -= 1
                    }
                }
            }
            if needed == 0 {
                *flag = 1;
                retained -= 1
            }
        }
        let (shape, mask) = if columns {
            (vec![rows, retained], vec![1, cols])
        } else {
            (vec![retained, cols], vec![rows, 1])
        };
        Ok(Self {
            removed: LogicalArray::new(removed, mask).map_err(internal_error)?,
            shape,
            columns,
        })
    }
    fn indices(
        &self,
        rows: usize,
        cols: usize,
        row_major: bool,
    ) -> impl Iterator<Item = usize> + '_ {
        (0..rows * cols).filter(move |&index| {
            let (row, col) = if row_major {
                (index / cols, index % cols)
            } else {
                (index % rows, index / rows)
            };
            self.removed.data[if self.columns { col } else { row }] == 0
        })
    }
}
pub(super) fn remove_missing_tensor(
    tensor: Tensor,
    options: RemoveOptions,
) -> BuiltinResult<(Value, LogicalArray)> {
    let (rows, cols) = (tensor.rows(), tensor.cols());
    let integer = tensor.integer_storage().is_some();
    let plan = Selection::new(rows, cols, options, |i, j| {
        Ok(!integer && tensor.get2(i, j).map_err(internal_error)?.is_nan())
    })?;
    if !plan.removed.data.contains(&1) {
        return Ok((Value::Tensor(tensor), plan.removed));
    }
    let indices: Vec<_> = plan.indices(rows, cols, false).collect();
    let storage = tensor
        .into_numeric_storage()
        .map_err(internal_error)?
        .gather(&indices)
        .map_err(internal_error)?;
    Ok((
        Value::Tensor(Tensor::from_numeric_storage(storage, plan.shape).map_err(internal_error)?),
        plan.removed,
    ))
}
fn remove_missing_complex(
    tensor: runmat_value::ComplexTensor,
    options: RemoveOptions,
) -> BuiltinResult<(Value, LogicalArray)> {
    let (rows, cols) = (tensor.rows(), tensor.cols());
    let plan = Selection::new(rows, cols, options, |i, j| {
        let (re, im) = tensor
            .numeric_value_at(i + j * rows)
            .ok_or_else(|| internal_error("invalid complex layout"))?;
        Ok(re.materialize_f64().is_nan() || im.materialize_f64().is_nan())
    })?;
    if !plan.removed.data.contains(&1) {
        return Ok((Value::ComplexTensor(tensor), plan.removed));
    }
    let indices: Vec<_> = plan.indices(rows, cols, false).collect();
    let storage = tensor
        .complex_storage()
        .gather(&indices)
        .map_err(internal_error)?;
    Ok((
        Value::ComplexTensor(
            runmat_value::ComplexTensor::from_complex_storage(storage, plan.shape)
                .map_err(internal_error)?,
        ),
        plan.removed,
    ))
}
fn remove_missing_string_array(
    array: StringArray,
    options: RemoveOptions,
) -> BuiltinResult<(Value, LogicalArray)> {
    let (rows, cols) = (array.rows(), array.cols());
    let plan = Selection::new(rows, cols, options, |i, j| {
        Ok(is_missing_text(&array.data()[i + j * rows]))
    })?;
    let out = plan
        .indices(rows, cols, false)
        .map(|i| array.data()[i].clone())
        .collect();
    Ok((
        Value::StringArray(
            StringArray::from_elements_unbounded(out, plan.shape).map_err(internal_error)?,
        ),
        plan.removed,
    ))
}
fn remove_missing_logical_array(
    array: LogicalArray,
    options: RemoveOptions,
) -> BuiltinResult<(Value, LogicalArray)> {
    let rows = array.shape.first().copied().unwrap_or(array.data.len());
    let cols = array.shape.get(1).copied().unwrap_or(1);
    let plan = Selection::new(rows, cols, options, |_, _| Ok(false))?;
    if options.minimum != 0 {
        return Ok((Value::LogicalArray(array), plan.removed));
    }
    Ok((
        Value::LogicalArray(LogicalArray::new(vec![], plan.shape).map_err(internal_error)?),
        plan.removed,
    ))
}
fn remove_missing_cell(
    cell: CellArray,
    options: RemoveOptions,
) -> BuiltinResult<(Value, LogicalArray)> {
    let (rows, cols) = (cell.rows, cell.cols);
    let plan = Selection::new(rows, cols, options, |i, j| {
        cleanup_has_missing(&cell.data()[i * cols + j])
    })?;
    let data = plan
        .indices(rows, cols, true)
        .map(|i| cell.data()[i].clone())
        .collect();
    Ok((
        Value::Cell(CellArray::new(data, plan.shape[0], plan.shape[1]).map_err(internal_error)?),
        plan.removed,
    ))
}
pub(super) fn empty_like(value: Value) -> BuiltinResult<Value> {
    match value {
        Value::Tensor(tensor) => {
            Tensor::new_with_dtype(Vec::new(), vec![0, 0], tensor.numeric_dtype())
                .map(Value::Tensor)
                .map_err(internal_error)
        }
        Value::StringArray(_) | Value::String(_) => StringArray::new(Vec::new(), vec![0, 0])
            .map(Value::StringArray)
            .map_err(internal_error),
        Value::Cell(_) => CellArray::new(Vec::new(), 0, 0)
            .map(Value::Cell)
            .map_err(internal_error),
        Value::Num(_) => Tensor::new(Vec::new(), vec![0, 0])
            .map(Value::Tensor)
            .map_err(internal_error),
        Value::Complex(_, _) => runmat_value::ComplexTensor::new(Vec::new(), vec![0, 0])
            .map(Value::ComplexTensor)
            .map_err(internal_error),
        Value::Bool(_) => LogicalArray::new(Vec::new(), vec![0, 0])
            .map(Value::LogicalArray)
            .map_err(internal_error),
        Value::Int(i) => Tensor::new_integer(
            runmat_value::IntegerStorage::from_scalar(i).zeros_like(0),
            vec![0, 0],
        )
        .map(Value::Tensor)
        .map_err(internal_error),
        _ => Ok(Value::output_list(Vec::new())),
    }
}
use crate::context::RuntimeContext;
