use super::*;
use runmat_builtins::ARRAY2TABLE_GPU_INPUT_EXTENSION;
use runmat_macros::runtime_builtin;
const BUILTIN_NAME: &str = "array2table";

fn conversion_names(width: usize, argument_count: usize) -> Vec<String> {
    match input_argument_name(0, argument_count) {
        Some(prefix) => (1..=width).map(|i| format!("{prefix}{i}")).collect(),
        None => generated_variable_names(width),
    }
}

#[runtime_builtin(
    name = "array2table",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::table::builtins::conversions::constructors"
)]
pub(crate) async fn array2table_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    value: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    if matches!(value, Value::GpuTensor(_)) {
        crate::compatibility::ensure_builtin_extension_enabled(
            &ARRAY2TABLE_GPU_INPUT_EXTENSION,
            BUILTIN_NAME,
        )?;
    }
    let value = gather_retained_value(&value, runtime.as_ref()).await?;
    let rest = gather_retained_values(&rest, runtime.as_ref()).await?;
    let mut options = parse_array2table_options(rest.view())?;
    let height = value_row_count(&value)?;
    let columns = split_value_columns(value)?;
    if columns.is_empty() && height != 0 {
        crate::context::host_allocation::require_unbounded_workspace(
            runtime.as_ref(),
            "array2table",
            "empty-width default table metadata requires an unrestricted workspace",
        )?;
    }
    let names = options
        .variable_names
        .unwrap_or_else(|| conversion_names(columns.len(), rest.len() + 1));
    validate_array2table_names(
        &names,
        &mut options.row_names,
        options.dimension_names.as_deref(),
    )?;
    let table = table_from_columns_with_class_and_height(
        TABLE_CLASS,
        names,
        columns,
        options.row_names,
        Some(height),
    )?;
    apply_array2table_dimension_names(runtime.as_ref(), table, options.dimension_names)
}

fn apply_array2table_dimension_names(
    runtime: Option<&crate::context::RuntimeContext>,
    mut table: Value,
    dimension_names: Option<Vec<String>>,
) -> BuiltinResult<Value> {
    let Some(dimension_names) = dimension_names else {
        return Ok(table);
    };
    let Value::Object(object) = &mut table else {
        return Err(invalid_variable(
            "array2table: internal table construction failed",
        ));
    };
    set_table_dimension_names(runtime, object, dimension_names, "array2table")?;
    Ok(table)
}

// Both conversions form a table variable from a sequence of row values.
// Keep heterogeneous or ragged values in their original cells.
fn column_from_rows(values: Vec<Value>) -> BuiltinResult<Value> {
    let rows = values.len();
    if let Some(column) = compatible_integer_column(&values, rows)? {
        return Ok(column);
    }
    let row_kind = |value: &Value| match value {
        Value::Num(_) => Some((0, 1)),
        Value::Tensor(t)
            if t.integer_storage().is_none() && t.shape().len() <= 2 && t.rows() == 1 =>
        {
            Some((0, t.cols()))
        }
        Value::Bool(_) => Some((1, 1)),
        Value::String(_) => Some((2, 1)),
        _ => None,
    };
    if let Some(kind) = values.first().and_then(row_kind) {
        if values.iter().all(|v| row_kind(v) == Some(kind)) {
            return crate::builtins::array::shape::vertcat::concatenate_host_values(values);
        }
    }
    CellArray::new(values, rows, 1)
        .map(Value::Cell)
        .map_err(invalid_variable)
}

#[runtime_builtin(
    name = "cell2table",
    context = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::table::builtins::conversions::constructors"
)]
pub(crate) async fn cell2table_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    value: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    let rest = gather_retained_values(&rest, runtime.as_ref()).await?;
    let options = parse_table_options(rest.view(), "cell2table")?;
    let Value::Cell(cell) = value else {
        return Err(invalid_argument("cell2table: expected cell array input"));
    };
    if cell.shape.len() > 2 {
        return Err(invalid_argument(
            "cell2table: C must be a two-dimensional cell array",
        ));
    }
    if cell.cols == 0 && cell.rows != 0 {
        crate::context::host_allocation::require_unbounded_workspace(
            runtime.as_ref(),
            "cell2table",
            "empty-width default table metadata requires an unrestricted workspace",
        )?;
    }
    let mut columns = Vec::with_capacity(cell.cols);
    for col in 0..cell.cols {
        let mut data = Vec::with_capacity(cell.rows);
        for row in 0..cell.rows {
            data.push(cell.get(row, col).map_err(invalid_index)?);
        }
        columns.push(column_from_rows(data)?);
    }
    let names = options
        .variable_names
        .unwrap_or_else(|| conversion_names(columns.len(), rest.len() + 1));
    table_from_columns_with_class_and_height(
        TABLE_CLASS,
        names,
        columns,
        options.row_names,
        Some(cell.rows),
    )
}

#[runtime_builtin(
    name = "struct2table",
    context = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::table::builtins::conversions::constructors"
)]
pub(crate) async fn struct2table_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    value: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    let value = gather_retained_value(&value, runtime.as_ref()).await?;
    let rest = gather_retained_values(&rest, runtime.as_ref()).await?;
    let options = parse_struct2table_options(rest.view())?;
    match value {
        Value::Struct(st) => {
            let mut names = Vec::with_capacity(st.fields.len());
            let mut columns = Vec::with_capacity(st.fields.len());
            for (name, value) in st.into_fields_unbounded() {
                names.push(name);
                if options.as_array && value_row_count(&value)? != 1 {
                    columns.push(Value::Cell(
                        CellArray::new(vec![value], 1, 1).map_err(invalid_variable)?,
                    ));
                } else {
                    columns.push(value);
                }
            }
            let names = options.table.variable_names.unwrap_or(names);
            table_from_columns_with_properties(names, columns, options.table.row_names)
        }
        Value::StructArray(array) => {
            let field_names = array
                .field_names()
                .map(ToOwned::to_owned)
                .collect::<Vec<_>>();
            let mut columns = Vec::with_capacity(field_names.len());
            for name in &field_names {
                let values = array
                    .field_values(name)
                    .ok_or_else(|| invalid_variable("structure array field is missing"))?
                    .to_vec();
                columns.push(column_from_rows(values)?);
            }
            let names = options.table.variable_names.unwrap_or(field_names);
            table_from_columns_with_properties(names, columns, options.table.row_names)
        }
        other => Err(invalid_argument(format!(
            "struct2table: expected struct or struct array, got {__vt_other}",
            __vt_other = crate::value_text!(other)
        ))),
    }
}
