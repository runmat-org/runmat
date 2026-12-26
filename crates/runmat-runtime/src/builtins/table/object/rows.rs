use super::*;

use crate::builtins::common::integer_conversion::{IntegerClass, IntegerClassExt};
use crate::builtins::common::shape::stored_dimensions_borrowed;
use crate::indexing::{plan, value as indexing};

pub(super) const ZONED_ROW_FIELDS: &[&str] = &[
    runmat_types::standard::DATETIME_INSTANT_SECONDS_PROPERTY,
    runmat_types::standard::DATETIME_INSTANT_NANOS_PROPERTY,
];

pub(crate) fn selected_row_names(
    object: &ObjectInstance,
    rows: &[usize],
) -> BuiltinResult<Option<Vec<String>>> {
    let props = table_public_properties(object)?;
    let Some(value) = props.fields.get(ROW_NAMES) else {
        return Ok(None);
    };
    let names = text_list_names(value, ROW_NAMES)?;
    if names.is_empty() {
        return Ok(None);
    }
    Ok(Some(
        rows.iter()
            .filter_map(|row| names.get(*row).cloned())
            .collect(),
    ))
}

pub(super) fn selected_row_times(
    runtime: Option<&crate::context::RuntimeContext>,
    object: &ObjectInstance,
    rows: &[usize],
) -> BuiltinResult<Option<Value>> {
    let Some(row_times) = timetable_row_times(object)? else {
        return Ok(None);
    };
    select_rows_in_context(runtime, &row_times, rows).map(Some)
}

pub(crate) fn value_row_count(value: &Value) -> BuiltinResult<usize> {
    match value {
        Value::Tensor(tensor) => Ok(tensor.rows()),
        Value::SparseTensor(tensor) => Ok(tensor.rows),
        Value::GpuTensor(handle) => Ok(handle.shape().first().copied().unwrap_or(1)),
        Value::ComplexTensor(tensor) => Ok(tensor.rows()),
        Value::StringArray(array) => Ok(array.rows()),
        Value::LogicalArray(array) => Ok(array.shape.first().copied().unwrap_or(array.data.len())),
        Value::Cell(cell) => Ok(cell.rows),
        Value::CharArray(array) => Ok(array.rows),
        Value::StructArray(array) => Ok(array.shape().first().copied().unwrap_or(1)),
        Value::ObjectArray(array) => Ok(array.shape().first().copied().unwrap_or(1)),
        Value::Object(obj) if obj.is_class(runmat_types::standard::DATETIME) => {
            if obj.selected_class().is_some() || obj.has_native_payload() {
                return Err(invalid_variable(
                    "table: datetime row geometry requires built-in storage",
                ));
            }
            // Geometry does not select or convert any instants. Keep the same
            // absolute-time backing for the column and its clipped successor.
            match runmat_value::zoned_datetime::ZonedArray::from_object(obj)
                .map_err(invalid_variable)?
            {
                Some(instants) => Ok(instants.shape().first().copied().unwrap_or(1)),
                None => {
                    temporal_component_rows(obj.property(runmat_builtins::DATETIME_SERIAL_PROPERTY))
                }
            }
        }
        Value::Object(obj) if obj.is_class(runmat_types::standard::DURATION) => {
            temporal_component_rows(obj.property(runmat_builtins::DURATION_DAYS_PROPERTY))
        }
        Value::Object(obj) if obj.is_class(runmat_types::standard::CALENDAR_DURATION) => {
            temporal_component_rows(obj.property(runmat_builtins::CALENDAR_MONTHS_PROPERTY))
        }
        Value::Object(obj) if obj.is_class(CATEGORICAL_CLASS) => categorical_row_count(obj),
        Value::Object(obj) if is_tabular_class(obj) => table_height(obj),
        _ => Ok(1),
    }
}

fn temporal_component_rows(value: Option<&Value>) -> BuiltinResult<usize> {
    match value {
        Some(Value::Tensor(value)) => Ok(value.rows()),
        Some(Value::Num(_)) => Ok(1),
        _ => Err(invalid_variable(
            "table: temporal row geometry requires numeric scalar or tensor component storage",
        )),
    }
}

pub(crate) fn select_rows(value: &Value, rows: &[usize]) -> BuiltinResult<Value> {
    select_rows_in_context(None, value, rows)
}

/// Reads whole rows of an array of any rank through the canonical index plan.
fn select_rows_with_plan(
    runtime: Option<&crate::context::RuntimeContext>,
    value: &Value,
    rows: &[usize],
) -> BuiltinResult<Value> {
    let source = stored_dimensions_borrowed(value);
    let plan = plan::build_row_selection_plan(runtime, source.as_slice(), rows)?;
    indexing::read_with_plan_in_context(runtime, value.clone(), &plan)
}

pub(crate) fn select_rows_in_context(
    runtime: Option<&crate::context::RuntimeContext>,
    value: &Value,
    rows: &[usize],
) -> BuiltinResult<Value> {
    if let Some(fields) = temporal_row_fields(value) {
        return select_temporal_rows(runtime, value, rows, fields);
    }
    // Dense legacy gathers below allocate ordinary index/shape/value vectors.
    // Finite calls use the canonical admitted row plan and typed read owner.
    if matches!(
        value,
        Value::Tensor(_)
            | Value::ComplexTensor(_)
            | Value::StringArray(_)
            | Value::CharArray(_)
            | Value::LogicalArray(_)
            | Value::Cell(_)
    ) {
        let managed =
            crate::context::host_allocation::HostAllocationReceipt::capture_owner(runtime)
                .map_err(|cause| {
                    crate::context::host_allocation::host_allocation_runtime_error(
                        runtime,
                        "RunMat:table:HostAllocation",
                        "row selection authority failed",
                        cause,
                    )
                })?;
        if managed.is_some() {
            let shape = stored_dimensions_borrowed(value);
            let plan = plan::build_row_selection_plan(runtime, shape.as_slice(), rows)?;
            let selected = indexing::read_with_plan_in_context(runtime, value.clone(), &plan)?;
            managed
                .as_ref()
                .expect("selected managed owner")
                .check(runtime.expect("managed context"))
                .map_err(|cause| {
                    crate::context::host_allocation::host_allocation_runtime_error(
                        runtime,
                        "RunMat:table:HostAllocation",
                        "row selection authority changed",
                        cause,
                    )
                })?;
            return Ok(selected);
        }
    }
    match value {
        Value::SparseTensor(_)
        | Value::StructArray(_)
        | Value::ObjectArray(_)
        | Value::GpuTensor(_) => select_rows_with_plan(runtime, value, rows),
        Value::StringArray(array) if array.shape().len() > 2 => {
            select_rows_with_plan(runtime, value, rows)
        }
        Value::Cell(cell) if cell.shape.len() > 2 => select_rows_with_plan(runtime, value, rows),
        Value::Tensor(tensor) => {
            let source_rows = tensor.shape().first().copied().unwrap_or(1);
            let lanes = tensor.len().checked_div(source_rows).unwrap_or(0);
            let mut indices = Vec::with_capacity(rows.len() * lanes);
            for lane in 0..lanes {
                for &row in rows {
                    if row >= source_rows {
                        return Err(invalid_index(
                            "table: numeric variable row index out of bounds",
                        ));
                    }
                    indices.push(row + lane * source_rows);
                }
            }
            let mut shape = tensor.shape().to_vec();
            if shape.is_empty() {
                shape = vec![rows.len(), 1];
            } else {
                shape[0] = rows.len();
            }
            let storage = tensor
                .clone()
                .into_numeric_storage()
                .map_err(invalid_variable)?
                .gather(&indices)
                .map_err(invalid_variable)?;
            Tensor::from_numeric_storage(storage, shape)
                .map(Value::Tensor)
                .map_err(invalid_variable)
        }
        Value::ComplexTensor(tensor) => {
            let source_rows = tensor.shape().first().copied().unwrap_or(1);
            let lanes = tensor.len().checked_div(source_rows).unwrap_or(0);
            let mut indices = Vec::with_capacity(rows.len() * lanes);
            for lane in 0..lanes {
                for &row in rows {
                    if row >= source_rows {
                        return Err(invalid_index(
                            "table: complex variable row index out of bounds",
                        ));
                    }
                    indices.push(row + lane * source_rows);
                }
            }
            let mut shape = tensor.shape().to_vec();
            if shape.is_empty() {
                shape = vec![rows.len(), 1];
            } else {
                shape[0] = rows.len();
            }
            let storage = match tensor.complex_storage() {
                runmat_value::ComplexStorage::F64(values) => runmat_value::ComplexStorage::F64(
                    indices
                        .iter()
                        .map(|&index| {
                            values.get(index).copied().ok_or_else(|| {
                                invalid_index("table: complex variable row index out of bounds")
                            })
                        })
                        .collect::<BuiltinResult<Vec<_>>>()?
                        .into(),
                ),
                runmat_value::ComplexStorage::F32(values) => runmat_value::ComplexStorage::F32(
                    indices
                        .iter()
                        .map(|&index| {
                            values.get(index).copied().ok_or_else(|| {
                                invalid_index("table: complex variable row index out of bounds")
                            })
                        })
                        .collect::<BuiltinResult<Vec<_>>>()?
                        .into(),
                ),
                runmat_value::ComplexStorage::Integer(storage) => {
                    runmat_value::ComplexStorage::Integer(
                        runmat_value::IntegerComplexStorage::new(
                            storage
                                .real()
                                .reorder(|values| {
                                    indices
                                        .iter()
                                        .map(|&index| {
                                            values.get(index).cloned().ok_or_else(|| {
                                                "table: complex variable row index out of bounds"
                                                    .to_string()
                                            })
                                        })
                                        .collect()
                                })
                                .map_err(invalid_variable)?,
                            storage
                                .imag()
                                .reorder(|values| {
                                    indices
                                        .iter()
                                        .map(|&index| {
                                            values.get(index).cloned().ok_or_else(|| {
                                                "table: complex variable row index out of bounds"
                                                    .to_string()
                                            })
                                        })
                                        .collect()
                                })
                                .map_err(invalid_variable)?,
                        )
                        .map_err(invalid_variable)?,
                    )
                }
            };
            ComplexTensor::from_complex_storage(storage, shape)
                .map(Value::ComplexTensor)
                .map_err(invalid_variable)
        }
        Value::StringArray(array) => {
            let cols = array.cols();
            let mut data = Vec::with_capacity(rows.len() * cols);
            for col in 0..cols {
                for &row in rows {
                    let idx = row + col * array.rows();
                    data.push(array.data().get(idx).cloned().ok_or_else(|| {
                        invalid_index("table: string variable row index out of bounds")
                    })?);
                }
            }
            StringArray::from_elements_unbounded(data, vec![rows.len(), cols])
                .map(Value::StringArray)
                .map_err(invalid_variable)
        }
        Value::CharArray(array) => {
            let mut data = Vec::with_capacity(rows.len() * array.cols);
            for &row in rows {
                if row >= array.rows {
                    return Err(invalid_index(
                        "table: char variable row index out of bounds",
                    ));
                }
                let start = row * array.cols;
                data.extend_from_slice(&array.data()[start..start + array.cols]);
            }
            CharArray::from_code_units(data, rows.len(), array.cols)
                .map(Value::CharArray)
                .map_err(invalid_variable)
        }
        Value::LogicalArray(array) => {
            let source_rows = array.shape.first().copied().unwrap_or(array.data.len());
            let lanes = array.data.len().checked_div(source_rows).unwrap_or(0);
            let mut data = Vec::with_capacity(rows.len() * lanes);
            for lane in 0..lanes {
                for &row in rows {
                    let idx = row + lane * source_rows;
                    data.push(*array.data.get(idx).ok_or_else(|| {
                        invalid_index("table: logical variable row index out of bounds")
                    })?);
                }
            }
            let mut shape = array.shape.to_vec();
            if shape.is_empty() {
                shape = vec![rows.len(), 1];
            } else {
                shape[0] = rows.len();
            }
            LogicalArray::new(data, shape)
                .map(Value::LogicalArray)
                .map_err(invalid_variable)
        }
        Value::Cell(cell) => {
            let mut data = Vec::with_capacity(rows.len() * cell.cols);
            for &row in rows {
                for col in 0..cell.cols {
                    data.push(cell.get(row, col).map_err(invalid_index)?);
                }
            }
            CellArray::new(data, rows.len(), cell.cols)
                .map(Value::Cell)
                .map_err(invalid_variable)
        }
        Value::Object(obj) if obj.is_class(CATEGORICAL_CLASS) => {
            select_categorical_rows(runtime, obj, rows)
        }
        _ if rows.len() == 1 && rows[0] == 0 => Ok(value.clone()),
        Value::Complex(..) if rows.is_empty() => ComplexTensor::new(Vec::new(), vec![0, 1])
            .map(Value::ComplexTensor)
            .map_err(invalid_variable),
        Value::Num(_) | Value::Int(_) | Value::Bool(_) | Value::String(_) if rows.is_empty() => {
            let plan = plan::build_row_selection_plan(runtime, &[1, 1], rows)?;
            indexing::read_with_plan_in_context(runtime, value.clone(), &plan)
        }
        other => Err(invalid_variable(format!(
            "table: row selection unsupported for variable {__vt_other}",
            __vt_other = crate::value_text!(other)
        ))),
    }
}

pub(in crate::builtins::table) fn temporal_row_fields(
    value: &Value,
) -> Option<&'static [&'static str]> {
    use runmat_types::standard;
    let Value::Object(object) = value else {
        return None;
    };
    if object.is_class(standard::DATETIME) {
        Some(&[runmat_builtins::DATETIME_SERIAL_PROPERTY])
    } else if object.is_class(standard::DURATION) {
        Some(&[runmat_builtins::DURATION_DAYS_PROPERTY])
    } else if object.is_class(standard::CALENDAR_DURATION) {
        Some(&[
            runmat_builtins::CALENDAR_MONTHS_PROPERTY,
            runmat_builtins::CALENDAR_DAYS_PROPERTY,
        ])
    } else {
        None
    }
}

/// Slice all declared temporal components against one admitted plan, then
/// publish their values together while retaining the receiver's metadata.
fn select_temporal_rows(
    runtime: Option<&crate::context::RuntimeContext>,
    value: &Value,
    rows: &[usize],
    fields: &[&str],
) -> BuiltinResult<Value> {
    use crate::execution::RootedValue;
    let owner = plan::admission::Owner::new(runtime)?;
    let source = RootedValue::in_optional_context(value.clone(), runtime)?;
    let Value::Object(object) = source.value() else {
        unreachable!("temporal object selected by its declared class")
    };
    let zoned =
        runmat_value::zoned_datetime::ZonedArray::from_object(object).map_err(invalid_variable)?;
    let fields = if zoned.is_some() {
        ZONED_ROW_FIELDS
    } else {
        fields
    };
    let component = |name: &str| match object.property(name) {
        Some(value @ (Value::Int(_) | Value::Tensor(_))) if zoned.is_some() => Ok(value),
        Some(value @ Value::Num(_)) => Ok(value),
        Some(value @ Value::Tensor(tensor)) if tensor.integer_storage().is_none() => Ok(value),
        _ => Err(invalid_variable(format!(
            "table: invalid temporal component '{name}'"
        ))),
    };
    let shape = stored_dimensions_borrowed(component(fields[0])?);
    for &field in fields {
        if stored_dimensions_borrowed(component(field)?).as_slice() != shape.as_slice() {
            return Err(invalid_variable(
                "table: temporal components have different shapes",
            ));
        }
    }
    let plan = plan::build_row_selection_plan(runtime, shape.as_slice(), rows)?;
    let mut values: [Option<RootedValue>; 2] = [None, None];
    for (index, &field) in fields.iter().enumerate() {
        let selected =
            indexing::read_with_plan_in_context(runtime, component(field)?.clone(), &plan)?;
        values[index] = Some(RootedValue::in_optional_context(selected, runtime)?);
        owner.check()?;
    }
    let mut destination = object.clone();
    crate::execution::object::replacement::replace_properties(
        runtime,
        &mut destination,
        fields.iter().enumerate().map(|(index, field)| {
            (
                *field,
                values[index].as_ref().expect("selected component").value(),
            )
        }),
        |message, cause| {
            crate::context::host_allocation::host_allocation_runtime_error(
                runtime,
                "RunMat:table:HostAllocation",
                message,
                cause,
            )
        },
        invalid_variable,
    )?;
    owner.check()?;
    Ok(Value::Object(destination))
}

pub(super) fn assign_rows(mut current: Value, rows: &[usize], rhs: Value) -> BuiltinResult<Value> {
    if value_row_count(&rhs)? != rows.len() {
        return Err(invalid_variable(
            "table: assignment row count must match selected row count",
        ));
    }
    let replacing_all_rows = rows.len() == value_row_count(&current)?;
    match (&mut current, rhs) {
        (Value::Tensor(target), Value::Tensor(source)) => {
            if target.cols() != source.cols() {
                return Err(invalid_variable(
                    "table: tensor assignment column count mismatch",
                ));
            }
            let target_rows = target.rows();
            let target_cols = target.cols();
            for col in 0..target_cols {
                for (src_row, &dst_row) in rows.iter().enumerate() {
                    let source_index = src_row + col * source.rows();
                    let target_index = dst_row + col * target_rows;
                    let value = source.numeric_value_at(source_index).ok_or_else(|| {
                        invalid_index("table: source numeric storage is inconsistent")
                    })?;
                    target
                        .set_numeric_assignment_at(target_index, value)
                        .map_err(invalid_variable)?;
                }
            }
            Ok(current)
        }
        (_, source) if replacing_all_rows => Ok(source),
        _ => Err(invalid_variable(
            "table: assignment for this variable type requires replacing all rows",
        )),
    }
}

pub(super) fn concatenate_numeric_columns(values: &[&Value]) -> BuiltinResult<Value> {
    let rows = values
        .first()
        .and_then(|value| match value {
            Value::Tensor(t) => Some(t.rows()),
            _ => None,
        })
        .unwrap_or(0);
    let cols = values
        .iter()
        .map(|value| match value {
            Value::Tensor(t) => Ok(t.cols()),
            _ => Err(invalid_variable("table: expected numeric variable")),
        })
        .collect::<BuiltinResult<Vec<_>>>()?;
    let total_cols: usize = cols.iter().sum();
    let typed_prototype = values.iter().find_map(|value| match value {
        Value::Tensor(tensor) => tensor.integer_storage(),
        _ => None,
    });
    if let Some(prototype) = typed_prototype {
        let target = IntegerClass::from_storage(prototype);
        let mut exact = Vec::with_capacity(rows * total_cols);
        for value in values {
            let Value::Tensor(tensor) = value else {
                unreachable!("numeric columns were validated above");
            };
            for col in 0..tensor.cols() {
                for row in 0..rows {
                    let index = row + col * tensor.rows();
                    let value = match tensor.integer_storage() {
                        Some(storage) => {
                            target.cast_int(&storage.value_at(index).ok_or_else(|| {
                                invalid_index("table: integer column row index out of bounds")
                            })?)
                        }
                        None => target.cast_scalar(tensor.get2(row, col).map_err(invalid_index)?),
                    };
                    exact.push(value);
                }
            }
        }
        return Tensor::new_integer(target.storage(exact), vec![rows, total_cols])
            .map(Value::Tensor)
            .map_err(invalid_variable);
    }
    let mut data = Vec::with_capacity(rows * total_cols);
    let output_dtype = if values.iter().any(|value| {
        matches!(value, Value::Tensor(tensor) if tensor.numeric_dtype() == NumericDType::F32)
    }) {
        NumericDType::F32
    } else {
        NumericDType::F64
    };
    for value in values {
        let Value::Tensor(tensor) = value else {
            return Err(invalid_variable("table: expected numeric variable"));
        };
        for col in 0..tensor.cols() {
            for row in 0..rows {
                data.push(tensor.get2(row, col).map_err(invalid_index)?);
            }
        }
    }
    Tensor::new_with_dtype(data, vec![rows, total_cols], output_dtype)
        .map(Value::Tensor)
        .map_err(invalid_variable)
}

#[cfg(test)]
mod tests;
