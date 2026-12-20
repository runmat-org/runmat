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
        // A one-row variable can be stored as a scalar. Empty and repeated
        // selections still have to retain its class and column dimension.
        Value::Num(_) | Value::Int(_) | Value::Bool(_) | Value::String(_) | Value::Struct(_)
            if rows == [0] =>
        {
            Ok(value.clone())
        }
        Value::Num(_)
        | Value::Int(_)
        | Value::Bool(_)
        | Value::String(_)
        | Value::Struct(_)
        | Value::SparseTensor(_)
        | Value::StructArray(_)
        | Value::ObjectArray(_)
        | Value::GpuTensor(_) => {
            let source = stored_dimensions_borrowed(value);
            let plan = plan::build_row_selection_plan(runtime, source.as_slice(), rows)?;
            indexing::read_with_plan_in_context(runtime, value.clone(), &plan)
        }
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
            for col in 0..cell.cols {
                for &row in rows {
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
        if object
            .property(runmat_builtins::CALENDAR_SECONDS_PROPERTY)
            .is_some()
        {
            return Some(&[
                runmat_builtins::CALENDAR_MONTHS_PROPERTY,
                runmat_builtins::CALENDAR_DAYS_PROPERTY,
                runmat_builtins::CALENDAR_SECONDS_PROPERTY,
            ]);
        }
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
mod tests {
    use super::*;
    use runmat_value::{IntegerStorage, NumericStorage};

    #[test]
    fn scalar_columns_allow_zero_or_repeated_rows() {
        let value = Value::Num(7.);
        for rows in [&[][..], &[0, 0][..]] {
            let Value::Tensor(t) = select_rows(&value, rows).unwrap() else {
                panic!()
            };
            assert_eq!(t.shape(), [rows.len(), 1]);
            assert_eq!(t.materialize_f64(), vec![7.; rows.len()]);
            let Value::LogicalArray(b) = select_rows(&Value::Bool(true), rows).unwrap() else {
                panic!()
            };
            assert_eq!(b.shape.to_vec(), vec![rows.len(), 1]);
            assert_eq!(b.data.len(), rows.len());
        }
        assert!(select_rows(&value, &[1]).is_err());
    }

    #[test]
    fn select_rows_preserves_native_single_storage() {
        let value = Value::Tensor(Tensor::from_f32(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]).unwrap());

        let Value::Tensor(selected) = select_rows(&value, &[1, 0]).unwrap() else {
            panic!("expected tensor row selection");
        };
        assert_eq!(
            selected.into_numeric_storage().unwrap(),
            NumericStorage::F32(vec![2.0, 1.0, 4.0, 3.0])
        );
    }

    #[test]
    fn select_rows_preserves_exact_integer_storage() {
        let large = 9_007_199_254_740_993_u64;
        let value = Value::Tensor(
            Tensor::new_integer(IntegerStorage::U64(vec![large, u64::MAX, 7, 0]), vec![2, 2])
                .unwrap(),
        );

        let selected = select_rows(&value, &[1, 0]).unwrap();
        let Value::Tensor(selected) = selected else {
            panic!("expected tensor row selection");
        };
        assert_eq!(
            selected.integer_storage(),
            Some(&IntegerStorage::U64(vec![u64::MAX, large, 0, 7]))
        );
    }

    #[test]
    fn select_rows_preserves_exact_complex_integer_storage() {
        let large = 9_007_199_254_740_993_i64;
        let value = Value::ComplexTensor(
            ComplexTensor::new_integer(
                runmat_value::IntegerComplexStorage::new(
                    IntegerStorage::I64(vec![large, i64::MIN]),
                    IntegerStorage::I64(vec![0, 7]),
                )
                .unwrap(),
                vec![2, 1],
            )
            .unwrap(),
        );

        let selected = select_rows(&value, &[1, 0]).unwrap();
        let Value::ComplexTensor(selected) = selected else {
            panic!("expected complex tensor row selection");
        };
        assert_eq!(
            selected.integer_storage().cloned(),
            Some(
                runmat_value::IntegerComplexStorage::new(
                    IntegerStorage::I64(vec![i64::MIN, large]),
                    IntegerStorage::I64(vec![7, 0]),
                )
                .unwrap(),
            )
        );
    }

    #[test]
    fn assign_rows_preserves_exact_integer_source_and_target_storage() {
        let large = 9_007_199_254_740_993_u64;
        let current = Value::Tensor(
            Tensor::new_integer(IntegerStorage::U64(vec![0, 1]), vec![2, 1]).unwrap(),
        );
        let rhs = Value::Tensor(
            Tensor::new_integer(IntegerStorage::U64(vec![large]), vec![1, 1]).unwrap(),
        );

        let Value::Tensor(result) = assign_rows(current, &[1], rhs).unwrap() else {
            panic!("expected tensor result");
        };
        assert_eq!(
            result.integer_storage(),
            Some(&IntegerStorage::U64(vec![0, large]))
        );
    }

    #[test]
    fn assign_rows_converts_floating_source_into_target_integer_class() {
        let current =
            Value::Tensor(Tensor::new_integer(IntegerStorage::I8(vec![0, 0]), vec![2, 1]).unwrap());
        let rhs = Value::Tensor(Tensor::new_2d(vec![200.6], 1, 1).unwrap());

        let Value::Tensor(result) = assign_rows(current, &[0], rhs).unwrap() else {
            panic!("expected tensor result");
        };
        assert_eq!(
            result.integer_storage(),
            Some(&IntegerStorage::I8(vec![i8::MAX, 0]))
        );
    }

    #[test]
    fn assign_rows_preserves_native_single_target_storage() {
        let current = Value::Tensor(Tensor::from_f32(vec![0.0, 2.0], vec![2, 1]).unwrap());
        let rhs = Value::Tensor(Tensor::new(vec![1.25], vec![1, 1]).unwrap());

        let Value::Tensor(result) = assign_rows(current, &[0], rhs).unwrap() else {
            panic!("expected tensor result");
        };
        assert_eq!(
            result.into_numeric_storage().expect("single storage"),
            runmat_value::NumericStorage::F32(vec![1.25, 2.0])
        );
    }

    #[test]
    fn concatenate_numeric_columns_preserves_same_class_exact_integers() {
        let large = 9_007_199_254_740_993_u64;
        let first = Value::Tensor(
            Tensor::new_integer(IntegerStorage::U64(vec![large, u64::MAX]), vec![2, 1]).unwrap(),
        );
        let second = Value::Tensor(
            Tensor::new_integer(IntegerStorage::U64(vec![7, 0, 9, 2]), vec![2, 2]).unwrap(),
        );

        let Value::Tensor(result) = concatenate_numeric_columns(&[&first, &second]).unwrap() else {
            panic!("expected tensor result");
        };
        assert_eq!(result.shape(), &[2, 3]);
        assert_eq!(
            result.integer_storage(),
            Some(&IntegerStorage::U64(vec![large, u64::MAX, 7, 0, 9, 2]))
        );
    }

    #[test]
    fn concatenate_numeric_columns_uses_single_for_mixed_single_and_double() {
        let double = Value::Tensor(Tensor::new(vec![1.5, 2.5], vec![2, 1]).unwrap());
        let single = Value::Tensor(Tensor::from_f32(vec![3.25, 4.25], vec![2, 1]).unwrap());

        let Value::Tensor(result) =
            concatenate_numeric_columns(&[&double, &single]).expect("mixed floating columns")
        else {
            panic!("expected tensor result");
        };
        assert_eq!(result.shape(), &[2, 2]);
        assert_eq!(
            result.into_numeric_storage().expect("single storage"),
            NumericStorage::F32(vec![1.5, 2.5, 3.25, 4.25])
        );
    }

    #[test]
    fn concatenate_numeric_columns_uses_leftmost_integer_class_for_mixed_inputs() {
        let first = Value::Tensor(
            Tensor::new_integer(IntegerStorage::I8(vec![12, i8::MIN]), vec![2, 1])
                .expect("left integer column"),
        );
        let second = Value::Tensor(
            Tensor::new_integer(IntegerStorage::U64(vec![u64::MAX, 7]), vec![2, 1])
                .expect("wide unsigned column"),
        );
        let third =
            Value::Tensor(Tensor::new(vec![3.5, -300.0], vec![2, 1]).expect("double column"));

        let Value::Tensor(result) =
            concatenate_numeric_columns(&[&first, &second, &third]).expect("mixed integer columns")
        else {
            panic!("expected exact integer tensor result");
        };
        assert_eq!(result.shape(), &[2, 3]);
        assert_eq!(
            result.integer_storage(),
            Some(&IntegerStorage::I8(vec![
                12,
                i8::MIN,
                i8::MAX,
                7,
                4,
                i8::MIN
            ]))
        );
    }
}
