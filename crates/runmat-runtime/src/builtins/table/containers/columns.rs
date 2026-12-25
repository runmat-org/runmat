use super::*;

pub(in crate::builtins::table) fn split_value_columns(value: Value) -> BuiltinResult<Vec<Value>> {
    match value {
        Value::Tensor(tensor) => {
            let rows = tensor.rows();
            let cols = tensor.cols();
            let mut out = Vec::with_capacity(cols);
            for col in 0..cols {
                let value = if let Some(storage) = tensor.integer_storage() {
                    let values = (0..rows)
                        .map(|row| {
                            storage
                                .value_at(row + col * rows)
                                .expect("integer tensor storage matches tensor shape")
                        })
                        .collect();
                    Tensor::new_integer(
                        storage
                            .from_exact_values_like(values)
                            .map_err(invalid_variable)?,
                        vec![rows, 1],
                    )
                    .map_err(invalid_variable)?
                } else {
                    let mut data = Vec::with_capacity(rows);
                    for row in 0..rows {
                        data.push(tensor.get2(row, col).map_err(invalid_index)?);
                    }
                    Tensor::new_with_dtype(data, vec![rows, 1], tensor.numeric_dtype())
                        .map_err(invalid_variable)?
                };
                out.push(Value::Tensor(value));
            }
            Ok(out)
        }
        Value::ComplexTensor(tensor) => {
            let rows = tensor.rows();
            let cols = tensor.cols();
            let mut out = Vec::with_capacity(cols);
            for col in 0..cols {
                let value = if let Some(storage) = &tensor.integer_storage() {
                    let mut real = Vec::with_capacity(rows);
                    let mut imag = Vec::with_capacity(rows);
                    for row in 0..rows {
                        let index = row + col * rows;
                        real.push(
                            storage
                                .real()
                                .value_at(index)
                                .expect("integer tensor storage matches tensor shape"),
                        );
                        imag.push(
                            storage
                                .imag()
                                .value_at(index)
                                .expect("integer tensor storage matches tensor shape"),
                        );
                    }
                    ComplexTensor::new_integer(
                        runmat_value::IntegerComplexStorage::new(
                            storage
                                .real()
                                .from_exact_values_like(real)
                                .map_err(invalid_variable)?,
                            storage
                                .imag()
                                .from_exact_values_like(imag)
                                .map_err(invalid_variable)?,
                        )
                        .map_err(invalid_variable)?,
                        vec![rows, 1],
                    )
                    .map_err(invalid_variable)?
                } else {
                    let start = col * rows;
                    let end = start + rows;
                    match tensor.complex_storage() {
                        runmat_value::ComplexStorage::F64(values) => ComplexTensor::new(
                            values
                                .get(start..end)
                                .ok_or_else(|| {
                                    invalid_index("array2table: complex column out of bounds")
                                })?
                                .iter()
                                .copied()
                                .map(Into::into)
                                .collect(),
                            vec![rows, 1],
                        )
                        .map_err(invalid_variable)?,
                        runmat_value::ComplexStorage::F32(values) => ComplexTensor::from_f32(
                            values
                                .get(start..end)
                                .ok_or_else(|| {
                                    invalid_index("array2table: complex column out of bounds")
                                })?
                                .iter()
                                .copied()
                                .map(Into::into)
                                .collect(),
                            vec![rows, 1],
                        )
                        .map_err(invalid_variable)?,
                        runmat_value::ComplexStorage::Integer(_) => {
                            unreachable!("integer complex storage handled above")
                        }
                    }
                };
                out.push(Value::ComplexTensor(value));
            }
            Ok(out)
        }
        Value::StringArray(array) => {
            let rows = array.rows();
            let cols = array.cols();
            let mut out = Vec::with_capacity(cols);
            for col in 0..cols {
                let mut data = Vec::with_capacity(rows);
                for row in 0..rows {
                    data.push(array.data()[row + col * rows].clone());
                }
                out.push(Value::StringArray(
                    StringArray::from_elements_unbounded(data, vec![rows, 1])
                        .map_err(invalid_variable)?,
                ));
            }
            Ok(out)
        }
        Value::LogicalArray(array) => {
            let rows = array.shape.first().copied().unwrap_or(array.data.len());
            let cols = array.shape.get(1).copied().unwrap_or(1);
            let mut out = Vec::with_capacity(cols);
            for col in 0..cols {
                let mut data = Vec::with_capacity(rows);
                for row in 0..rows {
                    data.push(*array.data.get(row + col * rows).ok_or_else(|| {
                        invalid_variable("array2table: logical array shape mismatch")
                    })?);
                }
                out.push(Value::LogicalArray(
                    LogicalArray::new(data, vec![rows, 1]).map_err(invalid_variable)?,
                ));
            }
            Ok(out)
        }
        Value::Cell(cell) => {
            let mut out = Vec::with_capacity(cell.cols);
            for col in 0..cell.cols {
                let mut data = Vec::with_capacity(cell.rows);
                for row in 0..cell.rows {
                    data.push(cell.get(row, col).map_err(invalid_index)?);
                }
                out.push(Value::Cell(
                    CellArray::new(data, cell.rows, 1).map_err(invalid_variable)?,
                ));
            }
            Ok(out)
        }
        other => Ok(vec![other]),
    }
}

#[cfg(test)]
mod tests;
