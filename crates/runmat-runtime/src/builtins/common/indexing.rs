//! Matrix indexing and slicing operations
//!
//! Implements language-style tensor indexing and access patterns.

use crate::builtins::common::shape::{is_scalar_shape, normalize_scalar_shape};
use crate::builtins::common::tensor as tensor_utils;
use crate::{build_runtime_error, RuntimeError};
use runmat_accelerate_api::HostIntegerDataOwned;
use runmat_value::{
    ComplexTensor, IntValue, IntegerComplexStorage, NumericDType, NumericScalar, NumericStorage,
    SparseTensor, Tensor, Value,
};

fn indexing_error(message: impl Into<String>) -> RuntimeError {
    build_runtime_error(message).build()
}

fn indexing_error_with_identifier(message: impl Into<String>, identifier: &str) -> RuntimeError {
    build_runtime_error(message)
        .with_identifier(identifier)
        .build()
}

fn positive_integer_cell_index(value: f64, identifier: &str) -> Result<usize, RuntimeError> {
    let Some(index) = positive_platform_index(value) else {
        return Err(indexing_error_with_identifier(
            format!("Cell index {value} must be a positive integer"),
            identifier,
        ));
    };
    Ok(index)
}

fn positive_integer_index(value: f64, identifier: &str) -> Result<usize, RuntimeError> {
    let Some(index) = positive_platform_index(value) else {
        return Err(indexing_error_with_identifier(
            format!("Index {value} must be a positive integer"),
            identifier,
        ));
    };
    Ok(index)
}

fn positive_platform_index(value: f64) -> Option<usize> {
    if !value.is_finite() || value < 1.0 || value.fract() != 0.0 {
        return None;
    }
    if value > usize::MAX as f64 || (usize::BITS == 64 && value == usize::MAX as f64) {
        return None;
    }
    Some(value as usize)
}

fn tensor_scalar_value(tensor: &Tensor, index: usize) -> Result<Value, RuntimeError> {
    match tensor.numeric_value_at(index).ok_or_else(|| {
        indexing_error_with_identifier(
            "Tensor scalar index out of bounds",
            "RunMat:IndexOutOfBounds",
        )
    })? {
        NumericScalar::F64(value) => Ok(Value::Num(value)),
        NumericScalar::F32(value) => {
            Tensor::from_numeric_storage(NumericStorage::F32(vec![value]), vec![1, 1])
                .map(Value::Tensor)
                .map_err(indexing_error)
        }
        value => Ok(Value::Int(
            value
                .into_int_value()
                .expect("non-floating numeric scalar is integer"),
        )),
    }
}

fn complex_tensor_scalar_value(
    tensor: &ComplexTensor,
    index: usize,
) -> Result<Value, RuntimeError> {
    if let Some(storage) = &tensor.integer_storage() {
        let real = storage.real().value_at(index).ok_or_else(|| {
            indexing_error_with_identifier(
                "Complex integer scalar index out of bounds",
                "RunMat:IndexOutOfBounds",
            )
        })?;
        let imag = storage.imag().value_at(index).ok_or_else(|| {
            indexing_error_with_identifier(
                "Complex integer scalar index out of bounds",
                "RunMat:IndexOutOfBounds",
            )
        })?;
        let real = storage
            .real()
            .from_same_class_values(vec![real])
            .map_err(indexing_error)?;
        let imag = storage
            .imag()
            .from_same_class_values(vec![imag])
            .map_err(indexing_error)?;
        let scalar = ComplexTensor::new_integer(
            IntegerComplexStorage::new(real, imag).map_err(indexing_error)?,
            vec![1, 1],
        )
        .map_err(indexing_error)?;
        return Ok(Value::ComplexTensor(scalar));
    }
    tensor
        .materialize_f64()
        .get(index)
        .copied()
        .map(|(re, im)| Value::Complex(re, im))
        .ok_or_else(|| {
            indexing_error_with_identifier(
                "Complex scalar index out of bounds",
                "RunMat:IndexOutOfBounds",
            )
        })
}

fn sparse_scalar_index(sparse: &SparseTensor, indices: &[f64]) -> Result<Value, RuntimeError> {
    fn sparse_scalar(sparse: &SparseTensor, row: usize, col: usize) -> Result<Value, RuntimeError> {
        if let Some(storage) = sparse.integer_storage() {
            let result = match sparse.integer_at(row, col) {
                Some(value) => {
                    SparseTensor::new_integer_like(1, 1, vec![0, 1], vec![0], vec![value], storage)
                }
                None => Ok(SparseTensor::zeros_with_integer_storage(1, 1, storage)),
            }
            .map_err(indexing_error)?;
            return Ok(Value::SparseTensor(result));
        }

        if sparse.is_logical() {
            let result = if sparse.logical_at(row, col).unwrap_or(false) {
                SparseTensor::new_logical(1, 1, vec![0, 1], vec![0]).map_err(indexing_error)?
            } else {
                SparseTensor::zeros_logical(1, 1)
            };
            return Ok(Value::SparseTensor(result));
        }

        if sparse.is_complex() {
            let result = match sparse.complex_at(row, col) {
                Some(value) => sparse.new_complex_like(1, 1, vec![0, 1], vec![0], vec![value]),
                None => Ok(sparse.zeros_like(1, 1)),
            }
            .map_err(indexing_error)?;
            return Ok(Value::SparseTensor(result));
        }

        if sparse.numeric_dtype() == Some(NumericDType::F32) {
            let value = sparse.get(row, col).unwrap_or(0.0) as f32;
            let result = if value == 0.0 {
                SparseTensor::zeros_f32(1, 1)
            } else {
                SparseTensor::new_f32(1, 1, vec![0, 1], vec![0], vec![value])
                    .map_err(indexing_error)?
            };
            return Ok(Value::SparseTensor(result));
        }
        let value = sparse.get(row, col).unwrap_or(0.0);
        if value == 0.0 {
            return Ok(Value::SparseTensor(SparseTensor::zeros(1, 1)));
        }
        Ok(Value::SparseTensor(
            SparseTensor::new(1, 1, vec![0, 1], vec![0], vec![value]).map_err(indexing_error)?,
        ))
    }

    if indices.is_empty() {
        return Err(indexing_error("At least one index is required"));
    }
    if indices.len() == 1 {
        let idx = positive_integer_index(indices[0], "RunMat:IndexOutOfBounds")?;
        let total = sparse.rows.checked_mul(sparse.cols).ok_or_else(|| {
            indexing_error_with_identifier("Sparse dimensions overflow", "RunMat:IndexOutOfBounds")
        })?;
        if idx > total {
            return Err(indexing_error_with_identifier(
                format!("Index {idx} out of bounds (1 to {total})"),
                "RunMat:IndexOutOfBounds",
            ));
        }
        let zero = idx - 1;
        let row = zero % sparse.rows;
        let col = zero / sparse.rows;
        return sparse_scalar(sparse, row, col);
    }
    if indices.len() == 2 {
        let row = positive_integer_index(indices[0], "RunMat:IndexOutOfBounds")?;
        let col = positive_integer_index(indices[1], "RunMat:IndexOutOfBounds")?;
        if row > sparse.rows || col > sparse.cols {
            return Err(indexing_error_with_identifier(
                format!(
                    "Index ({row}, {col}) out of bounds for {}x{} sparse matrix",
                    sparse.rows, sparse.cols
                ),
                "RunMat:IndexOutOfBounds",
            ));
        }
        return sparse_scalar(sparse, row - 1, col - 1);
    }
    Err(indexing_error_with_identifier(
        format!(
            "Sparse matrices support 1 or 2 indices, got {}",
            indices.len()
        ),
        "RunMat:SliceNonTensor",
    ))
}

fn cell_row_major_pos_from_linear(
    ca: &runmat_value::CellArray,
    idx: usize,
) -> Result<usize, RuntimeError> {
    if idx == 0 || idx > ca.data().len() {
        return Err(indexing_error_with_identifier(
            format!(
                "Cell index {} out of bounds (1 to {})",
                idx,
                ca.data().len()
            ),
            "RunMat:CellIndexOutOfBounds",
        ));
    }
    if ca.rows <= 1 || ca.cols <= 1 {
        return Ok(idx - 1);
    }
    let zero = idx - 1;
    let row = zero % ca.rows;
    let col = zero / ca.rows;
    Ok(row * ca.cols + col)
}

/// Get a single element from a tensor (1-based indexing like language)
pub fn matrix_get_element(tensor: &Tensor, row: usize, col: usize) -> Result<f64, RuntimeError> {
    if row == 0 || col == 0 {
        return Err(indexing_error_with_identifier(
            "MATLAB uses 1-based indexing",
            "RunMat:IndexOutOfBounds",
        ));
    }
    tensor
        .get2(row - 1, col - 1)
        .map_err(|err| indexing_error_with_identifier(err, "RunMat:IndexOutOfBounds"))
}

/// Set a single element in a tensor (1-based indexing like language)
pub fn matrix_set_element(
    tensor: &mut Tensor,
    row: usize,
    col: usize,
    value: f64,
) -> Result<(), RuntimeError> {
    if row == 0 || col == 0 {
        return Err(indexing_error_with_identifier(
            "The MATLAB language uses 1-based indexing",
            "RunMat:IndexOutOfBounds",
        ));
    }
    // `Tensor::set2` owns integer assignment conversion and refreshes the
    // compatibility view from exact storage. Keeping it in one place avoids
    // a second lossy f64 round-trip for wide integer classes.
    tensor
        .set2(row - 1, col - 1, value)
        .map_err(|err| indexing_error_with_identifier(err, "RunMat:IndexOutOfBounds"))
}

/// Get a row from a tensor
pub fn matrix_get_row(tensor: &Tensor, row: usize) -> Result<Tensor, RuntimeError> {
    if row == 0 || row > tensor.rows() {
        return Err(indexing_error_with_identifier(
            format!(
                "Row index {} out of bounds for {}x{} tensor",
                row,
                tensor.rows(),
                tensor.cols()
            ),
            "RunMat:IndexOutOfBounds",
        ));
    }

    let rows = tensor.rows();
    let cols = tensor.cols();
    let indices = (0..cols)
        .map(|col| (row - 1) + col * rows)
        .collect::<Vec<_>>();
    tensor
        .clone()
        .into_numeric_storage()
        .and_then(|storage| storage.gather(&indices))
        .and_then(|storage| Tensor::from_numeric_storage(storage, vec![1, cols]))
        .map_err(indexing_error)
}

/// Get a column from a tensor
pub fn matrix_get_col(tensor: &Tensor, col: usize) -> Result<Tensor, RuntimeError> {
    if col == 0 || col > tensor.cols() {
        return Err(indexing_error_with_identifier(
            format!(
                "Column index {} out of bounds for {}x{} tensor",
                col,
                tensor.rows(),
                tensor.cols()
            ),
            "RunMat:IndexOutOfBounds",
        ));
    }

    let rows = tensor.rows();
    let start = (col - 1) * rows;
    let indices = (0..rows).map(|row| start + row).collect::<Vec<_>>();
    tensor
        .clone()
        .into_numeric_storage()
        .and_then(|storage| storage.gather(&indices))
        .and_then(|storage| Tensor::from_numeric_storage(storage, vec![rows, 1]))
        .map_err(indexing_error)
}

/// Array indexing operation (used by all interpreters/compilers)
/// In MATLAB, indexing is 1-based and supports:
/// - Single element: A(i) for vectors, A(i,j) for tensors
/// - Multiple indices: A(i1, i2, ..., iN)
pub async fn perform_indexing(base: &Value, indices: &[f64]) -> Result<Value, RuntimeError> {
    if let Some(array) = crate::indexing::object::half::payload(base) {
        let context = crate::context::legacy::active();
        return crate::indexing::object::half::read_scalar_indices(
            context.as_ref(),
            array,
            indices.len(),
            |i| positive_integer_index(indices[i], "RunMat:IndexOutOfBounds"),
        );
    }
    match base {
        Value::GpuTensor(h) => {
            let provider = runmat_accelerate_api::provider_for_handle(h)
                .or_else(runmat_accelerate_api::provider)
                .ok_or_else(|| {
                    indexing_error("Cannot index value of type GpuTensor without a provider")
                })?;
            if indices.is_empty() {
                return Err(indexing_error("At least one index is required"));
            }
            // Support scalar indexing cases mirroring Tensor branch
            if indices.len() == 1 {
                let idx = positive_integer_index(indices[0], "RunMat:IndexOutOfBounds")?;
                let total = h.shape().iter().product();
                if idx < 1 || idx > total {
                    return Err(indexing_error_with_identifier(
                        format!("Index {} out of bounds (1 to {})", idx, total),
                        "RunMat:IndexOutOfBounds",
                    ));
                }
                let lin0 = idx - 1; // 0-based
                return gpu_index_scalar(provider, h, lin0).await;
            } else if indices.len() == 2 {
                let row = positive_integer_index(indices[0], "RunMat:IndexOutOfBounds")?;
                let col = positive_integer_index(indices[1], "RunMat:IndexOutOfBounds")?;
                let rows = h.shape().first().copied().unwrap_or(1);
                let cols = h.shape().get(1).copied().unwrap_or(1);
                if row < 1 || row > rows || col < 1 || col > cols {
                    return Err(indexing_error_with_identifier(
                        format!("Index ({row}, {col}) out of bounds for {rows}x{cols} tensor"),
                        "RunMat:IndexOutOfBounds",
                    ));
                }
                let lin0 = (row - 1) + (col - 1) * rows;
                return gpu_index_scalar(provider, h, lin0).await;
            }
            Err(indexing_error_with_identifier(
                format!("Cannot index value of type {base:?}"),
                "RunMat:SliceNonTensor",
            ))
        }
        Value::Tensor(tensor) => {
            if indices.is_empty() {
                return Err(indexing_error("At least one index is required"));
            }

            if indices.len() == 1 {
                // Linear indexing (1-based)
                let idx = positive_integer_index(indices[0], "RunMat:IndexOutOfBounds")?;
                let len = tensor_utils::tensor_element_len(tensor);
                if idx < 1 || idx > len {
                    return Err(indexing_error_with_identifier(
                        format!("Index {} out of bounds (1 to {})", idx, len),
                        "RunMat:IndexOutOfBounds",
                    ));
                }
                tensor_scalar_value(tensor, idx - 1)
            } else if indices.len() == 2 {
                // Row-column indexing (1-based)
                let row = positive_integer_index(indices[0], "RunMat:IndexOutOfBounds")?;
                let col = positive_integer_index(indices[1], "RunMat:IndexOutOfBounds")?;
                let shape = normalize_scalar_shape(tensor.shape());
                let rows = shape.first().copied().unwrap_or(1);
                let cols = shape.get(1).copied().unwrap_or(1);

                if row < 1 || row > rows {
                    return Err(indexing_error_with_identifier(
                        format!("Row index {} out of bounds (1 to {})", row, rows),
                        "RunMat:IndexOutOfBounds",
                    ));
                }
                if col < 1 || col > cols {
                    return Err(indexing_error_with_identifier(
                        format!("Column index {} out of bounds (1 to {})", col, cols),
                        "RunMat:IndexOutOfBounds",
                    ));
                }

                let linear_idx = (row - 1) + (col - 1) * rows; // Convert to 0-based, column-major
                tensor_scalar_value(tensor, linear_idx)
            } else {
                Err(indexing_error(format!(
                    "Tensors support 1 or 2 indices, got {}",
                    indices.len()
                )))
            }
        }
        Value::LogicalArray(array) => {
            if indices.is_empty() {
                return Err(indexing_error("At least one index is required"));
            }

            if indices.len() == 1 {
                let idx = positive_integer_index(indices[0], "RunMat:IndexOutOfBounds")?;
                if idx < 1 || idx > array.data.len() {
                    return Err(indexing_error_with_identifier(
                        format!("Index {} out of bounds (1 to {})", idx, array.data.len()),
                        "RunMat:IndexOutOfBounds",
                    ));
                }
                Ok(Value::Bool(array.data[idx - 1] != 0))
            } else if indices.len() == 2 {
                let row = positive_integer_index(indices[0], "RunMat:IndexOutOfBounds")?;
                let col = positive_integer_index(indices[1], "RunMat:IndexOutOfBounds")?;
                let shape = normalize_scalar_shape(&array.shape);
                let rows = shape.first().copied().unwrap_or(1);
                let cols = shape.get(1).copied().unwrap_or(1);

                if row < 1 || row > rows {
                    return Err(indexing_error_with_identifier(
                        format!("Row index {} out of bounds (1 to {})", row, rows),
                        "RunMat:IndexOutOfBounds",
                    ));
                }
                if col < 1 || col > cols {
                    return Err(indexing_error_with_identifier(
                        format!("Column index {} out of bounds (1 to {})", col, cols),
                        "RunMat:IndexOutOfBounds",
                    ));
                }

                let linear_idx = (row - 1) + (col - 1) * rows;
                Ok(Value::Bool(array.data[linear_idx] != 0))
            } else {
                Err(indexing_error(format!(
                    "Logical arrays support 1 or 2 indices, got {}",
                    indices.len()
                )))
            }
        }
        Value::ComplexTensor(tensor) => {
            if indices.is_empty() {
                return Err(indexing_error("At least one index is required"));
            }

            if indices.len() == 1 {
                let idx = positive_integer_index(indices[0], "RunMat:IndexOutOfBounds")?;
                let len = tensor_utils::complex_tensor_element_len(tensor);
                if idx < 1 || idx > len {
                    return Err(indexing_error_with_identifier(
                        format!("Index {} out of bounds (1 to {})", idx, len),
                        "RunMat:IndexOutOfBounds",
                    ));
                }
                complex_tensor_scalar_value(tensor, idx - 1)
            } else if indices.len() == 2 {
                let row = positive_integer_index(indices[0], "RunMat:IndexOutOfBounds")?;
                let col = positive_integer_index(indices[1], "RunMat:IndexOutOfBounds")?;
                let shape = normalize_scalar_shape(tensor.shape());
                let rows = shape.first().copied().unwrap_or(1);
                let cols = shape.get(1).copied().unwrap_or(1);

                if row < 1 || row > rows {
                    return Err(indexing_error_with_identifier(
                        format!("Row index {} out of bounds (1 to {})", row, rows),
                        "RunMat:IndexOutOfBounds",
                    ));
                }
                if col < 1 || col > cols {
                    return Err(indexing_error_with_identifier(
                        format!("Column index {} out of bounds (1 to {})", col, cols),
                        "RunMat:IndexOutOfBounds",
                    ));
                }

                let linear_idx = (row - 1) + (col - 1) * rows;
                complex_tensor_scalar_value(tensor, linear_idx)
            } else {
                Err(indexing_error(format!(
                    "Complex tensors support 1 or 2 indices, got {}",
                    indices.len()
                )))
            }
        }
        Value::SparseTensor(sparse) => sparse_scalar_index(sparse, indices),
        Value::SymbolicArray(array) => {
            if indices.is_empty() {
                return Err(indexing_error("At least one index is required"));
            }

            if indices.len() == 1 {
                let idx = indices[0] as usize;
                if idx < 1 || idx > array.data().len() {
                    return Err(indexing_error_with_identifier(
                        format!("Index {} out of bounds (1 to {})", idx, array.data().len()),
                        "RunMat:IndexOutOfBounds",
                    ));
                }
                Ok(Value::Symbolic(array.data()[idx - 1].clone()))
            } else if indices.len() == 2 {
                let row = indices[0] as usize;
                let col = indices[1] as usize;
                // Use the same 1-D normalization as value_dimensions to ensure consistency
                let shape = if array.shape.len() == 1 && array.shape[0] != 1 {
                    vec![1, array.shape[0]]
                } else if is_scalar_shape(&array.shape) {
                    vec![1, 1]
                } else {
                    array.shape.to_vec()
                };
                let rows = shape.first().copied().unwrap_or(1);
                let cols = shape.get(1).copied().unwrap_or(1);

                if row < 1 || row > rows {
                    return Err(indexing_error_with_identifier(
                        format!("Row index {} out of bounds (1 to {})", row, rows),
                        "RunMat:IndexOutOfBounds",
                    ));
                }
                if col < 1 || col > cols {
                    return Err(indexing_error_with_identifier(
                        format!("Column index {} out of bounds (1 to {})", col, cols),
                        "RunMat:IndexOutOfBounds",
                    ));
                }

                let linear_idx = (row - 1) + (col - 1) * rows;
                Ok(Value::Symbolic(array.data()[linear_idx].clone()))
            } else {
                Err(indexing_error(format!(
                    "Symbolic arrays support 1 or 2 indices, got {}",
                    indices.len()
                )))
            }
        }
        Value::StringArray(sa) => {
            if indices.is_empty() {
                return Err(indexing_error("At least one index is required"));
            }
            if indices.len() == 1 {
                let idx = positive_integer_index(indices[0], "RunMat:IndexOutOfBounds")?;
                let total = sa.data().len();
                if idx < 1 || idx > total {
                    return Err(indexing_error_with_identifier(
                        format!("Index {idx} out of bounds (1 to {total})"),
                        "RunMat:IndexOutOfBounds",
                    ));
                }
                Ok(Value::String(sa.data()[idx - 1].clone()))
            } else if indices.len() == 2 {
                let row = positive_integer_index(indices[0], "RunMat:IndexOutOfBounds")?;
                let col = positive_integer_index(indices[1], "RunMat:IndexOutOfBounds")?;
                let shape = normalize_scalar_shape(&sa.shape);
                let rows = shape.first().copied().unwrap_or(1);
                let cols = shape.get(1).copied().unwrap_or(1);
                if row < 1 || row > rows || col < 1 || col > cols {
                    return Err(indexing_error_with_identifier(
                        "StringArray subscript out of bounds",
                        "RunMat:IndexOutOfBounds",
                    ));
                }
                let idx = (row - 1) + (col - 1) * rows;
                Ok(Value::String(sa.data()[idx].clone()))
            } else {
                Err(indexing_error(format!(
                    "StringArray supports 1 or 2 indices, got {}",
                    indices.len()
                )))
            }
        }
        Value::Num(_) | Value::Int(_) | Value::Complex(..) => {
            if !indices.is_empty() && indices.iter().all(|&index| index == 1.0) {
                // Scalar indexing with A(1) returns the scalar itself
                Ok(base.clone())
            } else {
                Err(indexing_error_with_identifier(
                    "Slicing only supported on tensors",
                    "RunMat:SliceNonTensor",
                ))
            }
        }
        Value::Cell(ca) => {
            if indices.is_empty() {
                return Err(indexing_error("At least one index is required"));
            }
            if indices.len() == 1 {
                let idx = positive_integer_cell_index(indices[0], "RunMat:CellIndexOutOfBounds")?;
                if idx < 1 || idx > ca.data().len() {
                    return Err(indexing_error_with_identifier(
                        format!(
                            "Cell index {} out of bounds (1 to {})",
                            idx,
                            ca.data().len()
                        ),
                        "RunMat:CellIndexOutOfBounds",
                    ));
                }
                let pos = cell_row_major_pos_from_linear(ca, idx)?;
                Ok(ca.data()[pos].clone())
            } else if indices.len() == 2 {
                let row =
                    positive_integer_cell_index(indices[0], "RunMat:CellSubscriptOutOfBounds")?;
                let col =
                    positive_integer_cell_index(indices[1], "RunMat:CellSubscriptOutOfBounds")?;
                if row < 1 || row > ca.rows || col < 1 || col > ca.cols {
                    return Err(indexing_error_with_identifier(
                        "Cell subscript out of bounds",
                        "RunMat:CellSubscriptOutOfBounds",
                    ));
                }
                Ok(ca.data()[(row - 1) * ca.cols + (col - 1)].clone())
            } else {
                Err(indexing_error(format!(
                    "Cell arrays support 1 or 2 indices, got {}",
                    indices.len()
                )))
            }
        }
        Value::Struct(_) => {
            if matches!(indices, [1.0] | [1.0, 1.0]) {
                Ok(base.clone())
            } else {
                Err(indexing_error_with_identifier(
                    "Struct subscript out of bounds",
                    "RunMat:IndexOutOfBounds",
                ))
            }
        }
        _ => Err(indexing_error_with_identifier(
            format!("Cannot index value of type {base:?}"),
            "RunMat:SliceNonTensor",
        )),
    }
}

async fn gpu_index_scalar(
    provider: &dyn runmat_accelerate_api::AccelProvider,
    handle: &runmat_accelerate_api::GpuTensorHandle,
    lin0: usize,
) -> Result<Value, RuntimeError> {
    if runmat_accelerate_api::handle_integer_type(handle).is_some() {
        let host = provider
            .download_integer(handle)
            .await
            .map_err(|e| indexing_error(format!("gpu integer index: {e}")))?;
        let value = match host.data {
            HostIntegerDataOwned::I8(values) => values.get(lin0).copied().map(IntValue::I8),
            HostIntegerDataOwned::I16(values) => values.get(lin0).copied().map(IntValue::I16),
            HostIntegerDataOwned::I32(values) => values.get(lin0).copied().map(IntValue::I32),
            HostIntegerDataOwned::I64(values) => values.get(lin0).copied().map(IntValue::I64),
            HostIntegerDataOwned::U8(values) => values.get(lin0).copied().map(IntValue::U8),
            HostIntegerDataOwned::U16(values) => values.get(lin0).copied().map(IntValue::U16),
            HostIntegerDataOwned::U32(values) => values.get(lin0).copied().map(IntValue::U32),
            HostIntegerDataOwned::U64(values) => values.get(lin0).copied().map(IntValue::U64),
        }
        .ok_or_else(|| {
            indexing_error_with_identifier(
                "GPU integer scalar index out of bounds",
                "RunMat:IndexOutOfBounds",
            )
        })?;
        return Ok(Value::Int(value));
    }
    #[cfg(target_arch = "wasm32")]
    {
        let host = provider
            .download(handle)
            .await
            .map_err(|e| indexing_error(format!("gpu index: {e}")))?;
        if lin0 >= host.data.len() {
            return Err(indexing_error(format!(
                "gpu index: index {} out of bounds (len {})",
                lin0 + 1,
                host.data.len()
            )));
        }
        Ok(Value::Num(host.data[lin0]))
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        provider
            .read_scalar(handle, lin0)
            .map(Value::Num)
            .map_err(|e| indexing_error(format!("gpu index: {e}")))
    }
}

#[cfg(test)]
mod tests;
