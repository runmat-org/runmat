//! Matrix and array concatenation operations
//!
//! This module provides language-compatible matrix concatenation operations.
//! Supports both horizontal concatenation [A, B] and vertical concatenation [A; B].

use crate::builtins::common::integer_conversion::{integer_values, IntegerClass, IntegerClassExt};
use runmat_value::{
    decode_utf16_code_units, CharArray, IntValue, NumericDType, NumericScalar, NumericStorage,
    Tensor, Utf16CodeUnit, Value,
};

use crate::{build_runtime_error, BuiltinResult, RuntimeError};

#[path = "concatenation/host_matrix.rs"]
mod host_matrix;
pub(crate) mod symbolic;
pub use host_matrix::{create_host_matrix_from_values, host_matrix_can_run_inline};

fn concat_error(message: impl Into<String>) -> RuntimeError {
    build_runtime_error(message).build()
}

fn concat_utf16_error(context: &str, error: runmat_value::Utf16DecodeError) -> RuntimeError {
    build_runtime_error(format!("{context}: {error}"))
        .with_source(error)
        .build()
}

/// A language-level matrix literal whose already-evaluated numeric rows have
/// incompatible widths. This is not a provider, allocation, or callee error.
#[derive(Debug)]
pub struct MatrixConstructionShapeError {
    expected_columns: usize,
    actual_columns: usize,
}

impl std::fmt::Display for MatrixConstructionShapeError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "matrix literal row widths differ: {} vs {}",
            self.expected_columns, self.actual_columns
        )
    }
}

impl std::error::Error for MatrixConstructionShapeError {}

fn numeric_matrix_columns(value: &Value) -> Option<usize> {
    match value {
        Value::Tensor(value) => Some(value.cols()),
        Value::ComplexTensor(value) => Some(value.cols()),
        Value::LogicalArray(value) => Some(*value.shape.get(1).unwrap_or(&1)),
        Value::Num(_) | Value::Int(_) | Value::Complex(_, _) | Value::Bool(_) => Some(1),
        _ => None,
    }
}

/// Converts an f64 character code unit to a 1x1 `CharArray`.
///
/// Validates that the value is a finite integer in the physical UTF-16 range,
/// then constructs a single-code-unit array. The `error_prefix` is prepended to error
/// messages (e.g., "cat" or "char concat").
pub fn char_array_from_f64_with_prefix(value: f64, error_prefix: &str) -> BuiltinResult<CharArray> {
    let unit = char_from_f64_code_unit(value, error_prefix)?;
    CharArray::from_code_units(vec![unit], 1, 1).map_err(concat_error)
}

/// The same code-unit validation without allocating a character array.
pub fn char_from_f64_code_unit(value: f64, error_prefix: &str) -> BuiltinResult<Utf16CodeUnit> {
    if !value.is_finite() || value.fract() != 0.0 {
        return Err(concat_error(format!(
            "{error_prefix}: expected integer character code unit"
        )));
    }
    if value < 0.0 || value > u16::MAX as f64 {
        return Err(concat_error(format!(
            "{error_prefix}: character code unit out of range"
        )));
    }
    Ok(Utf16CodeUnit::from_raw(value as u16))
}

fn char_array_from_f64(value: f64) -> BuiltinResult<CharArray> {
    char_array_from_f64_with_prefix(value, "char concat")
}

fn has_symbolic_operand(values: &[Value]) -> bool {
    values
        .iter()
        .any(|value| matches!(value, Value::Symbolic(_) | Value::SymbolicArray(_)))
}

fn char_array_from_int(value: &IntValue) -> BuiltinResult<CharArray> {
    let code = match value {
        IntValue::I8(value) => u16::try_from(*value),
        IntValue::I16(value) => u16::try_from(*value),
        IntValue::I32(value) => u16::try_from(*value),
        IntValue::I64(value) => u16::try_from(*value),
        IntValue::U8(value) => Ok(u16::from(*value)),
        IntValue::U16(value) => Ok(*value),
        IntValue::U32(value) => u16::try_from(*value),
        IntValue::U64(value) => u16::try_from(*value),
    };
    let code = code.map_err(|_| concat_error("char concat: character code unit out of range"))?;
    CharArray::from_code_units(vec![Utf16CodeUnit::from_raw(code)], 1, 1).map_err(concat_error)
}

/// Horizontally concatenate two matrices [A, B]
/// In language: C = [A, B] creates a matrix with A and B side by side
pub fn hcat_matrices(a: &Tensor, b: &Tensor) -> BuiltinResult<Tensor> {
    // Language semantics: [] acts as a neutral element for concatenation
    if a.rows() == 0 && a.cols() == 0 {
        return Ok(b.clone());
    }
    if b.rows() == 0 && b.cols() == 0 {
        return Ok(a.clone());
    }
    if a.rows() != b.rows() {
        return Err(concat_error(format!(
            "Cannot horizontally concatenate matrices with different row counts: {} vs {}",
            a.rows(),
            b.rows()
        )));
    }

    if a.integer_storage().is_some() || b.integer_storage().is_some() {
        return hcat_integer_matrices(a, b);
    }

    let new_rows = a.rows();
    let new_cols = a.cols() + b.cols();
    let target = floating_concat_dtype(a, b)?;
    let mut indices = Vec::with_capacity(new_rows * new_cols);

    // Column-major layout: build column-by-column
    for col in 0..new_cols {
        if col < a.cols() {
            for row in 0..a.rows() {
                indices.push((a, row + col * a.rows()));
            }
        } else {
            let bcol = col - a.cols();
            for row in 0..b.rows() {
                indices.push((b, row + bcol * b.rows()));
            }
        }
    }

    floating_concat_tensor(indices, vec![new_rows, new_cols], target)
}

/// Vertically concatenate two matrices [A; B]
/// In language: C = [A; B] creates a matrix with A on top and B below
pub fn vcat_matrices(a: &Tensor, b: &Tensor) -> BuiltinResult<Tensor> {
    // Language semantics: [] acts as a neutral element for concatenation
    if a.rows() == 0 && a.cols() == 0 {
        return Ok(b.clone());
    }
    if b.rows() == 0 && b.cols() == 0 {
        return Ok(a.clone());
    }
    if a.cols() != b.cols() {
        return Err(concat_error(format!(
            "Cannot vertically concatenate matrices with different column counts: {} vs {}",
            a.cols(),
            b.cols()
        )));
    }

    if a.integer_storage().is_some() || b.integer_storage().is_some() {
        return vcat_integer_matrices(a, b);
    }

    let new_rows = a.rows() + b.rows();
    let new_cols = a.cols();
    let target = floating_concat_dtype(a, b)?;
    let mut indices = Vec::with_capacity(new_rows * new_cols);

    // Column-major: each output column contains A's rows followed by B's rows.
    for col in 0..a.cols() {
        for row in 0..a.rows() {
            indices.push((a, row + col * a.rows()));
        }
        for row in 0..b.rows() {
            indices.push((b, row + col * b.rows()));
        }
    }

    floating_concat_tensor(indices, vec![new_rows, new_cols], target)
}

fn floating_concat_dtype(a: &Tensor, b: &Tensor) -> BuiltinResult<NumericDType> {
    match (a.numeric_dtype(), b.numeric_dtype()) {
        (NumericDType::F64, NumericDType::F64) => Ok(NumericDType::F64),
        (NumericDType::F32, NumericDType::F32)
        | (NumericDType::F32, NumericDType::F64)
        | (NumericDType::F64, NumericDType::F32) => Ok(NumericDType::F32),
        (left, right) => Err(concat_error(format!(
            "floating concatenation received unexpected {} and {} storage",
            left.class_name(),
            right.class_name()
        ))),
    }
}

fn floating_concat_tensor(
    indices: Vec<(&Tensor, usize)>,
    shape: Vec<usize>,
    target: NumericDType,
) -> BuiltinResult<Tensor> {
    let storage = match target {
        NumericDType::F64 => NumericStorage::F64(
            indices
                .into_iter()
                .map(|(tensor, index)| floating_value_f64(tensor, index))
                .collect::<BuiltinResult<Vec<_>>>()?,
        ),
        NumericDType::F32 => NumericStorage::F32(
            indices
                .into_iter()
                .map(|(tensor, index)| floating_value_f64(tensor, index).map(|value| value as f32))
                .collect::<BuiltinResult<Vec<_>>>()?,
        ),
        NumericDType::I8
        | NumericDType::I16
        | NumericDType::I32
        | NumericDType::I64
        | NumericDType::U8
        | NumericDType::U16
        | NumericDType::U32
        | NumericDType::U64 => unreachable!("floating concat target is validated"),
    };
    Tensor::from_numeric_storage(storage, shape).map_err(concat_error)
}

fn floating_value_f64(tensor: &Tensor, index: usize) -> BuiltinResult<f64> {
    match tensor.numeric_value_at(index) {
        Some(NumericScalar::F64(value)) => Ok(value),
        Some(NumericScalar::F32(value)) => Ok(f64::from(value)),
        Some(value) => Err(concat_error(format!(
            "floating concatenation received unexpected {} sample",
            value.class_name()
        ))),
        None => Err(concat_error(format!(
            "floating concatenation could not read {} element {index}",
            tensor.numeric_dtype().class_name()
        ))),
    }
}

fn hcat_integer_matrices(a: &Tensor, b: &Tensor) -> BuiltinResult<Tensor> {
    let target = leftmost_tensor_integer_target(a, b)
        .expect("integer hcat path requires at least one integer tensor");
    let new_rows = a.rows();
    let new_cols = a.cols() + b.cols();
    let mut values = Vec::with_capacity(new_rows * new_cols);

    for col in 0..new_cols {
        if col < a.cols() {
            for row in 0..a.rows() {
                values.push(integer_value_at(target, a, row + col * a.rows()));
            }
        } else {
            let bcol = col - a.cols();
            for row in 0..b.rows() {
                values.push(integer_value_at(target, b, row + bcol * b.rows()));
            }
        }
    }

    Tensor::new_integer(target.storage(values), vec![new_rows, new_cols]).map_err(concat_error)
}

fn vcat_integer_matrices(a: &Tensor, b: &Tensor) -> BuiltinResult<Tensor> {
    let target = leftmost_tensor_integer_target(a, b)
        .expect("integer vcat path requires at least one integer tensor");
    let new_rows = a.rows() + b.rows();
    let new_cols = a.cols();
    let mut values = Vec::with_capacity(new_rows * new_cols);

    for col in 0..new_cols {
        for row in 0..a.rows() {
            values.push(integer_value_at(target, a, row + col * a.rows()));
        }
        for row in 0..b.rows() {
            values.push(integer_value_at(target, b, row + col * b.rows()));
        }
    }

    Tensor::new_integer(target.storage(values), vec![new_rows, new_cols]).map_err(concat_error)
}

fn leftmost_tensor_integer_target(a: &Tensor, b: &Tensor) -> Option<IntegerClass> {
    a.integer_storage()
        .map(IntegerClass::from_storage)
        .or_else(|| b.integer_storage().map(IntegerClass::from_storage))
}

fn integer_value_at(target: IntegerClass, tensor: &Tensor, index: usize) -> IntValue {
    match tensor.integer_storage() {
        Some(storage) => target.cast_int(
            &storage
                .value_at(index)
                .expect("integer tensor storage length matches tensor shape"),
        ),
        None => target.cast_scalar(
            floating_value_f64(tensor, index)
                .expect("noninteger concat operand has floating storage"),
        ),
    }
}

/// Concatenate values horizontally - handles mixed scalars and matrices
pub fn hcat_values(values: &[Value]) -> BuiltinResult<Value> {
    if values.is_empty() {
        return Ok(Value::Tensor(
            Tensor::new(vec![], vec![0, 0]).map_err(concat_error)?,
        ));
    }

    // If any operand is a string or string array, perform string-array concatenation
    let has_str = values
        .iter()
        .any(|v| matches!(v, Value::String(_) | Value::StringArray(_)));
    let has_char = values.iter().any(|v| matches!(v, Value::CharArray(_)));
    if has_str {
        // Normalize all to string-arrays, then horizontal concat by columns
        // Determine row count: if any is string array, its rows; if string scalar or numeric scalar, rows=1
        let mut rows: Option<usize> = None;
        let mut cols_total = 0usize;
        let mut blocks: Vec<runmat_value::StringArray> = Vec::new();
        for v in values {
            match v {
                Value::StringArray(sa) => {
                    if rows.is_none() {
                        rows = Some(sa.rows());
                    } else if rows != Some(sa.rows()) {
                        return Err(concat_error("string hcat: row mismatch"));
                    }
                    cols_total += sa.cols();
                    blocks.push(sa.clone());
                }
                Value::String(s) => {
                    let sa = runmat_value::StringArray::from_elements_unbounded(
                        vec![s.clone()],
                        vec![1, 1],
                    )
                    .unwrap();
                    if rows.is_none() {
                        rows = Some(1);
                    } else if rows != Some(1) {
                        return Err(concat_error("string hcat: row mismatch"));
                    }
                    cols_total += 1;
                    blocks.push(sa);
                }
                Value::CharArray(ca) => {
                    // Convert char array to string array by rows
                    if ca.rows == 0 {
                        continue;
                    }
                    if rows.is_none() {
                        rows = Some(ca.rows);
                    } else if rows != Some(ca.rows) {
                        return Err(concat_error("string hcat: row mismatch"));
                    }
                    let mut out: Vec<String> = Vec::with_capacity(ca.rows);
                    for r in 0..ca.rows {
                        let start = r * ca.cols;
                        let s = decode_utf16_code_units(&ca.data()[start..start + ca.cols])
                            .map_err(|error| {
                                concat_utf16_error(
                                    "string hcat: character row is not valid UTF-16 text",
                                    error,
                                )
                            })?;
                        out.push(s);
                    }
                    let sa = runmat_value::StringArray::new(out, vec![ca.rows, 1]).unwrap();
                    cols_total += 1;
                    blocks.push(sa);
                }
                Value::Num(n) => {
                    let sa =
                        runmat_value::StringArray::new(vec![n.to_string()], vec![1, 1]).unwrap();
                    if rows.is_none() {
                        rows = Some(1);
                    } else if rows != Some(1) {
                        return Err(concat_error("string hcat: row mismatch"));
                    }
                    cols_total += 1;
                    blocks.push(sa);
                }
                Value::Complex(re, im) => {
                    let sa = runmat_value::StringArray::new(
                        vec![runmat_value::Value::Complex(*re, *im).to_string()],
                        vec![1, 1],
                    )
                    .unwrap();
                    if rows.is_none() {
                        rows = Some(1);
                    } else if rows != Some(1) {
                        return Err(concat_error("string hcat: row mismatch"));
                    }
                    cols_total += 1;
                    blocks.push(sa);
                }
                Value::Int(i) => {
                    let sa = runmat_value::StringArray::new(vec![i.decimal_string()], vec![1, 1])
                        .unwrap();
                    if rows.is_none() {
                        rows = Some(1);
                    } else if rows != Some(1) {
                        return Err(concat_error("string hcat: row mismatch"));
                    }
                    cols_total += 1;
                    blocks.push(sa);
                }
                Value::Tensor(_) | Value::Cell(_) => {
                    return Err(concat_error(format!(
                        "Cannot concatenate value of type {__vt_v} with string array",
                        __vt_v = crate::value_text!(v)
                    )))
                }
                _ => {
                    return Err(concat_error(format!(
                        "Cannot concatenate value of type {__vt_v} with string array",
                        __vt_v = crate::value_text!(v)
                    )))
                }
            }
        }
        let rows = rows.unwrap_or(0);
        let mut data = Vec::with_capacity(rows * cols_total);
        for cacc in 0..cols_total {
            let _ = cacc;
        }
        // Stitch columns block-by-block in column-major
        for block in &blocks {
            for c in 0..block.cols() {
                for r in 0..rows {
                    let idx = r + c * rows;
                    data.push(block.data()[idx].clone());
                }
            }
        }
        let sa = runmat_value::StringArray::from_elements_unbounded(data, vec![rows, cols_total])
            .map_err(|e| concat_error(format!("string hcat: {e}")))?;
        return Ok(Value::StringArray(sa));
    }

    if has_char {
        let mut rows: Option<usize> = None;
        let mut cols_total = 0usize;
        let mut blocks: Vec<CharArray> = Vec::new();
        for v in values {
            match v {
                Value::CharArray(ca) => {
                    if ca.rows == 0 && ca.cols == 0 {
                        continue;
                    }
                    if rows.is_none() {
                        rows = Some(ca.rows);
                    } else if rows != Some(ca.rows) {
                        return Err(concat_error("char hcat: row mismatch"));
                    }
                    cols_total += ca.cols;
                    blocks.push(ca.clone());
                }
                Value::Num(n) => {
                    let ca = char_array_from_f64(*n)?;
                    if rows.is_none() {
                        rows = Some(1);
                    } else if rows != Some(1) {
                        return Err(concat_error("char hcat: row mismatch"));
                    }
                    cols_total += 1;
                    blocks.push(ca);
                }
                Value::Int(i) => {
                    let ca = char_array_from_int(i)?;
                    if rows.is_none() {
                        rows = Some(1);
                    } else if rows != Some(1) {
                        return Err(concat_error("char hcat: row mismatch"));
                    }
                    cols_total += 1;
                    blocks.push(ca);
                }
                Value::Bool(flag) => {
                    let ca = char_array_from_f64(if *flag { 1.0 } else { 0.0 })?;
                    if rows.is_none() {
                        rows = Some(1);
                    } else if rows != Some(1) {
                        return Err(concat_error("char hcat: row mismatch"));
                    }
                    cols_total += 1;
                    blocks.push(ca);
                }
                _ => {
                    return Err(concat_error(format!(
                        "Cannot concatenate value of type {__vt_v} with char array",
                        __vt_v = crate::value_text!(v)
                    )))
                }
            }
        }
        let rows = rows.unwrap_or(0);
        let mut data: Vec<Utf16CodeUnit> = Vec::with_capacity(rows * cols_total);
        for r in 0..rows {
            for block in &blocks {
                for c in 0..block.cols {
                    data.push(block.data()[r * block.cols + c]);
                }
            }
        }
        let ca = CharArray::from_code_units(data, rows, cols_total)
            .map_err(|e| concat_error(format!("char hcat: {e}")))?;
        return Ok(Value::CharArray(ca));
    }

    if has_symbolic_operand(values) {
        return crate::builtins::array::shape::cat::symbolic::concatenate(1, values.iter());
    }
    if let Some(target) = leftmost_value_integer_target(values) {
        return hcat_integer_values(target, values);
    }

    // Convert all scalars to 1x1 matrices for uniform processing
    let mut matrices = Vec::new();
    let mut _total_cols = 0;
    let mut rows = 0;

    for value in values {
        match value {
            Value::Num(n) => {
                let matrix = Tensor::new_2d(vec![*n], 1, 1).map_err(concat_error)?;
                if rows == 0 {
                    rows = 1;
                } else if rows != 1 {
                    return Err(concat_error(
                        "Cannot concatenate scalar with multi-row matrix",
                    ));
                }
                _total_cols += 1;
                matrices.push(matrix);
            }
            Value::Complex(re, _im) => {
                let matrix = Tensor::new_2d(vec![*re], 1, 1).map_err(concat_error)?; // real part in numeric hcat coercion
                if rows == 0 {
                    rows = 1;
                } else if rows != 1 {
                    return Err(concat_error(
                        "Cannot concatenate scalar with multi-row matrix",
                    ));
                }
                _total_cols += 1;
                matrices.push(matrix);
            }
            Value::Int(i) => {
                let matrix = Tensor::new_2d(vec![i.to_f64()], 1, 1).map_err(concat_error)?;
                if rows == 0 {
                    rows = 1;
                } else if rows != 1 {
                    return Err(concat_error(
                        "Cannot concatenate scalar with multi-row matrix",
                    ));
                }
                _total_cols += 1;
                matrices.push(matrix);
            }
            Value::Tensor(m) => {
                // Skip true empty 0x0 operands (neutral element)
                if m.rows() == 0 && m.cols() == 0 {
                    continue;
                }
                if rows == 0 {
                    rows = m.rows();
                } else if rows != m.rows() {
                    return Err(concat_error(format!(
                        "Cannot concatenate matrices with different row counts: {} vs {}",
                        rows,
                        m.rows()
                    )));
                }
                _total_cols += m.cols();
                matrices.push(m.clone());
            }
            _ => {
                return Err(concat_error(format!(
                    "Cannot concatenate value of type {__vt_value}",
                    __vt_value = crate::value_text!(value)
                )))
            }
        }
    }

    // Now concatenate all matrices horizontally
    if matrices.is_empty() {
        return Ok(Value::Tensor(
            Tensor::new(Vec::new(), vec![0, 0]).map_err(concat_error)?,
        ));
    }
    let mut result = matrices[0].clone();
    for matrix in &matrices[1..] {
        result = hcat_matrices(&result, matrix)?;
    }

    Ok(Value::Tensor(result))
}

/// Concatenate values vertically - handles mixed scalars and matrices
pub fn vcat_values(values: &[Value]) -> BuiltinResult<Value> {
    if values.is_empty() {
        return Ok(Value::Tensor(
            Tensor::new(vec![], vec![0, 0]).map_err(concat_error)?,
        ));
    }

    // If any operand is a string or string array, perform string-array vertical concatenation by stacking rows
    let has_str = values
        .iter()
        .any(|v| matches!(v, Value::String(_) | Value::StringArray(_)));
    let has_char = values.iter().any(|v| matches!(v, Value::CharArray(_)));
    if has_str {
        // Normalize to string-arrays; for scalars, treat as 1x1
        let mut cols: Option<usize> = None;
        let mut rows_total = 0usize;
        let mut blocks: Vec<runmat_value::StringArray> = Vec::new();
        for v in values {
            match v {
                Value::StringArray(sa) => {
                    if cols.is_none() {
                        cols = Some(sa.cols());
                    } else if cols != Some(sa.cols()) {
                        return Err(concat_error("string vcat: column mismatch"));
                    }
                    rows_total += sa.rows();
                    blocks.push(sa.clone());
                }
                Value::String(s) => {
                    let sa = runmat_value::StringArray::from_elements_unbounded(
                        vec![s.clone()],
                        vec![1, 1],
                    )
                    .unwrap();
                    rows_total += 1;
                    if cols.is_none() {
                        cols = Some(1);
                    } else if cols != Some(1) {
                        return Err(concat_error("string vcat: column mismatch"));
                    }
                    blocks.push(sa);
                }
                Value::CharArray(ca) => {
                    if ca.cols == 0 {
                        continue;
                    }
                    let out = decode_utf16_code_units(ca.data()).map_err(|error| {
                        concat_utf16_error(
                            "string vcat: character value is not valid UTF-16 text",
                            error,
                        )
                    })?;
                    let sa = runmat_value::StringArray::new(vec![out], vec![1, 1]).unwrap();
                    rows_total += 1;
                    if cols.is_none() {
                        cols = Some(1);
                    } else if cols != Some(1) {
                        return Err(concat_error("string vcat: column mismatch"));
                    }
                    blocks.push(sa);
                }
                Value::Num(n) => {
                    let sa =
                        runmat_value::StringArray::new(vec![n.to_string()], vec![1, 1]).unwrap();
                    rows_total += 1;
                    if cols.is_none() {
                        cols = Some(1);
                    } else if cols != Some(1) {
                        return Err(concat_error("string vcat: column mismatch"));
                    }
                    blocks.push(sa);
                }
                Value::Complex(re, im) => {
                    let sa = runmat_value::StringArray::new(
                        vec![runmat_value::Value::Complex(*re, *im).to_string()],
                        vec![1, 1],
                    )
                    .unwrap();
                    rows_total += 1;
                    if cols.is_none() {
                        cols = Some(1);
                    } else if cols != Some(1) {
                        return Err(concat_error("string vcat: column mismatch"));
                    }
                    blocks.push(sa);
                }
                Value::Int(i) => {
                    let sa = runmat_value::StringArray::new(vec![i.decimal_string()], vec![1, 1])
                        .unwrap();
                    rows_total += 1;
                    if cols.is_none() {
                        cols = Some(1);
                    } else if cols != Some(1) {
                        return Err(concat_error("string vcat: column mismatch"));
                    }
                    blocks.push(sa);
                }
                _ => {
                    return Err(concat_error(format!(
                        "Cannot concatenate value of type {__vt_v} with string array",
                        __vt_v = crate::value_text!(v)
                    )))
                }
            }
        }
        let cols = cols.unwrap_or(0);
        let mut data = Vec::with_capacity(rows_total * cols);
        // Each output column contains that column from every stacked block.
        for c in 0..cols {
            for block in &blocks {
                for r in 0..block.rows() {
                    let idx = r + c * block.rows();
                    data.push(block.data()[idx].clone());
                }
            }
        }
        let sa = runmat_value::StringArray::from_elements_unbounded(data, vec![rows_total, cols])
            .map_err(|e| concat_error(format!("string vcat: {e}")))?;
        return Ok(Value::StringArray(sa));
    }

    if has_char {
        let mut cols: Option<usize> = None;
        let mut rows_total = 0usize;
        let mut blocks: Vec<CharArray> = Vec::new();
        for v in values {
            match v {
                Value::CharArray(ca) => {
                    if ca.rows == 0 && ca.cols == 0 {
                        continue;
                    }
                    if cols.is_none() {
                        cols = Some(ca.cols);
                    } else if cols != Some(ca.cols) {
                        return Err(concat_error("char vcat: column mismatch"));
                    }
                    rows_total += ca.rows;
                    blocks.push(ca.clone());
                }
                Value::Num(n) => {
                    let ca = char_array_from_f64(*n)?;
                    if cols.is_none() {
                        cols = Some(1);
                    } else if cols != Some(1) {
                        return Err(concat_error("char vcat: column mismatch"));
                    }
                    rows_total += 1;
                    blocks.push(ca);
                }
                Value::Int(i) => {
                    let ca = char_array_from_int(i)?;
                    if cols.is_none() {
                        cols = Some(1);
                    } else if cols != Some(1) {
                        return Err(concat_error("char vcat: column mismatch"));
                    }
                    rows_total += 1;
                    blocks.push(ca);
                }
                Value::Bool(flag) => {
                    let ca = char_array_from_f64(if *flag { 1.0 } else { 0.0 })?;
                    if cols.is_none() {
                        cols = Some(1);
                    } else if cols != Some(1) {
                        return Err(concat_error("char vcat: column mismatch"));
                    }
                    rows_total += 1;
                    blocks.push(ca);
                }
                _ => {
                    return Err(concat_error(format!(
                        "Cannot concatenate value of type {__vt_v} with char array",
                        __vt_v = crate::value_text!(v)
                    )))
                }
            }
        }
        let cols = cols.unwrap_or(0);
        let mut data: Vec<Utf16CodeUnit> = Vec::with_capacity(rows_total * cols);
        for block in &blocks {
            for r in 0..block.rows {
                for c in 0..cols {
                    data.push(block.data()[r * block.cols + c]);
                }
            }
        }
        let ca = CharArray::from_code_units(data, rows_total, cols)
            .map_err(|e| concat_error(format!("char vcat: {e}")))?;
        return Ok(Value::CharArray(ca));
    }

    if has_symbolic_operand(values) {
        return crate::builtins::array::shape::cat::symbolic::concatenate(0, values.iter());
    }
    if let Some(target) = leftmost_value_integer_target(values) {
        return vcat_integer_values(target, values);
    }

    // Convert all scalars to 1x1 matrices for uniform processing
    let mut matrices = Vec::new();
    let mut _total_rows = 0;
    let mut cols = 0;

    for value in values {
        match value {
            Value::Num(n) => {
                let matrix = Tensor::new_2d(vec![*n], 1, 1).map_err(concat_error)?;
                if cols == 0 {
                    cols = 1;
                } else if cols != 1 {
                    return Err(concat_error(
                        "Cannot concatenate scalar with multi-column matrix",
                    ));
                }
                _total_rows += 1;
                matrices.push(matrix);
            }
            Value::Complex(re, _im) => {
                let matrix = Tensor::new_2d(vec![*re], 1, 1).map_err(concat_error)?;
                if cols == 0 {
                    cols = 1;
                } else if cols != 1 {
                    return Err(concat_error(
                        "Cannot concatenate scalar with multi-column matrix",
                    ));
                }
                _total_rows += 1;
                matrices.push(matrix);
            }
            Value::Int(i) => {
                let matrix = Tensor::new_2d(vec![i.to_f64()], 1, 1).map_err(concat_error)?;
                if cols == 0 {
                    cols = 1;
                } else if cols != 1 {
                    return Err(concat_error(
                        "Cannot concatenate scalar with multi-column matrix",
                    ));
                }
                _total_rows += 1;
                matrices.push(matrix);
            }
            Value::Tensor(m) => {
                // Skip true empty 0x0 operands (neutral element)
                if m.rows() == 0 && m.cols() == 0 {
                    continue;
                }
                if cols == 0 {
                    cols = m.cols();
                } else if cols != m.cols() {
                    return Err(concat_error(format!(
                        "Cannot concatenate matrices with different column counts: {} vs {}",
                        cols,
                        m.cols()
                    )));
                }
                _total_rows += m.rows();
                matrices.push(m.clone());
            }
            _ => {
                return Err(concat_error(format!(
                    "Cannot concatenate value of type {__vt_value}",
                    __vt_value = crate::value_text!(value)
                )))
            }
        }
    }

    // Now concatenate all matrices vertically
    if matrices.is_empty() {
        return Ok(Value::Tensor(
            Tensor::new(Vec::new(), vec![0, 0]).map_err(concat_error)?,
        ));
    }
    let mut result = matrices[0].clone();
    for matrix in &matrices[1..] {
        result = vcat_matrices(&result, matrix)?;
    }

    Ok(Value::Tensor(result))
}

fn leftmost_value_integer_target(values: &[Value]) -> Option<IntegerClass> {
    let mut empty_target = None;
    for value in values {
        match value {
            Value::Int(value) => return Some(IntegerClass::from_int_value(value)),
            Value::Tensor(tensor) => {
                if let Some(storage) = tensor.integer_storage() {
                    let target = IntegerClass::from_storage(storage);
                    if !(tensor.rows() == 0 && tensor.cols() == 0) {
                        return Some(target);
                    }
                    empty_target.get_or_insert(target);
                }
            }
            _ => {}
        }
    }
    empty_target
}

fn hcat_integer_values(target: IntegerClass, values: &[Value]) -> BuiltinResult<Value> {
    let mut matrices = Vec::new();
    let mut rows = 0;

    for value in values {
        let matrix = integer_matrix_from_value(target, value)?;
        if matrix.rows() == 0 && matrix.cols() == 0 {
            continue;
        }
        if rows == 0 {
            rows = matrix.rows();
        } else if rows != matrix.rows() {
            return Err(concat_error(format!(
                "Cannot concatenate matrices with different row counts: {} vs {}",
                rows,
                matrix.rows()
            )));
        }
        matrices.push(matrix);
    }

    if matrices.is_empty() {
        return Ok(Value::Tensor(
            Tensor::new_integer(target.storage(Vec::new()), vec![0, 0]).map_err(concat_error)?,
        ));
    }

    let mut result = matrices[0].clone();
    for matrix in &matrices[1..] {
        result = hcat_matrices(&result, matrix)?;
    }
    Ok(Value::Tensor(result))
}

fn vcat_integer_values(target: IntegerClass, values: &[Value]) -> BuiltinResult<Value> {
    let mut matrices = Vec::new();
    let mut cols = 0;

    for value in values {
        let matrix = integer_matrix_from_value(target, value)?;
        if matrix.rows() == 0 && matrix.cols() == 0 {
            continue;
        }
        if cols == 0 {
            cols = matrix.cols();
        } else if cols != matrix.cols() {
            return Err(concat_error(format!(
                "Cannot concatenate matrices with different column counts: {} vs {}",
                cols,
                matrix.cols()
            )));
        }
        matrices.push(matrix);
    }

    if matrices.is_empty() {
        return Ok(Value::Tensor(
            Tensor::new_integer(target.storage(Vec::new()), vec![0, 0]).map_err(concat_error)?,
        ));
    }

    let mut result = matrices[0].clone();
    for matrix in &matrices[1..] {
        result = vcat_matrices(&result, matrix)?;
    }
    Ok(Value::Tensor(result))
}

fn integer_matrix_from_value(target: IntegerClass, value: &Value) -> BuiltinResult<Tensor> {
    match value {
        Value::Int(value) => {
            Tensor::new_integer(target.storage(vec![target.cast_int(value)]), vec![1, 1])
                .map_err(concat_error)
        }
        Value::Num(value) => {
            Tensor::new_integer(target.storage(vec![target.cast_scalar(*value)]), vec![1, 1])
                .map_err(concat_error)
        }
        Value::Tensor(tensor) => {
            let values = match tensor.integer_storage() {
                Some(storage) => integer_values(storage.clone())
                    .iter()
                    .map(|value| target.cast_int(value))
                    .collect(),
                None => (0..tensor.len())
                    .map(|index| {
                        floating_value_f64(tensor, index).map(|value| target.cast_scalar(value))
                    })
                    .collect::<BuiltinResult<Vec<_>>>()?,
            };
            Tensor::new_integer(target.storage(values), tensor.shape().to_vec())
                .map_err(concat_error)
        }
        other => Err(concat_error(format!(
            "Cannot concatenate integer value with type {__vt_other}",
            __vt_other = crate::value_text!(other)
        ))),
    }
}

/// Create a matrix from a 2D array of Values with proper concatenation semantics
/// This handles the case where matrix elements can be variables, not just literals
pub async fn create_matrix_from_values(
    rows: &[Vec<Value>],
) -> BuiltinResult<crate::execution::RootedValue> {
    let _inputs_root =
        crate::execution::RootedValueLease::for_values(rows.iter().flat_map(|row| row.iter()))
            .map_err(|error| error.into_runtime_error())?;
    if rows.is_empty() {
        return crate::execution::RootedValue::new(Value::Tensor(
            Tensor::new(vec![], vec![0, 0]).map_err(concat_error)?,
        ))
        .map_err(|error| error.into_runtime_error());
    }

    // Build each row using horzcat builtin to preserve canonical semantics
    let mut row_matrices = crate::execution::RootedValuesBuilder::with_capacity(rows.len());
    for row in rows {
        let row_value = if row.is_empty() {
            crate::execution::RootedValue::new(Value::Tensor(
                Tensor::new(vec![], vec![0, 0]).map_err(concat_error)?,
            ))
            .map_err(|error| error.into_runtime_error())?
        } else {
            crate::call_builtin_async("horzcat", row).await?
        };
        row_value
            .with_owned(|value| row_matrices.push(value))
            .map_err(|error| error.into_runtime_error())?;
    }
    let row_matrices = row_matrices
        .finish()
        .map_err(|error| error.into_runtime_error())?;

    validate_matrix_row_widths(row_matrices.values())?;

    // Stack rows using vertcat builtin
    if row_matrices.len() == 1 {
        row_matrices.with_owned_output_storage(|values| {
            let value = values
                .try_into_first()
                .map_err(|_| {
                    crate::sequence::sequence_error_to_runtime(
                        runmat_value::ValueSequenceError::SharedOutputStorage,
                    )
                })?
                .expect("one row");
            crate::execution::RootedValue::new(value).map_err(|error| error.into_runtime_error())
        })
    } else {
        crate::call_builtin_async("vertcat", row_matrices.values()).await
    }
}

/// The aggregate owns this structural check after its row expressions have
/// completed. Numeric/logical geometry gets the matrix-literal diagnostic;
/// another concatenation domain retains the selected callee's own error.
/// 0x0, 1x0 and 0x1 operands are skipped in concatenation, as in MATLAB and Octave.
pub(crate) fn is_ignorable_empty_shape(shape: &[usize]) -> bool {
    shape.len() <= 2 && shape.iter().product::<usize>() == 0 && shape.iter().sum::<usize>() <= 1
}

pub(super) fn validate_matrix_row_widths(rows: &[Value]) -> BuiltinResult<()> {
    let mut expected_columns = None;
    for row in rows {
        if matches!(row, Value::Tensor(value) if is_ignorable_empty_shape(value.shape()))
            || matches!(row, Value::LogicalArray(value) if is_ignorable_empty_shape(&value.shape))
        {
            continue;
        }
        let Some(columns) = numeric_matrix_columns(row) else {
            break;
        };
        if let Some(expected) = expected_columns {
            if columns != expected {
                return Err(build_runtime_error(format!(
                    "Cannot vertically concatenate matrices with different column counts: {expected} vs {columns}"
                ))
                .with_identifier("RunMat:MatrixConstruction:Shape")
                .with_source(MatrixConstructionShapeError {
                    expected_columns: expected,
                    actual_columns: columns,
                })
                .build());
            }
        } else {
            expected_columns = Some(columns);
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests;
