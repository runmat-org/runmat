//! MATLAB-compatible `char` builtin with GPU-aware conversion semantics for RunMat.

use runmat_builtins::{
    BuiltinErrorDescriptor, CHAR_ERROR_DIMENSION, CHAR_ERROR_INTERNAL,
    CHAR_ERROR_INVALID_CODEPOINT, CHAR_ERROR_INVALID_INPUT, CHAR_LOGICAL_INPUT_EXTENSION,
    CHAR_RESIDENT_NUMERIC_EXTENSION,
};
use runmat_macros::runtime_builtin;
use runmat_value::{
    CellArray, CharArray, IntValue, LogicalArray, NumericScalar, SparseTensor, StringArray,
    SymbolicArray, Tensor, Utf16CodeUnit, Value,
};

use crate::builtins::common::map_control_flow_with_builtin;
use crate::builtins::common::spec::{
    BroadcastSemantics, BuiltinFusionSpec, BuiltinGpuSpec, ConstantStrategy, GpuOpKind,
    ReductionNaN, ResidencyPolicy, ShapeRequirements,
};
use crate::{build_runtime_error, gather_if_needed_async, BuiltinResult, RuntimeError};

#[runmat_macros::register_gpu_spec(builtin_path = "crate::builtins::strings::core::char")]
pub const GPU_SPEC: BuiltinGpuSpec = BuiltinGpuSpec {
    name: "char",
    op_kind: GpuOpKind::Custom("conversion"),
    supported_precisions: &[],
    broadcast: BroadcastSemantics::None,
    provider_hooks: &[],
    constant_strategy: ConstantStrategy::InlineLiteral,
    residency: ResidencyPolicy::GatherImmediately,
    nan_mode: ReductionNaN::Include,
    two_pass_threshold: None,
    workgroup_size: None,
    accepts_nan_mode: false,
    notes: "Conversion always runs on the CPU. Interactive resident numeric input is undocumented and therefore mode-gated before the gather fallback; output is host character data.",
};

#[runmat_macros::register_fusion_spec(builtin_path = "crate::builtins::strings::core::char")]
pub const FUSION_SPEC: BuiltinFusionSpec = BuiltinFusionSpec {
    name: "char",
    shape: ShapeRequirements::Any,
    constant_strategy: ConstantStrategy::InlineLiteral,
    elementwise: None,
    reduction: None,
    emits_nan: false,
    notes: "Character materialisation runs outside of fusion; results always live on the host.",
};

const BUILTIN_NAME: &str = "char";
const CHAR_SPARSE_DENSE_ELEMENT_LIMIT: usize = 10_000_000;

fn char_error(error: &'static BuiltinErrorDescriptor) -> RuntimeError {
    char_error_with_message(error.message, error)
}

fn char_error_with_message(
    message: impl Into<String>,
    error: &'static BuiltinErrorDescriptor,
) -> RuntimeError {
    let mut builder = build_runtime_error(message).with_builtin(BUILTIN_NAME);
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

fn char_flow(message: impl Into<String>) -> RuntimeError {
    char_error_with_message(message, &CHAR_ERROR_INTERNAL)
}

fn remap_char_flow(err: RuntimeError) -> RuntimeError {
    map_control_flow_with_builtin(err, BUILTIN_NAME)
}

#[runtime_builtin(
    name = "char",
    binding_variant = "default",
    builtin_path = "crate::builtins::strings::core::char"
)]
async fn char_builtin(rest: crate::call::BuiltinArguments) -> crate::BuiltinResult<Value> {
    stack_rows(rest, false).await
}

#[runtime_builtin(
    name = "strvcat",
    binding_variant = "default",
    builtin_path = "crate::builtins::strings::core::char"
)]
async fn strvcat_builtin(rest: crate::call::BuiltinArguments) -> BuiltinResult<Value> {
    stack_rows(rest, true).await
}

async fn stack_rows(rest: crate::call::BuiltinArguments, omit_empty: bool) -> BuiltinResult<Value> {
    if rest.is_empty() {
        let empty = CharArray::from_code_units(Vec::new(), 0, 0)
            .map_err(|_| char_error(&CHAR_ERROR_INTERNAL))?;
        return Ok(Value::CharArray(empty));
    }

    // char(t, fmt) and char(t, fmt, locale) format a datetime array
    // (www.mathworks.com/help/matlab/ref/datetime.char.html).
    if !omit_empty
        && (2..=3).contains(&rest.len())
        && crate::builtins::datetime::is_datetime_object(&rest[0])
    {
        let value = gather_if_needed_async(&rest[0])
            .await
            .map_err(remap_char_flow)?;
        if let Some(array) = crate::builtins::datetime::datetime_char_array_with_format(
            &value,
            &rest[1],
            rest.get(2),
        )? {
            return Ok(Value::CharArray(array));
        }
    }
    // Each trailing dimension indexes pages of padded character rows.
    let string_shape = match rest.first() {
        Some(Value::StringArray(sa)) if !omit_empty && rest.len() == 1 => {
            Some(sa.shape.as_slice().to_vec())
        }
        _ => None,
    };
    let mut rows: Vec<Vec<Utf16CodeUnit>> = Vec::new();
    let mut max_width = 0usize;

    for arg in rest {
        if matches!(&arg, Value::Bool(_) | Value::LogicalArray(_))
            || matches!(&arg, Value::GpuTensor(handle) if runmat_accelerate_api::handle_is_logical(handle))
        {
            crate::compatibility::ensure_builtin_extension_enabled(
                &CHAR_LOGICAL_INPUT_EXTENSION,
                BUILTIN_NAME,
            )?;
        }
        if matches!(&arg, Value::GpuTensor(_)) {
            crate::compatibility::ensure_builtin_extension_enabled(
                &CHAR_RESIDENT_NUMERIC_EXTENSION,
                BUILTIN_NAME,
            )?;
        }
        let gathered = gather_if_needed_async(&arg)
            .await
            .map_err(remap_char_flow)?;
        let mut produced = value_to_char_rows(&gathered)?;
        if omit_empty {
            produced.retain(|row| !row.is_empty());
        }
        for row in &produced {
            if row.len() > max_width {
                max_width = row.len();
            }
        }
        rows.append(&mut produced);
    }

    if rows.is_empty() {
        let empty = CharArray::from_code_units(Vec::new(), 0, 0)
            .map_err(|_| char_error(&CHAR_ERROR_INTERNAL))?;
        return Ok(Value::CharArray(empty));
    }

    let cols = max_width;
    let total_rows = rows.len();
    let mut data = vec![Utf16CodeUnit::from_raw(b' ' as u16); total_rows * cols];
    for (row_idx, row) in rows.into_iter().enumerate() {
        for (col_idx, ch) in row.into_iter().enumerate() {
            if col_idx < cols {
                data[row_idx * cols + col_idx] = ch;
            }
        }
    }

    let shape = if let Some(mut shape) = string_shape {
        shape.insert(1, cols);
        while shape.len() > 2 && shape.last() == Some(&1) {
            shape.pop();
        }
        shape
    } else {
        vec![total_rows, cols]
    };
    let array = CharArray::from_code_units_with_shape(data, shape)
        .map_err(|_| char_error(&CHAR_ERROR_INTERNAL))?;
    Ok(Value::CharArray(array))
}

pub(in crate::builtins::strings) fn value_to_char_rows(
    value: &Value,
) -> BuiltinResult<Vec<Vec<Utf16CodeUnit>>> {
    if let Value::Object(object) = value {
        if let Some(name) = crate::object::resolve::enumeration_member_name(object) {
            return Ok(char_array_rows(&CharArray::new_row(name)));
        }
    }
    if let Some(array) = crate::builtins::datetime::datetime_char_array(value)
        .map_err(|err| char_flow(err.message().to_string()))?
    {
        return Ok(char_array_rows(&array));
    }
    if let Some(array) = crate::builtins::duration::duration_char_array(value)
        .map_err(|err| char_flow(err.message().to_string()))?
    {
        return Ok(char_array_rows(&array));
    }
    if let Some(array) = crate::builtins::datetime::calendar_duration_string_array(value)
        .map_err(|err| char_flow(err.message().to_string()))?
    {
        // char(L): one row per element in column-major order.
        return Ok(array
            .data()
            .iter()
            .map(|text| {
                text.as_str()
                    .unwrap_or("NaN")
                    .encode_utf16()
                    .map(Utf16CodeUnit::from_raw)
                    .collect()
            })
            .collect());
    }
    match value {
        Value::CharArray(ca) => Ok(char_array_rows(ca)),
        Value::String(s) => Ok(vec![match s.as_str() {
            Some(text) => text.encode_utf16().map(Utf16CodeUnit::from_raw).collect(),
            None => {
                return Err(char_error_with_message(
                    "char: a missing string has no character representation",
                    &CHAR_ERROR_INVALID_INPUT,
                ))
            }
        }]),
        Value::Symbolic(expr) => Ok(vec![expr
            .to_string()
            .encode_utf16()
            .map(Utf16CodeUnit::from_raw)
            .collect()]),
        Value::SymbolicArray(array) => symbolic_array_rows(array),
        Value::StringArray(sa) => string_array_rows(sa),
        Value::Num(n) => Ok(vec![vec![number_to_char(*n)?]]),
        Value::Int(i) => Ok(vec![vec![integer_value_to_char(i)?]]),
        Value::Bool(b) => {
            let code = if *b { 1.0 } else { 0.0 };
            Ok(vec![vec![number_to_char(code)?]])
        }
        Value::Tensor(t) => tensor_rows(t),
        Value::SparseTensor(s) => {
            ensure_sparse_dense_conversion(s)?;
            let dense = s.to_dense().map_err(char_flow)?;
            tensor_rows(&dense)
        }
        Value::LogicalArray(la) => logical_rows(la),
        Value::Cell(ca) => cell_rows(ca),
        Value::GpuTensor(_) => Err(char_error(&CHAR_ERROR_INVALID_INPUT)),
        Value::Complex(_, _) | Value::ComplexTensor(_) => Err(char_error_with_message(
            "char: complex inputs are not supported",
            &CHAR_ERROR_INVALID_INPUT,
        )),
        // R2026a char(C): each element of a categorical array becomes one row
        // holding its category name; undefined elements read '<undefined>'.
        Value::Object(object) if object.is_class(runmat_types::standard::CATEGORICAL) => {
            let labels = crate::builtins::table::categorical_observation_labels(object)
                .map_err(remap_char_flow)?;
            Ok(labels
                .iter()
                .map(|label| {
                    label
                        .as_deref()
                        .unwrap_or("<undefined>")
                        .encode_utf16()
                        .map(Utf16CodeUnit::from_raw)
                        .collect()
                })
                .collect())
        }
        Value::Struct(_)
        | Value::StructArray(_)
        | Value::ObjectArray(_)
        | Value::Object(_)
        | Value::HandleObject(_)
        | Value::Listener(_)
        | Value::ScopedFunctionHandle(_)
        | Value::FunctionHandle(_)
        | Value::ExternalFunctionHandle(_)
        | Value::MethodFunctionHandle(_)
        | Value::BoundFunctionHandle(_)
        | Value::Closure(_)
        | Value::ClassRef(_)
        | Value::MException(_)
        | Value::Future(_)
        | Value::Task(_)
        | Value::Pool(_)
        | Value::Job(_)
        | Value::Distributed(_)
        | Value::Composite(_)
        | Value::Foreign(_)
        | Value::OutputList(_) => Err(char_error_with_message(
            format!("char: unsupported input type {}", crate::value_text!(value)),
            &CHAR_ERROR_INVALID_INPUT,
        )),
    }
}

fn char_array_rows(ca: &CharArray) -> Vec<Vec<Utf16CodeUnit>> {
    let mut rows = Vec::with_capacity(ca.rows);
    for r in 0..ca.rows {
        let mut row = Vec::with_capacity(ca.cols);
        for c in 0..ca.cols {
            row.push(ca.data()[r * ca.cols + c]);
        }
        rows.push(row);
    }
    rows
}

fn string_array_rows(sa: &StringArray) -> BuiltinResult<Vec<Vec<Utf16CodeUnit>>> {
    if sa.data().iter().any(|s| s.as_str().is_none()) {
        return Err(char_error_with_message(
            "char: a missing string has no character representation",
            &CHAR_ERROR_INVALID_INPUT,
        ));
    }
    Ok(sa
        .data()
        .iter()
        .map(|element| {
            element
                .as_str()
                .unwrap_or_default()
                .encode_utf16()
                .map(Utf16CodeUnit::from_raw)
                .collect()
        })
        .collect())
}

fn symbolic_array_rows(array: &SymbolicArray) -> BuiltinResult<Vec<Vec<Utf16CodeUnit>>> {
    ensure_two_dimensional(&array.shape, "char")?;
    let (rows, cols) = infer_rows_cols(&array.shape, array.data().len());
    if rows == 0 {
        return Ok(Vec::new());
    }
    let mut out = Vec::with_capacity(rows);
    for r in 0..rows {
        let mut row = Vec::new();
        for c in 0..cols {
            if cols == 0 {
                continue;
            }
            let idx = r + c * rows;
            row.extend(
                array.data()[idx]
                    .to_string()
                    .encode_utf16()
                    .map(Utf16CodeUnit::from_raw),
            );
        }
        out.push(row);
    }
    Ok(out)
}

fn tensor_rows(t: &Tensor) -> BuiltinResult<Vec<Vec<Utf16CodeUnit>>> {
    ensure_two_dimensional(t.shape(), "char")?;
    let element_len = t.len();
    let (rows, cols) = infer_rows_cols(t.shape(), element_len);
    if rows == 0 {
        return Ok(Vec::new());
    }
    let mut out = Vec::with_capacity(rows);
    for r in 0..rows {
        let mut row = Vec::with_capacity(cols);
        for c in 0..cols {
            if cols == 0 {
                continue;
            }
            let idx = r + c * rows;
            let value = t.numeric_value_at(idx).ok_or_else(|| {
                char_error_with_message(
                    "char: numeric storage length does not match tensor shape",
                    &CHAR_ERROR_INTERNAL,
                )
            })?;
            let ch = match value {
                NumericScalar::F64(value) => number_to_char(value)?,
                NumericScalar::F32(value) => number_to_char(f64::from(value))?,
                value => integer_value_to_char(
                    &value
                        .into_int_value()
                        .expect("non-floating numeric scalar is integer"),
                )?,
            };
            row.push(ch);
        }
        out.push(row);
    }
    Ok(out)
}

fn logical_rows(la: &LogicalArray) -> BuiltinResult<Vec<Vec<Utf16CodeUnit>>> {
    ensure_two_dimensional(&la.shape, "char")?;
    let (rows, cols) = infer_rows_cols(&la.shape, la.data.len());
    if rows == 0 {
        return Ok(Vec::new());
    }
    let mut out = Vec::with_capacity(rows);
    for r in 0..rows {
        let mut row = Vec::with_capacity(cols);
        for c in 0..cols {
            if cols == 0 {
                continue;
            }
            let idx = r + c * rows;
            let code = if la.data[idx] != 0 { 1.0 } else { 0.0 };
            row.push(number_to_char(code)?);
        }
        out.push(row);
    }
    Ok(out)
}

fn cell_rows(ca: &CellArray) -> BuiltinResult<Vec<Vec<Utf16CodeUnit>>> {
    let mut rows = Vec::with_capacity(ca.data().len());
    for ptr in ca.data() {
        if !matches!(ptr, Value::CharArray(_) | Value::String(_))
            && !matches!(ptr,Value::StringArray(s) if s.data().len()==1)
        {
            return Err(char_error_with_message(
                "char: cell elements must be character vectors or string scalars",
                &CHAR_ERROR_INVALID_INPUT,
            ));
        }
        let mut converted = value_to_char_rows(ptr)?;
        match converted.len() {
            0 => rows.push(Vec::new()),
            1 => rows.push(converted.remove(0)),
            _ => {
                return Err(char_error_with_message(
                    "char: cell elements must be character vectors or string scalars",
                    &CHAR_ERROR_INVALID_INPUT,
                ))
            }
        }
    }
    Ok(rows)
}

fn ensure_sparse_dense_conversion(sparse: &SparseTensor) -> BuiltinResult<()> {
    let total_elements = sparse.rows.checked_mul(sparse.cols).ok_or_else(|| {
        char_error_with_message(
            "char: sparse matrix dimensions overflow",
            &CHAR_ERROR_INVALID_INPUT,
        )
    })?;
    if total_elements > CHAR_SPARSE_DENSE_ELEMENT_LIMIT {
        return Err(char_error_with_message(
            format!(
                "char: cannot convert sparse tensor {}x{} with {} stored entries to dense character array ({} elements exceeds safe threshold)",
                sparse.rows,
                sparse.cols,
                sparse.nnz(),
                total_elements
            ),
            &CHAR_ERROR_INVALID_INPUT,
        ));
    }
    Ok(())
}

/// Apply the existing scalar char conversion without a row or character buffer.
pub(crate) fn scalar_code_unit(value: &Value) -> BuiltinResult<Utf16CodeUnit> {
    match value {
        Value::Num(value) => number_to_char(*value),
        Value::Int(value) => integer_value_to_char(value),
        Value::Bool(value) => Ok(Utf16CodeUnit::from_raw(u16::from(u8::from(*value)))),
        Value::Tensor(value) if value.len() == 1 => {
            match value.numeric_value_at(0).expect("scalar numeric storage") {
                NumericScalar::F64(value) => number_to_char(value),
                NumericScalar::F32(value) => number_to_char(f64::from(value)),
                value => integer_value_to_char(&value.into_int_value().expect("native integer")),
            }
        }
        Value::CharArray(value) if value.data().len() == 1 => {
            value
                .validate_layout()
                .map_err(|error| char_error_with_message(error, &CHAR_ERROR_INVALID_INPUT))?;
            Ok(value.data()[0])
        }
        Value::String(value) => text_code_unit(value),
        Value::StringArray(value) if value.data().len() == 1 => text_code_unit(&value.data()[0]),
        _ => Err(char_error_with_message(
            "char: expected one scalar code unit",
            &CHAR_ERROR_INVALID_INPUT,
        )),
    }
}
fn text_code_unit(value: &runmat_value::StringElement) -> BuiltinResult<Utf16CodeUnit> {
    let Some(value) = value.as_str() else {
        return Err(char_error_with_message(
            "char: a missing string has no scalar code unit",
            &CHAR_ERROR_INVALID_INPUT,
        ));
    };
    let mut units = value.encode_utf16();
    let Some(unit) = units.next() else {
        return Err(char_error_with_message(
            "char: an empty string has no scalar code unit",
            &CHAR_ERROR_INVALID_INPUT,
        ));
    };
    if units.next().is_some() {
        return Err(char_error_with_message(
            "char: expected one UTF16 code unit",
            &CHAR_ERROR_INVALID_INPUT,
        ));
    }
    Ok(Utf16CodeUnit::from_raw(unit))
}
fn number_to_char(value: f64) -> BuiltinResult<Utf16CodeUnit> {
    if !value.is_finite() {
        return Err(char_error_with_message(
            "char: numeric inputs must be finite",
            &CHAR_ERROR_INVALID_CODEPOINT,
        ));
    }
    let code_unit = value.trunc().clamp(0.0, u16::MAX as f64) as u16;
    Ok(Utf16CodeUnit::from_raw(code_unit))
}

fn integer_value_to_char(value: &IntValue) -> BuiltinResult<Utf16CodeUnit> {
    let code_unit = match value {
        IntValue::I8(value) => signed_integer_to_code_unit(*value as i128),
        IntValue::I16(value) => signed_integer_to_code_unit(*value as i128),
        IntValue::I32(value) => signed_integer_to_code_unit(*value as i128),
        IntValue::I64(value) => signed_integer_to_code_unit(*value as i128),
        IntValue::U8(value) => unsigned_integer_to_code_unit(*value as u128),
        IntValue::U16(value) => unsigned_integer_to_code_unit(*value as u128),
        IntValue::U32(value) => unsigned_integer_to_code_unit(*value as u128),
        IntValue::U64(value) => unsigned_integer_to_code_unit(*value as u128),
    };
    Ok(Utf16CodeUnit::from_raw(code_unit))
}

fn signed_integer_to_code_unit(value: i128) -> u16 {
    value.clamp(0, u16::MAX as i128) as u16
}

fn unsigned_integer_to_code_unit(value: u128) -> u16 {
    value.min(u16::MAX as u128) as u16
}

fn ensure_two_dimensional(shape: &[usize], context: &str) -> BuiltinResult<()> {
    if shape.len() <= 2 {
        return Ok(());
    }
    if shape.iter().skip(2).all(|&d| d == 1) {
        return Ok(());
    }
    Err(char_error_with_message(
        format!("{context}: inputs must be 2-D"),
        &CHAR_ERROR_DIMENSION,
    ))
}

fn infer_rows_cols(shape: &[usize], len: usize) -> (usize, usize) {
    match shape.len() {
        0 => {
            if len == 0 {
                (0, 0)
            } else {
                (1, 1)
            }
        }
        1 => (1, shape[0]),
        2 => (shape[0], shape[1]),
        _ => {
            let rows = shape[0];
            let cols = if shape.len() > 1 { shape[1] } else { 1 };
            (rows, cols)
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::builtins::common::test_support;
    use runmat_builtins::CHAR_EXTENSIONS;
    use runmat_value::{IntegerStorage, NumericStorage, StringArray, SymbolicArray, SymbolicExpr};

    fn char_builtin(rest: Vec<Value>) -> BuiltinResult<Value> {
        futures::executor::block_on(super::char_builtin(
            crate::builtins::common::test_support::builtin_arguments(rest),
        ))
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn char_numeric_low_rank_inputs_keep_row_character_geometry() {
        let scalar = char_builtin(vec![Value::Tensor(
            Tensor::new(vec![65.0], Vec::new()).unwrap(),
        )])
        .expect("rank-zero character code");
        let Value::CharArray(scalar) = scalar else {
            panic!("character array expected")
        };
        assert_eq!((scalar.rows, scalar.cols), (1, 1));
        assert_eq!(scalar.data(), runmat_value::encode_utf16_code_units("A"));

        let vector = char_builtin(vec![Value::Tensor(
            Tensor::new(vec![65.0, 66.0], vec![2]).unwrap(),
        )])
        .expect("rank-one character codes");
        let Value::CharArray(vector) = vector else {
            panic!("character array expected")
        };
        assert_eq!((vector.rows, vector.cols), (1, 2));
        assert_eq!(vector.data(), runmat_value::encode_utf16_code_units("AB"));
    }

    fn error_message(err: crate::RuntimeError) -> String {
        err.message().to_string()
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn char_no_arguments_returns_empty() {
        let result = char_builtin(Vec::new()).expect("char");
        match result {
            Value::CharArray(ca) => {
                assert_eq!(ca.rows, 0);
                assert_eq!(ca.cols, 0);
                assert!(ca.data().is_empty());
            }
            other => panic!("expected char array, got {other:?}"),
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn char_from_string_scalar() {
        let value = Value::String("RunMat".to_string().into());
        let result = char_builtin(vec![value]).expect("char");
        match result {
            Value::CharArray(ca) => {
                assert_eq!(ca.rows, 1);
                assert_eq!(ca.cols, 6);
                assert_eq!(ca.data(), runmat_value::encode_utf16_code_units("RunMat"));
            }
            other => panic!("expected char array, got {other:?}"),
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn char_from_numeric_tensor() {
        let tensor =
            Tensor::new(vec![82.0, 85.0, 78.0, 77.0, 65.0, 84.0], vec![1, 6]).expect("tensor");
        let result = char_builtin(vec![Value::Tensor(tensor)]).expect("char");
        match result {
            Value::CharArray(ca) => {
                assert_eq!(ca.rows, 1);
                assert_eq!(ca.cols, 6);
                assert_eq!(ca.data(), runmat_value::encode_utf16_code_units("RUNMAT"));
            }
            other => panic!("expected char array, got {other:?}"),
        }
    }

    #[test]
    fn char_from_native_single_tensor_reads_authoritative_storage() {
        let tensor =
            Tensor::from_numeric_storage(NumericStorage::F32(vec![82.0, 77.0]), vec![1, 2])
                .expect("single tensor");
        let result = char_builtin(vec![Value::Tensor(tensor)]).expect("char");
        match result {
            Value::CharArray(array) => {
                assert_eq!(array.data(), runmat_value::encode_utf16_code_units("RM"))
            }
            other => panic!("expected char array, got {other:?}"),
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn char_from_typed_integer_tensor_reads_exact_storage_without_mirror() {
        let tensor = Tensor::new_integer(IntegerStorage::U64(vec![82, u64::MAX]), vec![1, 2])
            .expect("typed tensor");

        let result = char_builtin(vec![Value::Tensor(tensor)]).expect("char");
        match result {
            Value::CharArray(ca) => {
                assert_eq!(ca.rows, 1);
                assert_eq!(ca.cols, 2);
                assert_eq!(
                    ca.data(),
                    runmat_value::encode_utf16_code_units("R\u{FFFF}")
                );
            }
            other => panic!("expected char array, got {other:?}"),
        }
    }

    #[test]
    fn char_reads_every_integer_tensor_storage_class() {
        for storage in [
            IntegerStorage::I8(vec![65]),
            IntegerStorage::I16(vec![65]),
            IntegerStorage::I32(vec![65]),
            IntegerStorage::I64(vec![65]),
            IntegerStorage::U8(vec![65]),
            IntegerStorage::U16(vec![65]),
            IntegerStorage::U32(vec![65]),
            IntegerStorage::U64(vec![65]),
        ] {
            let tensor = Tensor::new_integer(storage, vec![1, 1]).expect("typed tensor");
            let Value::CharArray(array) = char_builtin(vec![Value::Tensor(tensor)]).expect("char")
            else {
                panic!("expected char array");
            };
            assert_eq!(array.data(), runmat_value::encode_utf16_code_units("A"));
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn char_clamps_negative_typed_integer_storage_without_mirror() {
        let tensor =
            Tensor::new_integer(IntegerStorage::I16(vec![-1]), vec![1, 1]).expect("typed tensor");

        let Value::CharArray(array) = char_builtin(vec![Value::Tensor(tensor)]).expect("char")
        else {
            panic!("expected char array");
        };
        assert_eq!(array.data(), vec![Utf16CodeUnit::from_raw(0)]);
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn char_clamps_out_of_range_uint64_storage_without_mirror() {
        let tensor = Tensor::new_integer(IntegerStorage::U64(vec![0x110000]), vec![1, 1])
            .expect("typed tensor");

        let Value::CharArray(array) = char_builtin(vec![Value::Tensor(tensor)]).expect("char")
        else {
            panic!("expected char array");
        };
        assert_eq!(
            array.data(),
            runmat_value::encode_utf16_code_units("\u{FFFF}")
        );
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn char_from_string_array_with_padding() {
        let data = vec!["cat".to_string(), "giraffe".to_string()];
        let sa = StringArray::new(data, vec![2, 1]).expect("string array");
        let result = char_builtin(vec![Value::StringArray(sa)]).expect("char from string array");
        match result {
            Value::CharArray(ca) => {
                assert_eq!(ca.rows, 2);
                assert_eq!(ca.cols, 7);
                assert_eq!(
                    ca.data(),
                    runmat_value::encode_utf16_code_units("cat    giraffe")
                );
            }
            other => panic!("expected char array, got {other:?}"),
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn char_from_cell_array_of_strings() {
        let mixed = CellArray::new(
            vec![Value::CharArray(CharArray::new_row("a")), Value::Num(1.)],
            1,
            2,
        )
        .unwrap();
        for input in [
            Value::Cell(mixed),
            Value::String(runmat_value::StringElement::Missing),
        ] {
            assert!(char_builtin(vec![input]).is_err());
        }
        let cell = CellArray::new(
            vec![
                Value::from("north"),
                Value::from("east"),
                Value::from("west"),
            ],
            3,
            1,
        )
        .expect("cell array");
        let result = char_builtin(vec![Value::Cell(cell)]).expect("char");
        match result {
            Value::CharArray(ca) => {
                assert_eq!(ca.rows, 3);
                assert_eq!(ca.cols, 5);
                assert_eq!(
                    ca.data(),
                    runmat_value::encode_utf16_code_units("northeast west ")
                );
            }
            other => panic!("expected char array, got {other:?}"),
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn char_numeric_and_text_arguments_concatenate() {
        let text = Value::String("hi".to_string().into());
        let codes = Tensor::new(vec![65.0, 66.0], vec![1, 2]).expect("tensor");
        let result = char_builtin(vec![text, Value::Tensor(codes)]).expect("char");
        match result {
            Value::CharArray(ca) => {
                assert_eq!(ca.rows, 2);
                assert_eq!(ca.cols, 2);
                assert_eq!(ca.data(), runmat_value::encode_utf16_code_units("hiAB"));
            }
            other => panic!("expected char array, got {other:?}"),
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn char_gpu_tensor_round_trip() {
        let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
        test_support::with_test_provider(|provider| {
            let tensor = Tensor::new(vec![82.0, 85.0, 78.0], vec![1, 3]).expect("tensor");
            let view = runmat_accelerate_api::HostTensorView {
                data: &tensor.materialize_f64(),
                shape: tensor.shape(),
            };
            let handle = provider.upload(&view).expect("upload");
            let result = char_builtin(vec![Value::GpuTensor(handle)]).expect("char");
            match result {
                Value::CharArray(ca) => {
                    assert_eq!(ca.rows, 1);
                    assert_eq!(ca.cols, 3);
                    assert_eq!(ca.data(), runmat_value::encode_utf16_code_units("RUN"));
                }
                other => panic!("expected char array, got {other:?}"),
            }
        });
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn char_truncates_floating_numeric_toward_zero() {
        let Value::CharArray(array) = char_builtin(vec![Value::Num(65.9)]).expect("char") else {
            panic!("expected char array");
        };
        assert_eq!(array.data(), runmat_value::encode_utf16_code_units("A"));
    }

    #[test]
    fn char_supports_all_integer_classes_and_preserves_utf16_code_units() {
        let values = [
            IntValue::I8(65),
            IntValue::I16(65),
            IntValue::I32(65),
            IntValue::I64(65),
            IntValue::U8(65),
            IntValue::U16(65),
            IntValue::U32(65),
            IntValue::U64(65),
        ];
        for value in values {
            let Value::CharArray(array) = char_builtin(vec![Value::Int(value)]).expect("char")
            else {
                panic!("expected char array");
            };
            assert_eq!(array.data(), runmat_value::encode_utf16_code_units("A"));
        }

        let Value::CharArray(array) = char_builtin(vec![Value::Int(IntValue::U16(0xD800))])
            .expect("char retains unpaired UTF-16 code units")
        else {
            panic!("expected char array");
        };
        assert_eq!(
            array.data(),
            [runmat_value::Utf16CodeUnit::from_raw(0xD800)]
        );
        assert_eq!(array.shape(), [1, 1]);
    }

    #[test]
    fn char_logical_extension_is_ordered_and_mode_gated_before_conversion() {
        assert_eq!(CHAR_EXTENSIONS[0].id, "char-logical-input");
        assert_eq!(CHAR_EXTENSIONS[1].id, "char-resident-numeric-input");

        let _guard = crate::compatibility::push_runmat_extensions_enabled(false);
        let err = char_builtin(vec![Value::Bool(true)]).expect_err("logical extension gate");
        assert_eq!(
            err.identifier(),
            CHAR_LOGICAL_INPUT_EXTENSION.error_identifier
        );
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn char_rejects_high_dimension_tensor() {
        let tensor =
            Tensor::new(vec![65.0, 66.0], vec![1, 1, 2]).expect("tensor construction failed");
        let err = error_message(
            char_builtin(vec![Value::Tensor(tensor)]).expect_err("should reject >2D tensor"),
        );
        assert!(err.contains("2-D"), "expected dimension error, got {err}");
    }

    #[test]
    fn char_rejects_oversized_sparse_tensor_before_densifying() {
        let sparse = SparseTensor::zeros(CHAR_SPARSE_DENSE_ELEMENT_LIMIT + 1, 1);
        let err = char_builtin(vec![Value::SparseTensor(sparse)]).unwrap_err();

        assert_eq!(err.identifier(), Some("RunMat:char:InvalidInput"));
        assert!(err.message().contains("exceeds safe threshold"));
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn char_string_array_column_major_order() {
        let strings =
            StringArray::new(vec!["aa".to_owned(), "abc".to_owned()], vec![1, 2]).unwrap();
        let Value::CharArray(chars) = char_builtin(vec![Value::StringArray(strings)]).unwrap()
        else {
            panic!("expected characters")
        };
        assert_eq!(chars.shape(), &[1, 3, 2]);
        assert_eq!(
            chars.data(),
            runmat_value::encode_utf16_code_units("aa abc")
        );
        let data = vec![
            "c0r0".to_string(),
            "c0r1".to_string(),
            "c1r0".to_string(),
            "c1r1".to_string(),
        ];
        let sa = StringArray::new(data, vec![2, 2]).expect("string array");
        let result = char_builtin(vec![Value::StringArray(sa)]).expect("char");
        match result {
            Value::CharArray(ca) => {
                assert_eq!(ca.shape(), &[2, 4, 2]);
                assert_eq!(
                    ca.data(),
                    runmat_value::encode_utf16_code_units("c0r0c0r1c1r0c1r1")
                );
            }
            other => panic!("expected char array, got {other:?}"),
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn char_symbolic_array_preserves_matrix_rows() {
        let array = SymbolicArray::new(
            vec![
                SymbolicExpr::variable("x"),
                SymbolicExpr::variable("z"),
                SymbolicExpr::variable("y"),
                SymbolicExpr::variable("w"),
            ],
            vec![2, 2],
        )
        .expect("symbolic array");

        let result = char_builtin(vec![Value::SymbolicArray(array)]).expect("char");

        match result {
            Value::CharArray(ca) => {
                assert_eq!(ca.rows, 2);
                assert_eq!(ca.cols, 2);
                assert_eq!(ca.data(), runmat_value::encode_utf16_code_units("xyzw"));
            }
            other => panic!("expected char array, got {other:?}"),
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn char_symbolic_array_pads_multi_character_rows() {
        let array = SymbolicArray::new(
            vec![
                SymbolicExpr::variable("x1"),
                SymbolicExpr::variable("y"),
                SymbolicExpr::variable("theta"),
                SymbolicExpr::variable("z"),
            ],
            vec![2, 2],
        )
        .expect("symbolic array");

        let result = char_builtin(vec![Value::SymbolicArray(array)]).expect("char");

        match result {
            Value::CharArray(ca) => {
                assert_eq!(ca.rows, 2);
                assert_eq!(ca.cols, 7);
                assert_eq!(
                    runmat_value::decode_utf16_code_units(ca.data()).unwrap(),
                    "x1thetayz     "
                );
            }
            other => panic!("expected char array, got {other:?}"),
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn char_symbolic_one_dimensional_array_is_row_vector() {
        let array = SymbolicArray::new(
            vec![SymbolicExpr::variable("x"), SymbolicExpr::variable("y")],
            vec![2],
        )
        .expect("symbolic array");

        let result = char_builtin(vec![Value::SymbolicArray(array)]).expect("char");

        match result {
            Value::CharArray(ca) => {
                assert_eq!(ca.rows, 1);
                assert_eq!(ca.cols, 2);
                assert_eq!(ca.data(), runmat_value::encode_utf16_code_units("xy"));
            }
            other => panic!("expected char array, got {other:?}"),
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn char_preserves_string_pages() {
        let sa = StringArray::new(vec!["a".to_string(), "bc".to_string()], vec![1, 1, 2]).unwrap();
        let Value::CharArray(chars) = char_builtin(vec![Value::StringArray(sa)]).unwrap() else {
            panic!("expected characters")
        };
        assert_eq!(chars.shape(), &[1, 2, 1, 2]);
        assert_eq!(chars.data(), runmat_value::encode_utf16_code_units("a bc"));
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn char_rejects_complex_input() {
        let err =
            error_message(char_builtin(vec![Value::Complex(1.0, 2.0)]).expect_err("complex input"));
        assert!(
            err.contains("complex"),
            "expected complex error message, got {err}"
        );
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    #[cfg(feature = "wgpu")]
    fn char_wgpu_numeric_codes_matches_cpu() {
        use runmat_accelerate::backend::wgpu::provider::{
            register_wgpu_provider, WgpuProviderOptions,
        };

        let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
        let _ = register_wgpu_provider(WgpuProviderOptions::default());

        let tensor = Tensor::new(vec![82.0, 85.0, 78.0], vec![1, 3]).unwrap();
        let cpu = char_builtin(vec![Value::Tensor(tensor.clone())]).expect("char cpu");

        let view = runmat_accelerate_api::HostTensorView {
            data: &tensor.materialize_f64(),
            shape: tensor.shape(),
        };
        let handle = runmat_accelerate_api::provider()
            .expect("wgpu provider")
            .upload(&view)
            .expect("upload");
        let gpu = char_builtin(vec![Value::GpuTensor(handle)]).expect("char gpu");

        match (cpu, gpu) {
            (Value::CharArray(expected), Value::CharArray(actual)) => {
                assert_eq!(actual, expected);
            }
            other => panic!("unexpected results {other:?}"),
        }
    }
}
