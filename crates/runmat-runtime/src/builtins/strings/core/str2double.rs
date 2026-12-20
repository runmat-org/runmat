//! MATLAB-compatible `str2double` builtin with GPU-aware semantics for RunMat.

use std::borrow::Cow;

use runmat_builtins::BuiltinErrorDescriptor;
use runmat_macros::runtime_builtin;
use runmat_value::{
    decode_utf16_code_units, CellArray, CharArray, StringArray, Tensor, Utf16CodeUnit, Value,
};

use crate::builtins::common::map_control_flow_with_builtin;
use crate::builtins::common::spec::{
    BroadcastSemantics, BuiltinFusionSpec, BuiltinGpuSpec, ConstantStrategy, GpuOpKind,
    ReductionNaN, ResidencyPolicy, ShapeRequirements,
};
use crate::builtins::common::tensor;
use crate::builtins::strings::common::contains_numeric_or_resident_text_input;
use crate::{build_runtime_error, gather_if_needed_async, BuiltinResult, RuntimeError};
use runmat_builtins::{
    STR2DOUBLE_DESCRIPTOR, STR2DOUBLE_ERROR_INTERNAL, STR2DOUBLE_ERROR_INVALID_CELL_ELEMENT,
    STR2DOUBLE_ERROR_INVALID_INPUT, STR2DOUBLE_ERROR_TOO_MANY_OUTPUTS,
};

#[runmat_macros::register_gpu_spec(builtin_path = "crate::builtins::strings::core::str2double")]
pub const GPU_SPEC: BuiltinGpuSpec = BuiltinGpuSpec {
    name: "str2double",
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
    notes: "Parses text on the CPU; numeric GPU-resident inputs reject before provider access.",
};

#[runmat_macros::register_fusion_spec(builtin_path = "crate::builtins::strings::core::str2double")]
pub const FUSION_SPEC: BuiltinFusionSpec = BuiltinFusionSpec {
    name: "str2double",
    shape: ShapeRequirements::Any,
    constant_strategy: ConstantStrategy::InlineLiteral,
    elementwise: None,
    reduction: None,
    emits_nan: true,
    notes: "Conversion builtin; not eligible for fusion and materialises host-side doubles.",
};

const BUILTIN_NAME: &str = "str2double";

fn str2double_error(error: &'static BuiltinErrorDescriptor) -> RuntimeError {
    str2double_error_with_message(error.message, error)
}

fn str2double_error_with_message(
    message: impl Into<String>,
    error: &'static BuiltinErrorDescriptor,
) -> RuntimeError {
    let mut builder = build_runtime_error(message).with_builtin(BUILTIN_NAME);
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

fn remap_str2double_flow(err: RuntimeError) -> RuntimeError {
    map_control_flow_with_builtin(err, BUILTIN_NAME)
}

#[runtime_builtin(
    name = "str2double",
    binding_variant = "default",
    builtin_path = "crate::builtins::strings::core::str2double"
)]
async fn str2double_builtin(value: Value) -> crate::BuiltinResult<Value> {
    crate::output_count::validate_fixed_outputs(
        &STR2DOUBLE_DESCRIPTOR,
        &STR2DOUBLE_ERROR_TOO_MANY_OUTPUTS,
        BUILTIN_NAME,
    )?;
    if contains_numeric_or_resident_text_input(&value) {
        return Err(str2double_error(&STR2DOUBLE_ERROR_INVALID_INPUT));
    }
    let gathered = gather_if_needed_async(&value)
        .await
        .map_err(remap_str2double_flow)?;
    match gathered {
        Value::String(text) => Ok(Value::Num(
            text.as_str().map_or(f64::NAN, parse_numeric_scalar),
        )),
        Value::StringArray(array) => str2double_string_array(array),
        Value::CharArray(array) => str2double_char_array(array),
        Value::Cell(cell) => str2double_cell_array(cell),
        _ => Err(str2double_error(&STR2DOUBLE_ERROR_INVALID_INPUT)),
    }
}

fn str2double_string_array(array: StringArray) -> BuiltinResult<Value> {
    let (data, shape, _, _) = array.into_parts();
    let mut values = Vec::with_capacity(data.len());
    for text in &data {
        values.push(text.as_str().map_or(f64::NAN, parse_numeric_scalar));
    }
    let tensor =
        Tensor::new(values, shape).map_err(|_| str2double_error(&STR2DOUBLE_ERROR_INTERNAL))?;
    Ok(tensor::tensor_into_value(tensor))
}

fn str2double_char_array(array: CharArray) -> BuiltinResult<Value> {
    let rows = array.rows;
    let cols = array.cols;
    let mut values = Vec::with_capacity(rows);
    for row in 0..rows {
        let start = row * cols;
        let end = start + cols;
        let row_text = decode_chars(&array.data()[start..end])?;
        values.push(parse_numeric_scalar(&row_text));
    }
    let tensor = Tensor::new(values, vec![rows, 1])
        .map_err(|_| str2double_error(&STR2DOUBLE_ERROR_INTERNAL))?;
    Ok(tensor::tensor_into_value(tensor))
}

fn str2double_cell_array(cell: CellArray) -> BuiltinResult<Value> {
    let (data, _, rows, cols) = cell.into_parts();
    let mut values = Vec::with_capacity(rows * cols);
    for col in 0..cols {
        for row in 0..rows {
            let idx = row * cols + col;
            let element: &Value = &data[idx];
            let numeric = match element {
                Value::String(text) => text.as_str().map_or(f64::NAN, parse_numeric_scalar),
                Value::StringArray(sa) if sa.data().len() == 1 => {
                    sa.data()[0].as_str().map_or(f64::NAN, parse_numeric_scalar)
                }
                Value::CharArray(char_vec)
                    if char_vec.rows == 1 || (char_vec.rows == 0 && char_vec.cols == 0) =>
                {
                    let row_text = decode_chars(char_vec.data())?;
                    parse_numeric_scalar(&row_text)
                }
                Value::CharArray(_) => {
                    return Err(str2double_error(&STR2DOUBLE_ERROR_INVALID_CELL_ELEMENT));
                }
                _ => return Err(str2double_error(&STR2DOUBLE_ERROR_INVALID_CELL_ELEMENT)),
            };
            values.push(numeric);
        }
    }
    let tensor = Tensor::new(values, vec![rows, cols])
        .map_err(|_| str2double_error(&STR2DOUBLE_ERROR_INTERNAL))?;
    Ok(tensor::tensor_into_value(tensor))
}

fn decode_chars(units: &[Utf16CodeUnit]) -> BuiltinResult<String> {
    decode_utf16_code_units(units).map_err(|source| {
        let mut builder = build_runtime_error("str2double: malformed UTF-16 character input")
            .with_builtin(BUILTIN_NAME)
            .with_source(source);
        if let Some(identifier) = STR2DOUBLE_ERROR_INVALID_INPUT.identifier {
            builder = builder.with_identifier(identifier);
        }
        builder.build()
    })
}

fn parse_numeric_scalar(text: &str) -> f64 {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return f64::NAN;
    }

    // Only remove grouping separators in the integral part.
    let ungrouped;
    let trimmed = if trimmed.contains(',') {
        let (integer, tail) = trimmed.split_at(
            trimmed
                .find(['.', 'e', 'E', 'd', 'D'])
                .unwrap_or(trimmed.len()),
        );
        let integer = integer.strip_prefix(['+', '-']).unwrap_or(integer);
        if tail.contains(',')
            || integer
                .split(',')
                .any(|g| g.is_empty() || !g.bytes().all(|b| b.is_ascii_digit()))
        {
            return f64::NAN;
        }
        ungrouped = trimmed.replace(',', "");
        &ungrouped
    } else {
        trimmed
    };
    let lowered = trimmed.to_ascii_lowercase();
    match lowered.as_str() {
        "nan" => return f64::NAN,
        "inf" | "+inf" | "infinity" | "+infinity" => return f64::INFINITY,
        "-inf" | "-infinity" => return f64::NEG_INFINITY,
        _ => {}
    }

    let normalized: Cow<'_, str> = if trimmed.chars().any(|c| c == 'd' || c == 'D') {
        Cow::Owned(
            trimmed
                .chars()
                .map(|c| if c == 'd' || c == 'D' { 'e' } else { c })
                .collect(),
        )
    } else {
        Cow::Borrowed(trimmed)
    };

    normalized.parse::<f64>().unwrap_or(f64::NAN)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    fn str2double_builtin(value: Value) -> BuiltinResult<Value> {
        futures::executor::block_on(super::str2double_builtin(value))
    }

    fn error_message(err: crate::RuntimeError) -> String {
        err.message().to_string()
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn str2double_string_scalar() {
        let result = str2double_builtin(Value::String("42.5".into())).expect("str2double");
        assert_eq!(result, Value::Num(42.5));
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn str2double_string_scalar_invalid_returns_nan() {
        let result = str2double_builtin(Value::String("abc".into())).expect("str2double");
        match result {
            Value::Num(v) => assert!(v.is_nan()),
            other => panic!("expected scalar result, got {other:?}"),
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn str2double_string_array_preserves_shape() {
        let array =
            StringArray::new(vec!["1".into(), " 2.5 ".into(), "foo".into()], vec![3, 1]).unwrap();
        let result = str2double_builtin(Value::StringArray(array)).expect("str2double");
        match result {
            Value::Tensor(tensor) => {
                assert_eq!(tensor.shape(), &[3, 1]);
                assert_eq!(tensor.materialize_f64()[0], 1.0);
                assert_eq!(tensor.materialize_f64()[1], 2.5);
                assert!(tensor.materialize_f64()[2].is_nan());
            }
            Value::Num(_) => panic!("expected tensor"),
            other => panic!("unexpected result {other:?}"),
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn str2double_char_array_multiple_rows() {
        let data: Vec<char> = vec!['4', '2', ' ', ' ', '1', '0', '0', ' '];
        let array = CharArray::from_unicode_scalars(data, 2, 4).unwrap();
        let result = str2double_builtin(Value::CharArray(array)).expect("str2double");
        match result {
            Value::Tensor(tensor) => {
                assert_eq!(tensor.shape(), &[2, 1]);
                assert_eq!(tensor.materialize_f64()[0], 42.0);
                assert_eq!(tensor.materialize_f64()[1], 100.0);
            }
            other => panic!("expected tensor result, got {other:?}"),
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn str2double_char_array_empty_rows() {
        let array = CharArray::from_code_units(Vec::new(), 0, 0).unwrap();
        let result = str2double_builtin(Value::CharArray(array)).expect("str2double");
        match result {
            Value::Tensor(tensor) => {
                assert_eq!(tensor.shape(), &[0, 1]);
                assert_eq!(tensor.materialize_f64().len(), 0);
            }
            other => panic!("expected empty tensor, got {other:?}"),
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    #[allow(
        clippy::approx_constant,
        reason = "Test ensures literal 3.14 text stays 3.14, not π"
    )]
    fn str2double_cell_array_of_text() {
        let cell = CellArray::new(
            vec![
                Value::String("3.14".into()),
                Value::CharArray(CharArray::new_row("NaN")),
                Value::String("-Inf".into()),
                Value::CharArray(CharArray::from_code_units(vec![], 0, 0).unwrap()),
            ],
            1,
            4,
        )
        .unwrap();
        let result = str2double_builtin(Value::Cell(cell)).expect("str2double");
        match result {
            Value::Tensor(tensor) => {
                assert_eq!(tensor.shape(), &[1, 4]);
                assert_eq!(tensor.materialize_f64()[0], 3.14);
                assert!(tensor.materialize_f64()[1].is_nan());
                assert_eq!(tensor.materialize_f64()[2], f64::NEG_INFINITY);
                assert!(tensor.materialize_f64()[3].is_nan());
            }
            other => panic!("expected tensor result, got {other:?}"),
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn str2double_cell_array_invalid_element_errors() {
        let cell = CellArray::new(vec![Value::Num(5.0)], 1, 1).unwrap();
        let err = error_message(str2double_builtin(Value::Cell(cell)).unwrap_err());
        assert!(
            err.contains("str2double"),
            "unexpected error message: {err}"
        );
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn str2double_supports_d_exponent() {
        assert_eq!(parse_numeric_scalar("-1,234,567.5D1"), -12345675.);
        assert_eq!(parse_numeric_scalar("1,5"), 15.);
        assert!(parse_numeric_scalar("1,,5").is_nan());
        assert!(parse_numeric_scalar("1.2,5").is_nan());
        let result = str2double_builtin(Value::String("1.5D3".into())).expect("str2double");
        match result {
            Value::Num(v) => assert_eq!(v, 1500.0),
            other => panic!("expected scalar result, got {other:?}"),
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn str2double_recognises_infinity_forms() {
        let array = StringArray::new(
            vec!["Inf".into(), "-Infinity".into(), "+inf".into()],
            vec![3, 1],
        )
        .unwrap();
        let result = str2double_builtin(Value::StringArray(array)).expect("str2double");
        match result {
            Value::Tensor(tensor) => {
                assert_eq!(tensor.materialize_f64()[0], f64::INFINITY);
                assert_eq!(tensor.materialize_f64()[1], f64::NEG_INFINITY);
                assert_eq!(tensor.materialize_f64()[2], f64::INFINITY);
            }
            other => panic!("expected tensor result, got {other:?}"),
        }
    }
}
