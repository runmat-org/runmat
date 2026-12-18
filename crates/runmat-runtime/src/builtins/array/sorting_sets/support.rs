use runmat_accelerate_api::{AccelProvider, GpuTensorHandle, IntegerElementType};
use runmat_value::{CellArray, ComplexTensor, IntegerStorage, StringArray, Tensor, Value};

use crate::builtins::common::gpu_helpers;

pub(super) fn is_unsupported_set_gpu_integer(handle: &GpuTensorHandle) -> bool {
    matches!(
        runmat_accelerate_api::handle_integer_type(handle),
        Some(IntegerElementType::I64 | IntegerElementType::U64)
    )
}

pub(super) fn set_output_provider(a: &Value, b: &Value) -> Option<&'static dyn AccelProvider> {
    output_provider(a).or_else(|| output_provider(b))
}

pub(super) fn output_provider(value: &Value) -> Option<&'static dyn AccelProvider> {
    let Value::GpuTensor(handle) = value else {
        return None;
    };
    runmat_accelerate_api::provider_for_handle(handle).or_else(runmat_accelerate_api::provider)
}

pub(super) fn restore_set_outputs(
    provider: Option<&'static dyn AccelProvider>,
    builtin: &str,
    outputs: Vec<Value>,
    internal_error: fn(String) -> crate::RuntimeError,
) -> crate::BuiltinResult<Vec<Value>> {
    let Some(provider) = provider else {
        return Ok(outputs);
    };
    outputs
        .into_iter()
        .map(|value| upload_set_output(provider, builtin, value, internal_error))
        .collect()
}

fn upload_set_output(
    provider: &'static dyn AccelProvider,
    builtin: &str,
    value: Value,
    internal_error: fn(String) -> crate::RuntimeError,
) -> crate::BuiltinResult<Value> {
    let upload_tensor = |tensor: Tensor| -> crate::BuiltinResult<Value> {
        let handle = gpu_helpers::upload_tensor(provider, &tensor)
            .map_err(|error| internal_error(format!("{builtin}: GPU upload failed: {error}")))?;
        gpu_helpers::resident_gpu_value(handle)
    };
    match value {
        Value::Tensor(tensor) => upload_tensor(tensor),
        Value::Num(number) => upload_tensor(
            Tensor::new(vec![number], vec![1, 1])
                .map_err(|error| internal_error(format!("{builtin}: {error}")))?,
        ),
        Value::Int(integer) => upload_tensor(
            Tensor::new_integer(IntegerStorage::from_scalar(integer), vec![1, 1])
                .map_err(|error| internal_error(format!("{builtin}: {error}")))?,
        ),
        Value::Bool(logical) => {
            upload_logical_output(provider, &[u8::from(logical)], &[1, 1], builtin)
        }
        Value::LogicalArray(logical) => {
            upload_logical_output(provider, &logical.data, &logical.shape, builtin)
        }
        Value::Complex(real, imaginary) => {
            let tensor = ComplexTensor::new(vec![(real, imaginary)], vec![1, 1])
                .map_err(|error| internal_error(format!("{builtin}: {error}")))?;
            let handle =
                gpu_helpers::upload_complex_tensor(provider, &tensor).map_err(|error| {
                    internal_error(format!("{builtin}: GPU upload failed: {}", error.message()))
                })?;
            gpu_helpers::complex_gpu_value(handle)
        }
        Value::ComplexTensor(tensor) => {
            let handle =
                gpu_helpers::upload_complex_tensor(provider, &tensor).map_err(|error| {
                    internal_error(format!("{builtin}: GPU upload failed: {}", error.message()))
                })?;
            gpu_helpers::complex_gpu_value(handle)
        }
        other => Err(internal_error(format!(
            "{builtin}: cannot restore resident output {__vt_other}",
            __vt_other = crate::value_text!(other)
        ))),
    }
}

/// Upload canonical host logical bytes through their producer-owned API.
pub(super) fn upload_logical_output(
    provider: &dyn AccelProvider,
    data: &[u8],
    shape: &[usize],
    builtin: &str,
) -> crate::BuiltinResult<Value> {
    let output = provider
        .upload_logical(&runmat_accelerate_api::HostLogicalTensorView { data, shape })
        .map_err(|cause| {
            crate::build_runtime_error(format!("{builtin}: logical upload failed: {cause}"))
                .with_builtin(builtin)
                .with_source(cause)
                .build()
        })?;
    gpu_helpers::logical_gpu_value(output)
}

/// A cell array of character vectors (1-by-N rows or `''`) as a string array of
/// the same shape, for the text paths of `unique` and `issorted`. `None` when
/// any element is not a character vector.
pub(super) fn cellstr_as_strings(cell: &CellArray) -> Option<StringArray> {
    let texts = cell
        .iter_column_major()
        .map(|value| match value {
            Value::CharArray(chars) if chars.is_text_row() || chars.data().is_empty() => Some(
                String::from_utf16_lossy(&chars.data().iter().map(|u| u.raw()).collect::<Vec<_>>()),
            ),
            _ => None,
        })
        .collect::<Option<Vec<_>>>()?;
    StringArray::new(texts, cell.shape().to_vec()).ok()
}

pub(super) fn text_set(
    value: Value,
    not_text: impl Fn() -> crate::RuntimeError,
    internal: impl Fn(String) -> crate::RuntimeError,
) -> crate::BuiltinResult<StringArray> {
    use runmat_value::{CharArray, StringElement};
    let character_vector = |chars: &CharArray| -> crate::BuiltinResult<StringElement> {
        if chars.data().is_empty() {
            return Ok(StringElement::from(""));
        }
        match chars.try_row_string() {
            Ok(Some(text)) => Ok(StringElement::from(text)),
            Ok(None) => Err(not_text()),
            Err(error) => Err(internal(error.to_string())),
        }
    };
    match value {
        Value::StringArray(strings) => Ok(strings),
        Value::String(text) => StringArray::from_elements_unbounded(vec![text], vec![1, 1])
            .map_err(|e| internal(e.to_string())),
        Value::CharArray(chars) => {
            let text = character_vector(&chars)?;
            StringArray::from_elements_unbounded(vec![text], vec![1, 1])
                .map_err(|e| internal(e.to_string()))
        }
        Value::Cell(cells) => {
            let texts = cells
                .iter_column_major()
                .map(|element| match element {
                    Value::CharArray(chars) => character_vector(chars),
                    _ => Err(not_text()),
                })
                .collect::<crate::BuiltinResult<Vec<_>>>()?;
            StringArray::from_elements_unbounded(texts, cells.shape().to_vec())
                .map_err(|e| internal(e.to_string()))
        }
        _ => Err(not_text()),
    }
}

/// Cell text sets compare complete character vectors and return cells unless
/// one input is a string array. Preserve the indices from the string operation.
pub(super) fn cell_text_set<T>(
    orientation: super::set_policy::ElementOrientation,
    a: Value,
    b: Value,
    not_text: impl Fn() -> crate::RuntimeError,
    internal: fn(String) -> crate::RuntimeError,
    evaluate: impl FnOnce(StringArray, StringArray) -> crate::BuiltinResult<(Value, T)>,
) -> crate::BuiltinResult<(Value, T)> {
    let cells = !matches!(a, Value::String(_) | Value::StringArray(_))
        && !matches!(b, Value::String(_) | Value::StringArray(_));
    let a = text_set(a, &not_text, internal)?;
    let b = text_set(b, not_text, internal)?;
    let row = orientation.row(a.shape(), b.shape());
    let (values, indices) = evaluate(a, b)?;
    let values = super::set_policy::orient(values, row, internal)?;
    if !cells {
        return Ok((values, indices));
    }
    let Value::StringArray(strings) = values else {
        return Err(internal("expected text output".into()));
    };
    let values = strings
        .data()
        .iter()
        .map(|element| {
            let text = element
                .as_str()
                .ok_or_else(|| internal("missing character vector".into()))?;
            Ok(Value::CharArray(runmat_value::CharArray::new_row(text)))
        })
        .collect::<crate::BuiltinResult<Vec<_>>>()?;
    let cells = CellArray::from_column_major(values, strings.shape().to_vec()).map_err(internal)?;
    Ok((Value::Cell(cells), indices))
}

#[cfg(test)]
mod owning_upload_tests {
    use super::*;

    #[test]
    fn set_outputs_are_genuinely_logical_before_adoption() {
        crate::builtins::common::test_support::with_test_provider(|provider| {
            let output =
                upload_logical_output(provider, &[1, 0, 1, 0], &[2, 2], "ismember").unwrap();
            let Value::GpuTensor(handle) = &output else {
                panic!("resident logical output")
            };
            assert!(handle.view().is_logical());
            assert_eq!(handle.shape(), &[2, 2]);
            let host =
                futures::executor::block_on(gpu_helpers::gather_value_async(&output)).unwrap();
            let Value::LogicalArray(array) = host else {
                panic!("logical host class")
            };
            assert_eq!(array.data.as_slice(), &[1, 0, 1, 0]);
            assert_eq!(array.shape, vec![2, 2]);
        });
    }
}
