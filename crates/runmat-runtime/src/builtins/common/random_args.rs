use crate::builtins::common::tensor;
use runmat_value::{ComplexTensor, IntValue, NumericScalar, Value};

#[cfg(test)]
mod owned_constructor_tests;

pub(crate) fn validate_constructor_gpu_output(
    label: &str,
    provider: &'static dyn runmat_accelerate_api::AccelProvider,
    output: runmat_accelerate_api::GpuTensorHandle,
    expected_shape: &[usize],
    expected_storage: runmat_accelerate_api::GpuTensorStorage,
    expected_precision: Option<runmat_accelerate_api::ProviderPrecision>,
    expected_integer: Option<runmat_accelerate_api::IntegerElementType>,
    expected_logical: bool,
) -> crate::BuiltinResult<runmat_accelerate_api::GpuTensorHandle> {
    validate_constructor_gpu_output_protecting(
        label,
        provider,
        output,
        expected_shape,
        expected_storage,
        expected_precision,
        expected_integer,
        expected_logical,
        &[],
    )
}

/// Validate a newly allocated constructor result without adopting, relabelling,
/// or releasing borrowed inputs (including a `like` prototype).
pub(crate) fn validate_constructor_gpu_output_protecting(
    label: &str,
    provider: &'static dyn runmat_accelerate_api::AccelProvider,
    output: runmat_accelerate_api::GpuTensorHandle,
    expected_shape: &[usize],
    expected_storage: runmat_accelerate_api::GpuTensorStorage,
    expected_precision: Option<runmat_accelerate_api::ProviderPrecision>,
    expected_integer: Option<runmat_accelerate_api::IntegerElementType>,
    expected_logical: bool,
    protected: &[&runmat_accelerate_api::GpuTensorHandle],
) -> crate::BuiltinResult<runmat_accelerate_api::GpuTensorHandle> {
    validate_constructor_gpu_storage_protecting(
        label,
        provider,
        output,
        expected_shape,
        expected_storage,
        expected_precision,
        expected_integer,
        expected_logical,
        protected,
    )?
    .with_provenance(runmat_accelerate_api::GpuHandleProvenance::Explicit)
    .map_err(|source| {
        crate::build_runtime_error(format!(
            "{label}: cannot adopt constructor result: {source}"
        ))
        .with_builtin(label)
        .with_source(source)
        .build()
    })
}

/// Validate physical ownership/class without allocating a replacement view.
/// Intermediate provider outputs use this until their final language result
/// is known, so each retry does not mint another retained view claim.
pub(crate) fn validate_constructor_gpu_storage_protecting(
    label: &str,
    provider: &'static dyn runmat_accelerate_api::AccelProvider,
    output: runmat_accelerate_api::GpuTensorHandle,
    expected_shape: &[usize],
    expected_storage: runmat_accelerate_api::GpuTensorStorage,
    expected_precision: Option<runmat_accelerate_api::ProviderPrecision>,
    expected_integer: Option<runmat_accelerate_api::IntegerElementType>,
    expected_logical: bool,
    protected: &[&runmat_accelerate_api::GpuTensorHandle],
) -> crate::BuiltinResult<runmat_accelerate_api::GpuTensorHandle> {
    use crate::builtins::common::gpu_helpers::{exact_provider_for_handle, reject_gpu_output};
    let expected_class = crate::builtins::common::gpu_helpers::expected_gpu_class_identity(
        expected_precision,
        expected_integer,
        expected_logical,
    );
    let expected_element = expected_integer
        .map(runmat_accelerate_api::NumericElementType::from)
        .or_else(|| {
            expected_precision.map(|precision| match precision {
                runmat_accelerate_api::ProviderPrecision::F32 => {
                    runmat_accelerate_api::NumericElementType::F32
                }
                runmat_accelerate_api::ProviderPrecision::F64 => {
                    runmat_accelerate_api::NumericElementType::F64
                }
            })
        });
    let existing_class = runmat_accelerate_api::handle_class_identity(&output);
    let valid = expected_class.is_some()
        && !protected
            .iter()
            .any(|input| output.shares_allocation_with(input))
        && output.device_id() == provider.device_id()
        && output.shape() == expected_shape
        && exact_provider_for_handle(&output)
            .is_some_and(|owner| runmat_accelerate_api::same_provider_instance(owner, provider))
        && output.descriptor().storage == Some(expected_storage)
        && (if expected_logical {
            expected_storage == runmat_accelerate_api::GpuTensorStorage::Real
                && matches!(
                    output.physical().element_type(),
                    runmat_accelerate_api::NumericElementType::U8
                        | runmat_accelerate_api::NumericElementType::F32
                        | runmat_accelerate_api::NumericElementType::F64
                )
        } else {
            output.descriptor().element_type == expected_element
        })
        && runmat_accelerate_api::handle_is_logical(&output) == expected_logical
        && existing_class
            .as_ref()
            .is_some_and(|class_identity| Some(class_identity) == expected_class.as_ref());
    if !valid {
        return Err(reject_gpu_output(
            output,
            crate::build_runtime_error(format!(
                "{label}: provider returned an invalid constructor result"
            ))
            .with_builtin(label)
            .build(),
        ));
    }
    Ok(output)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ConstructorDimensions {
    pub values: Vec<usize>,
    pub is_column_vector: bool,
}

/// Parse MATLAB array-constructor dimensions without passing exact integer
/// storage through the floating compatibility representation. Signed negative
/// sizes clamp to zero, as documented by the core array constructors.
#[async_recursion::async_recursion(?Send)]
pub(crate) async fn extract_constructor_dimensions(
    value: &Value,
    label: &str,
) -> Result<Option<ConstructorDimensions>, String> {
    if matches!(value, Value::LogicalArray(_) | Value::Bool(_)) {
        return Ok(None);
    }
    match value {
        Value::Num(value) => Ok(Some(ConstructorDimensions {
            values: vec![parse_constructor_float_dimension(*value, label)?],
            is_column_vector: false,
        })),
        Value::Int(value) => Ok(Some(ConstructorDimensions {
            values: vec![parse_constructor_integer_dimension(value, label)?],
            is_column_vector: false,
        })),
        Value::Tensor(tensor) => {
            let len = tensor.len();
            if len == 0 {
                return Ok(Some(ConstructorDimensions {
                    values: Vec::new(),
                    is_column_vector: false,
                }));
            }
            let scalar = len == 1;
            let shape = tensor.shape();
            let row = shape.len() >= 2 && shape[0] == 1;
            let column = shape.len() >= 2 && shape[1] == 1;
            if !(scalar || row || column || shape.len() == 1) {
                return Ok(None);
            }
            let values = (0..len)
                .map(|index| {
                    tensor
                        .numeric_value_at(index)
                        .ok_or_else(|| format!("{label}: missing dimension value"))
                        .and_then(|value| parse_constructor_numeric_dimension(value, label))
                })
                .collect::<Result<Vec<_>, _>>()?;
            Ok(Some(ConstructorDimensions {
                values,
                is_column_vector: column && !row && len > 1,
            }))
        }
        Value::GpuTensor(_) => {
            let gathered = crate::dispatcher::gather_if_needed_async(value)
                .await
                .map_err(|error| format!("{label}: {error}"))?;
            extract_constructor_dimensions(&gathered, label).await
        }
        _ => Ok(None),
    }
}

pub(crate) fn normalize_constructor_shape(mut dimensions: Vec<usize>) -> Vec<usize> {
    let mut shape = match dimensions.len() {
        0 => vec![0, 0],
        1 => vec![dimensions[0], dimensions[0]],
        _ => {
            while dimensions.len() > 2 && dimensions.last() == Some(&1) {
                dimensions.pop();
            }
            dimensions
        }
    };
    if shape.len() == 1 {
        shape.push(1);
    }
    shape
}

fn parse_constructor_numeric_dimension(value: NumericScalar, label: &str) -> Result<usize, String> {
    checked_constructor_numeric_dimension(value).map_err(|error| error.message(label))
}

fn parse_constructor_float_dimension(value: f64, label: &str) -> Result<usize, String> {
    checked_constructor_float_dimension(value).map_err(|error| error.message(label))
}

fn parse_constructor_integer_dimension(value: &IntValue, label: &str) -> Result<usize, String> {
    checked_constructor_integer_dimension(value).map_err(|error| error.message(label))
}

/// The selected-source path can inspect the same dimension policy without
/// formatting an error before its host metadata admission. The ordinary
/// constructor remains the owner of the source-level diagnostic text.
#[derive(Clone, Copy, Debug)]
pub(crate) enum ConstructorDimensionFailure {
    NonIntegral,
    OutOfRange,
}

impl ConstructorDimensionFailure {
    fn message(self, label: &str) -> String {
        match self {
            Self::NonIntegral => format!("{label}: dimensions must be finite integer values"),
            Self::OutOfRange => {
                format!("{label}: dimension is outside the supported platform range")
            }
        }
    }
}

pub(crate) fn checked_constructor_numeric_dimension(
    value: NumericScalar,
) -> Result<usize, ConstructorDimensionFailure> {
    match value {
        NumericScalar::F64(value) => checked_constructor_float_dimension(value),
        NumericScalar::F32(value) => checked_constructor_float_dimension(f64::from(value)),
        integer => checked_constructor_integer_dimension(
            &integer
                .into_int_value()
                .expect("nonfloating numeric scalar is an integer"),
        ),
    }
}

pub(crate) fn checked_constructor_float_dimension(
    value: f64,
) -> Result<usize, ConstructorDimensionFailure> {
    if !value.is_finite() || value.fract() != 0.0 {
        return Err(ConstructorDimensionFailure::NonIntegral);
    }
    if value <= 0.0 {
        return Ok(0);
    }
    if value >= usize::MAX as f64 {
        return Err(ConstructorDimensionFailure::OutOfRange);
    }
    Ok(value as usize)
}

pub(crate) fn checked_constructor_integer_dimension(
    value: &IntValue,
) -> Result<usize, ConstructorDimensionFailure> {
    let parsed = match value {
        IntValue::I8(value) => usize::try_from((*value).max(0)),
        IntValue::I16(value) => usize::try_from((*value).max(0)),
        IntValue::I32(value) => usize::try_from((*value).max(0)),
        IntValue::I64(value) => usize::try_from((*value).max(0)),
        IntValue::U8(value) => Ok(usize::from(*value)),
        IntValue::U16(value) => Ok(usize::from(*value)),
        IntValue::U32(value) => usize::try_from(*value),
        IntValue::U64(value) => usize::try_from(*value),
    };
    parsed.map_err(|_| ConstructorDimensionFailure::OutOfRange)
}

/// Extract a lowercased keyword from runtime values such as strings or
/// single-row char arrays.
pub(crate) fn keyword_of(value: &Value) -> crate::BuiltinResult<Option<String>> {
    crate::builtins::common::arg_tokens::scalar_keyword_of(value, "arrayCreation")
}

/// Attempt to parse a dimension argument. Returns `Ok(Some(Vec))` when the
/// value encodes dimensions, `Ok(None)` when the value is not a dimension
/// argument, and `Err` when the value is dimension-like but invalid.
pub(crate) async fn extract_dims(value: &Value, label: &str) -> Result<Option<Vec<usize>>, String> {
    if matches!(value, Value::LogicalArray(_)) {
        return Ok(None);
    }
    let gpu_scalar = match value {
        Value::GpuTensor(handle) => tensor::element_count(handle.shape()) == 1,
        _ => false,
    };
    match tensor::dims_from_value_async(value).await {
        Ok(dims) => Ok(dims),
        Err(err) => {
            if matches!(value, Value::Tensor(_))
                || (matches!(value, Value::GpuTensor(_)) && !gpu_scalar)
            {
                Ok(None)
            } else {
                Err(format!("{label}: {err}"))
            }
        }
    }
}

/// Determine the output shape encoded by a runtime value.
pub(crate) fn shape_from_value(value: &Value, label: &str) -> Result<Vec<usize>, String> {
    match value {
        Value::Tensor(t) => Ok(t.shape().to_vec()),
        Value::ComplexTensor(t) => Ok(t.shape().to_vec()),
        Value::LogicalArray(l) => Ok(l.shape.to_vec()),
        Value::GpuTensor(h) => Ok(h.shape().to_vec()),
        Value::CharArray(ca) => Ok(ca.shape().to_vec()),
        Value::Cell(cell) => Ok(cell.shape().to_vec()),
        Value::Num(_)
        | Value::Int(_)
        | Value::Bool(_)
        | Value::Complex(_, _)
        | Value::String(_)
        | Value::StringArray(_) => Ok(vec![1, 1]),
        other => Err(format!(
            "{label}: unsupported prototype {__vt_other}",
            __vt_other = crate::value_text!(other)
        )),
    }
}

/// Convert a complex tensor back into an appropriate runtime value.
pub(crate) fn complex_tensor_into_value(tensor: ComplexTensor) -> Value {
    if tensor.len() == 1 && tensor.numeric_dtype() == runmat_value::NumericDType::F64 {
        let (re, im) = tensor
            .as_f64_slice()
            .expect("double complex tensor")
            .first()
            .copied()
            .expect("scalar complex tensor")
            .into();
        Value::Complex(re, im)
    } else {
        Value::ComplexTensor(tensor)
    }
}

#[cfg(test)]
mod constructor_dimension_tests;
