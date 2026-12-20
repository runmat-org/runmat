use runmat_builtins::BuiltinErrorDescriptor;
use runmat_builtins::{
    NORMRND_ERROR_INTERNAL, NORMRND_ERROR_INVALID_ARGUMENT,
    NORMRND_ERROR_SIGMA_MUST_BE_NONNEGATIVE, NORMRND_INTEGER_MU_EXTENSION as INTEGER_MU_EXTENSION,
    NORMRND_INTEGER_SIGMA_EXTENSION as INTEGER_SIGMA_EXTENSION,
    NORMRND_INTEGER_SIZE_EXTENSION as INTEGER_SIZE_EXTENSION,
    NORMRND_LOGICAL_INPUT_EXTENSION as LOGICAL_INPUT_EXTENSION,
    NORMRND_RESIDENT_SIZE_EXTENSION as RESIDENT_SIZE_EXTENSION,
};
use runmat_macros::runtime_builtin;
#[cfg(test)]
use runmat_value::Tensor;
use runmat_value::Value;
use runmat_value::{IntValue, NumericDType};

use crate::build_runtime_error;
use crate::builtins::common::random_args::extract_dims;
use crate::builtins::common::tensor;
use crate::builtins::common::{gpu_helpers, random};
#[path = "normrnd/output.rs"]
mod output;

const BUILTIN_NAME: &str = "normrnd";

fn normrnd_error_with(
    error: &'static BuiltinErrorDescriptor,
    message: impl Into<String>,
) -> crate::RuntimeError {
    let mut builder = build_runtime_error(message).with_builtin(BUILTIN_NAME);
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

fn normrnd_error(error: &'static BuiltinErrorDescriptor) -> crate::RuntimeError {
    normrnd_error_with(error, error.message)
}

fn normrnd_internal_error(message: impl Into<String>) -> crate::RuntimeError {
    normrnd_error_with(&NORMRND_ERROR_INTERNAL, message)
}

#[runtime_builtin(
    name = "normrnd",
    binding_variant = "default",
    builtin_path = "crate::builtins::stats::random::normrnd"
)]
async fn normrnd_builtin(args: crate::call::BuiltinArguments) -> crate::BuiltinResult<Value> {
    ensure_extensions(args.view())?;
    let output = NormrndOutputPlan::inspect(args.view())?;
    let (mu, sigma, shape) = parse_args(args).await?;
    if sigma < 0.0 {
        return Err(normrnd_error(&NORMRND_ERROR_SIGMA_MUST_BE_NONNEGATIVE));
    }
    let mut turn = random::acquire_turn(None, "normrnd").await?;
    let host = output::generate(&mut turn, mu, sigma, &shape, output.single).await?;
    output.finish(host)
}

struct NormrndOutputPlan {
    single: bool,
    source: Option<runmat_accelerate_api::GpuTensorHandle>,
}

impl NormrndOutputPlan {
    fn inspect(args: crate::call::FunctionArgumentView<'_>) -> crate::BuiltinResult<Self> {
        let data = args.iter().take(2);
        let single = data.clone().any(|value| {
            matches!(value, Value::Tensor(tensor) if tensor.numeric_dtype() == NumericDType::F32)
                || matches!(value, Value::GpuTensor(handle)
                    if runmat_accelerate_api::handle_integer_type(handle).is_none()
                        && !runmat_accelerate_api::handle_is_logical(handle)
                        && runmat_accelerate_api::handle_precision(handle)
                            == Some(runmat_accelerate_api::ProviderPrecision::F32))
        });
        let source = gpu_helpers::select_resident_output_source(
            args.iter().take(2).filter_map(|value| match value {
                Value::GpuTensor(handle) => Some(handle.clone()),
                _ => None,
            }),
            BUILTIN_NAME,
        )?;
        Ok(Self { single, source })
    }

    fn finish(&self, host: Value) -> crate::BuiltinResult<Value> {
        match &self.source {
            Some(source) => {
                let restored =
                    gpu_helpers::restore_class_preserving_value(source, host, BUILTIN_NAME)?;
                if runmat_accelerate_api::handle_is_explicit(source)
                    && !matches!(restored, Value::GpuTensor(_))
                {
                    return Err(normrnd_internal_error(
                        "normrnd: provider cannot preserve explicit gpuArray output residency",
                    ));
                }
                Ok(restored)
            }
            None => Ok(host),
        }
    }
}

fn ensure_extensions(args: crate::call::FunctionArgumentView<'_>) -> crate::BuiltinResult<()> {
    if args.first().is_some_and(is_typed_integer) {
        crate::compatibility::ensure_builtin_extension_enabled(
            &INTEGER_MU_EXTENSION,
            BUILTIN_NAME,
        )?;
    }
    if args.get(1).is_some_and(is_typed_integer) {
        crate::compatibility::ensure_builtin_extension_enabled(
            &INTEGER_SIGMA_EXTENSION,
            BUILTIN_NAME,
        )?;
    }
    if args.iter().skip(2).any(is_typed_integer) {
        crate::compatibility::ensure_builtin_extension_enabled(
            &INTEGER_SIZE_EXTENSION,
            BUILTIN_NAME,
        )?;
    }
    if args.iter().any(is_logical) {
        crate::compatibility::ensure_builtin_extension_enabled(
            &LOGICAL_INPUT_EXTENSION,
            BUILTIN_NAME,
        )?;
    }
    if args.iter().skip(2).any(|value| {
        matches!(value, Value::GpuTensor(handle) if runmat_accelerate_api::handle_is_explicit(handle))
    }) {
        crate::compatibility::ensure_builtin_extension_enabled(&RESIDENT_SIZE_EXTENSION, BUILTIN_NAME)?;
    }
    Ok(())
}

fn is_typed_integer(value: &Value) -> bool {
    matches!(value, Value::Int(_))
        || matches!(value, Value::Tensor(tensor) if tensor.integer_storage().is_some())
        || matches!(value, Value::GpuTensor(handle) if runmat_accelerate_api::handle_integer_type(handle).is_some())
}

fn is_logical(value: &Value) -> bool {
    matches!(value, Value::Bool(_) | Value::LogicalArray(_))
        || matches!(value, Value::GpuTensor(handle) if runmat_accelerate_api::handle_is_logical(handle))
}

async fn parse_args(
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<(f64, f64, Vec<usize>)> {
    if args.len() < 2 {
        return Err(normrnd_error_with(
            &NORMRND_ERROR_INVALID_ARGUMENT,
            "normrnd: requires at least two arguments (mu, sigma)",
        ));
    }
    let mu = scalar_f64(&args[0]).await?;
    let sigma = scalar_f64(&args[1]).await?;
    let shape = parse_shape_args(args.view().range(2..)?).await?;
    Ok((mu, sigma, shape))
}

async fn scalar_f64(value: &Value) -> crate::BuiltinResult<f64> {
    let gathered = crate::gather_if_needed_async(value).await.map_err(|err| {
        normrnd_error_with(&NORMRND_ERROR_INVALID_ARGUMENT, format!("normrnd: {err}"))
    })?;
    let scalar = match &gathered {
        Value::Int(value) => Some(exact_integer_as_f64(value).ok_or_else(|| {
            normrnd_error_with(
                &NORMRND_ERROR_INVALID_ARGUMENT,
                "normrnd: integer parameter must be exactly representable as double",
            )
        })?),
        Value::Tensor(tensor)
            if tensor::is_scalar_tensor(tensor) && tensor.integer_storage().is_some() =>
        {
            let integer = tensor
                .integer_storage()
                .and_then(|storage| storage.value_at(0))
                .ok_or_else(|| {
                    normrnd_error_with(
                        &NORMRND_ERROR_INTERNAL,
                        "normrnd: scalar integer storage is inconsistent with its shape",
                    )
                })?;
            Some(exact_integer_as_f64(&integer).ok_or_else(|| {
                normrnd_error_with(
                    &NORMRND_ERROR_INVALID_ARGUMENT,
                    "normrnd: integer parameter must be exactly representable as double",
                )
            })?)
        }
        other => tensor::scalar_f64_from_value_async(other)
            .await
            .map_err(|err| {
                normrnd_error_with(&NORMRND_ERROR_INVALID_ARGUMENT, format!("normrnd: {err}"))
            })?,
    };
    scalar.ok_or_else(|| {
        normrnd_error_with(
            &NORMRND_ERROR_INVALID_ARGUMENT,
            format!(
                "normrnd: expected scalar parameter, got {__vt_value}",
                __vt_value = crate::value_text!(value)
            ),
        )
    })
}

fn exact_integer_as_f64(value: &IntValue) -> Option<f64> {
    const MAX_EXACT_INTEGER: u64 = 1 << 53;
    match value {
        IntValue::I8(value) => Some(*value as f64),
        IntValue::I16(value) => Some(*value as f64),
        IntValue::I32(value) => Some(*value as f64),
        IntValue::I64(value) if value.unsigned_abs() <= MAX_EXACT_INTEGER => Some(*value as f64),
        IntValue::U8(value) => Some(*value as f64),
        IntValue::U16(value) => Some(*value as f64),
        IntValue::U32(value) => Some(*value as f64),
        IntValue::U64(value) if *value <= MAX_EXACT_INTEGER => Some(*value as f64),
        _ => None,
    }
}

async fn parse_shape_args(
    rest: crate::call::FunctionArgumentView<'_>,
) -> crate::BuiltinResult<Vec<usize>> {
    if rest.is_empty() {
        return Ok(vec![1, 1]);
    }
    let mut dims: Vec<usize> = Vec::new();
    for arg in rest {
        match extract_dims(arg, "normrnd").await? {
            Some(d) => dims.extend(d),
            None => {
                return Err(normrnd_error_with(
                    &NORMRND_ERROR_INVALID_ARGUMENT,
                    format!(
                        "normrnd: invalid size argument: {__vt_arg}",
                        __vt_arg = crate::value_text!(arg)
                    ),
                ))
            }
        }
    }
    Ok(normalize_dims(dims))
}

fn normalize_dims(dims: Vec<usize>) -> Vec<usize> {
    if dims.is_empty() {
        vec![0, 0]
    } else if dims.len() == 1 {
        vec![dims[0], dims[0]]
    } else {
        dims
    }
}

#[cfg(test)]
mod tests;
