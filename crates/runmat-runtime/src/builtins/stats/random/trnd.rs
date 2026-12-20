//! Student's t random variates.
use runmat_builtins::{
    TRND_ERROR_INTERNAL as ERROR_INTERNAL, TRND_ERROR_INVALID_ARGUMENT as ERROR_INVALID_ARGUMENT,
    TRND_INTEGER_NU_EXTENSION, TRND_INTEGER_SIZE_EXTENSION,
};

use runmat_accelerate_api::{GpuTensorHandle, ProviderPrecision};
use runmat_builtins::BuiltinErrorDescriptor;
use runmat_macros::runtime_builtin;
use runmat_value::{NumericDType, Tensor, Value};

use crate::builtins::common::gpu_helpers;
use crate::builtins::common::random;
use crate::builtins::common::random_args::extract_dims;
use crate::builtins::common::tensor;
use crate::{build_runtime_error, gather_if_needed_async, BuiltinResult, RuntimeError};

const BUILTIN_NAME: &str = "trnd";

fn trnd_error(
    descriptor: &'static BuiltinErrorDescriptor,
    message: impl Into<String>,
) -> RuntimeError {
    let mut builder = build_runtime_error(message).with_builtin(BUILTIN_NAME);
    if let Some(identifier) = descriptor.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

#[runtime_builtin(
    name = "trnd",
    binding_variant = "default",
    builtin_path = "crate::builtins::stats::random::trnd"
)]
pub(crate) async fn trnd_builtin(args: crate::call::BuiltinArguments) -> BuiltinResult<Value> {
    if args.first().is_some_and(is_resident_typed_integer_value) {
        crate::compatibility::ensure_builtin_extension_enabled(
            &TRND_INTEGER_NU_EXTENSION,
            BUILTIN_NAME,
        )?;
    }
    if args.iter().skip(1).any(is_resident_typed_integer_value) {
        crate::compatibility::ensure_builtin_extension_enabled(
            &TRND_INTEGER_SIZE_EXTENSION,
            BUILTIN_NAME,
        )?;
    }
    let (nu, shape, output_precision, gpu_source, integer_nu, integer_size) =
        parse_args(args).await?;
    if integer_nu {
        crate::compatibility::ensure_builtin_extension_enabled(
            &TRND_INTEGER_NU_EXTENSION,
            BUILTIN_NAME,
        )?;
    }
    if integer_size {
        crate::compatibility::ensure_builtin_extension_enabled(
            &TRND_INTEGER_SIZE_EXTENSION,
            BUILTIN_NAME,
        )?;
    }
    let len = tensor::element_count(&shape);
    let mut turn = random::acquire_turn(None, BUILTIN_NAME).await?;
    let data = random::generate_student_t(&mut turn, &nu, len, BUILTIN_NAME)?;
    build_output(data, shape, output_precision, gpu_source)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OutputPrecision {
    Double,
    Single,
}

fn output_precision(value: &Value) -> OutputPrecision {
    match value {
        Value::Tensor(tensor) if tensor.numeric_dtype() == NumericDType::F32 => {
            OutputPrecision::Single
        }
        Value::GpuTensor(handle)
            if runmat_accelerate_api::handle_integer_type(handle).is_none()
                && !runmat_accelerate_api::handle_is_logical(handle)
                && runmat_accelerate_api::handle_precision(handle)
                    == Some(ProviderPrecision::F32) =>
        {
            OutputPrecision::Single
        }
        _ => OutputPrecision::Double,
    }
}

fn build_output(
    data: Vec<f64>,
    shape: Vec<usize>,
    output_precision: OutputPrecision,
    gpu_source: Option<GpuTensorHandle>,
) -> BuiltinResult<Value> {
    let tensor = match output_precision {
        OutputPrecision::Double => Tensor::new(data, shape),
        OutputPrecision::Single => {
            Tensor::from_f32(data.into_iter().map(|value| value as f32).collect(), shape)
        }
    }
    .map_err(|err| trnd_error(&ERROR_INTERNAL, format!("trnd: {err}")))?;

    if let Some(source) = gpu_source {
        let provider = runmat_accelerate_api::provider_for_handle(&source).ok_or_else(|| {
            trnd_error(
                &ERROR_INTERNAL,
                "trnd: no acceleration provider registered for GPU output",
            )
        })?;
        let handle = gpu_helpers::upload_tensor_protecting_typed(provider, &tensor, &[&source])
            .map_err(|err| {
                crate::runtime_error::with_provider_execution_source(
                    trnd_error(&ERROR_INTERNAL, format!("trnd: {err}")),
                    runmat_accelerate_api::ProviderExecutionError::from_source(err),
                )
            })?;
        let handle = gpu_helpers::propagate_owned_output_provenance(handle, [&source])?;
        return gpu_helpers::resident_gpu_value(handle);
    }

    match output_precision {
        OutputPrecision::Double => Ok(tensor::tensor_into_value(tensor)),
        OutputPrecision::Single => Ok(Value::Tensor(tensor)),
    }
}

async fn parse_args(
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<(
    Vec<f64>,
    Vec<usize>,
    OutputPrecision,
    Option<GpuTensorHandle>,
    bool,
    bool,
)> {
    if args.is_empty() {
        return Err(trnd_error(
            &ERROR_INVALID_ARGUMENT,
            "trnd: nu argument is required",
        ));
    }
    let integer_nu = is_typed_integer_value(&args[0]);
    let integer_size = args.iter().skip(1).any(is_typed_integer_value);
    let output_precision = output_precision(&args[0]);
    let gpu_source = match &args[0] {
        Value::GpuTensor(handle) => Some(handle.clone()),
        _ => None,
    };
    let nu_value = gather_if_needed_async(&args[0])
        .await
        .map_err(|err| trnd_error(&ERROR_INVALID_ARGUMENT, format!("trnd: {err}")))?;
    let nu = tensor::value_into_tensor_for(BUILTIN_NAME, nu_value)
        .map_err(|err| trnd_error(&ERROR_INVALID_ARGUMENT, format!("trnd: {err}")))?;
    let nu_shape = nu.shape().to_vec();
    let nu = tensor::tensor_into_values_f64(nu);
    if nu.iter().any(|value| value.is_nan() || *value <= 0.0) {
        return Err(trnd_error(
            &ERROR_INVALID_ARGUMENT,
            "trnd: nu must contain positive degrees of freedom",
        ));
    }

    let shape = if args.len() == 1 {
        normalize_shape(nu_shape.clone())
    } else {
        parse_shape_args(args.view().range(1..)?).await?
    };
    if nu.len() != 1 && normalize_shape(nu_shape) != shape {
        return Err(trnd_error(
            &ERROR_INVALID_ARGUMENT,
            "trnd: requested size must match non-scalar nu",
        ));
    }
    Ok((
        nu,
        shape,
        output_precision,
        gpu_source,
        integer_nu,
        integer_size,
    ))
}

fn is_typed_integer_value(value: &Value) -> bool {
    matches!(value, Value::Int(_))
        || matches!(value, Value::Tensor(tensor) if tensor.integer_storage().is_some())
        || matches!(value, Value::GpuTensor(handle) if runmat_accelerate_api::handle_integer_type(handle).is_some())
}

fn is_resident_typed_integer_value(value: &Value) -> bool {
    matches!(value, Value::GpuTensor(handle) if runmat_accelerate_api::handle_integer_type(handle).is_some())
}

async fn parse_shape_args(
    rest: crate::call::FunctionArgumentView<'_>,
) -> BuiltinResult<Vec<usize>> {
    let mut dims = Vec::new();
    for arg in rest {
        match extract_dims(arg, BUILTIN_NAME).await {
            Ok(Some(values)) => dims.extend(values),
            Ok(None) => {
                return Err(trnd_error(
                    &ERROR_INVALID_ARGUMENT,
                    format!(
                        "trnd: invalid size argument: {__vt_arg}",
                        __vt_arg = crate::value_text!(arg)
                    ),
                ));
            }
            Err(err) => return Err(trnd_error(&ERROR_INVALID_ARGUMENT, err)),
        }
    }
    Ok(normalize_dims(dims))
}

fn normalize_shape(mut shape: Vec<usize>) -> Vec<usize> {
    if shape.is_empty() {
        shape = vec![1, 1];
    } else if shape.len() == 1 {
        shape.push(1);
    }
    while shape.len() > 2 && shape.last() == Some(&1) {
        shape.pop();
    }
    shape
}

fn normalize_dims(dims: Vec<usize>) -> Vec<usize> {
    if dims.is_empty() {
        vec![0, 0]
    } else if dims.len() == 1 {
        vec![dims[0], dims[0]]
    } else {
        normalize_shape(dims)
    }
}

#[cfg(test)]
mod tests;
