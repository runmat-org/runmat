//! MATLAB-compatible `ifftn` builtin with GPU-aware semantics for RunMat.

use super::common::{
    complex_tensor_to_real_value, download_owned_provider_complex_tensor,
    download_provider_complex_tensor, ensure_wide_integer_data_exact, gather_gpu_complex_tensor,
    gpu_metadata_snapshot, is_wide_integer_value, parse_nd_sizes_value, parse_symflag,
    restore_complex_gpu_result, restore_gpu_metadata, restore_real_gpu_result, same_gpu_handle,
    transform_complex_tensor, transform_nd_complex_tensor, valid_provider_fft_output,
    value_to_complex_tensor, TransformDirection,
};
use crate::builtins::common::random_args::complex_tensor_into_value;
use crate::builtins::common::spec::{
    BroadcastSemantics, BuiltinFusionSpec, BuiltinGpuSpec, ConstantStrategy, GpuOpKind,
    ProviderHook, ReductionNaN, ResidencyPolicy, ScalarType, ShapeRequirements,
};
use crate::{build_runtime_error, BuiltinResult, RuntimeError};
use runmat_accelerate_api::GpuTensorHandle;
use runmat_builtins::*;
use runmat_value::{ComplexTensor, Value};

use runmat_macros::runtime_builtin;

#[runmat_macros::register_gpu_spec(builtin_path = "crate::builtins::math::fft::ifftn")]
pub const GPU_SPEC: BuiltinGpuSpec = BuiltinGpuSpec {
    name: "ifftn",
    op_kind: GpuOpKind::Custom("ifftn"),
    supported_precisions: &[ScalarType::F32, ScalarType::F64],
    broadcast: BroadcastSemantics::Matlab,
    provider_hooks: &[ProviderHook::Custom("ifft_dim")],
    constant_strategy: ConstantStrategy::InlineLiteral,
    residency: ResidencyPolicy::NewHandle,
    nan_mode: ReductionNaN::Include,
    two_pass_threshold: None,
    workgroup_size: None,
    accepts_nan_mode: false,
    notes: "Performs sequential `ifft_dim` passes along each transformed axis; falls back to host execution when unavailable.",
};

#[runmat_macros::register_fusion_spec(builtin_path = "crate::builtins::math::fft::ifftn")]
pub const FUSION_SPEC: BuiltinFusionSpec = BuiltinFusionSpec {
    name: "ifftn",
    shape: ShapeRequirements::Any,
    constant_strategy: ConstantStrategy::InlineLiteral,
    elementwise: None,
    reduction: None,
    emits_nan: false,
    notes: "ifftn terminates fusion plans; fused kernels are not generated for N-D inverse FFTs.",
};

const BUILTIN_NAME: &str = "ifftn";

fn ifftn_error(error: &'static BuiltinErrorDescriptor) -> RuntimeError {
    ifftn_error_with_message(error.message, error)
}

fn ifftn_error_with_detail(
    error: &'static BuiltinErrorDescriptor,
    detail: impl AsRef<str>,
) -> RuntimeError {
    ifftn_error_with_message(format!("{}: {}", error.message, detail.as_ref()), error)
}

fn ifftn_error_with_source(
    error: &'static BuiltinErrorDescriptor,
    detail: impl AsRef<str>,
    source: RuntimeError,
) -> RuntimeError {
    let mut builder = build_runtime_error(format!("{}: {}", error.message, detail.as_ref()))
        .with_builtin(BUILTIN_NAME)
        .with_source(source);
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

fn ifftn_error_with_message(
    message: impl Into<String>,
    error: &'static BuiltinErrorDescriptor,
) -> RuntimeError {
    let mut builder = build_runtime_error(message).with_builtin(BUILTIN_NAME);
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

fn ifftn_provider_error(detail: impl AsRef<str>) -> RuntimeError {
    build_runtime_error(format!(
        "ifftn: provider integrity error: {}",
        detail.as_ref()
    ))
    .with_builtin(BUILTIN_NAME)
    .with_identifier(
        IFFTN_ERROR_PROVIDER_INTEGRITY
            .identifier
            .expect("ifftn provider-integrity descriptor identifier"),
    )
    .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
    .build()
}

#[runtime_builtin(
    name = "ifftn",
    binding_variant = "default",
    builtin_path = "crate::builtins::math::fft::ifftn"
)]
async fn ifftn_builtin_registered(
    value: Value,
    rest: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    crate::builtins::common::validation::reject_typed_complex_integer(&value, "ifftn")?;
    if is_wide_integer_value(&value) {
        crate::compatibility::ensure_builtin_extension_enabled(
            &IFFTN_WIDE_DATA_EXTENSION,
            BUILTIN_NAME,
        )?;
        ensure_wide_integer_data_exact(&value, BUILTIN_NAME)?;
    }
    if rest.iter().any(is_wide_integer_value) {
        crate::compatibility::ensure_builtin_extension_enabled(
            &IFFTN_WIDE_CONTROL_EXTENSION,
            BUILTIN_NAME,
        )?;
    }
    let (sizes, symmetric) = parse_ifftn_arguments(rest.view())?;
    if let Some(ref sizes) = sizes {
        if sizes.len() < ifftn_input_rank(&value) {
            crate::compatibility::ensure_builtin_extension_enabled(
                &IFFTN_SHORT_SIZE_EXTENSION,
                BUILTIN_NAME,
            )?;
        }
        if sizes.contains(&0) {
            crate::compatibility::ensure_builtin_extension_enabled(
                &IFFTN_ZERO_SIZE_EXTENSION,
                BUILTIN_NAME,
            )?;
        }
    }
    match value {
        Value::GpuTensor(handle) => ifftn_gpu(handle, sizes, symmetric).await,
        other => ifftn_host(other, sizes, symmetric),
    }
}

#[cfg(test)]
async fn ifftn_builtin(value: Value, rest: Vec<Value>) -> BuiltinResult<Value> {
    let rest = crate::call::BuiltinArguments::from_borrowed(&rest, None)?;
    ifftn_builtin_registered(value, rest).await
}

fn ifftn_host(value: Value, sizes: Option<Vec<usize>>, symmetric: bool) -> BuiltinResult<Value> {
    let tensor = value_to_complex_tensor(value, BUILTIN_NAME).map_err(|source| {
        ifftn_error_with_source(
            &IFFTN_ERROR_INVALID_INPUT,
            "input conversion failed",
            source,
        )
    })?;
    let transformed = ifftn_complex_tensor(tensor, sizes)?;
    finalize_ifftn_output(transformed, symmetric)
}

async fn ifftn_gpu(
    handle: GpuTensorHandle,
    sizes: Option<Vec<usize>>,
    symmetric: bool,
) -> BuiltinResult<Value> {
    if let Some(ref spec) = sizes {
        if spec.is_empty() || spec.contains(&0) {
            return ifftn_gpu_fallback(handle, sizes, symmetric).await;
        }
    }

    if let Some(provider) = runmat_accelerate_api::provider_for_handle(&handle) {
        if runmat_accelerate_api::handle_integer_type(&handle).is_some()
            || runmat_accelerate_api::handle_is_logical(&handle)
        {
            return ifftn_gpu_fallback(handle, sizes, symmetric).await;
        }
        let mut current = handle.clone();
        let mut logical_shape = current.shape().to_vec();
        if logical_shape.is_empty() {
            logical_shape.push(1);
        }
        let axis_count = sizes
            .as_ref()
            .map(|v| v.len())
            .unwrap_or_else(|| logical_shape.len());
        let precision = runmat_accelerate_api::handle_precision(&handle)
            .unwrap_or_else(|| provider.precision());
        let input_metadata = gpu_metadata_snapshot(&handle);

        for axis in 0..axis_count {
            let len = sizes.as_ref().and_then(|v| v.get(axis).copied());
            while logical_shape.len() <= axis {
                logical_shape.push(1);
            }
            if let Some(len) = len {
                logical_shape[axis] = len;
            }
            match provider.ifft_dim(&current, len, axis).await {
                Ok(next) => {
                    if same_gpu_handle(&next, &handle) || same_gpu_handle(&next, &current) {
                        if same_gpu_handle(&next, &handle) {
                            restore_gpu_metadata(&handle, input_metadata);
                        }
                        return Err(ifftn_provider_error(format!(
                            "ifft_dim pass {} aliased a protected handle",
                            axis + 1
                        )));
                    }
                    if !valid_provider_fft_output(
                        provider,
                        &next,
                        &logical_shape,
                        runmat_accelerate_api::GpuTensorStorage::ComplexInterleaved,
                        precision,
                    ) {
                        return Err(ifftn_provider_error(format!(
                            "ifft_dim pass {} returned malformed metadata",
                            axis + 1
                        )));
                    }
                    current = next;
                }
                Err(error) if error.is_unsupported() => {
                    let downloaded = if same_gpu_handle(&current, &handle) {
                        gather_gpu_complex_tensor(&handle, BUILTIN_NAME).await
                    } else {
                        download_provider_complex_tensor(provider, &current, BUILTIN_NAME).await
                    }
                    .map_err(|source| {
                        let mut error = ifftn_provider_error(format!(
                            "partial provider result download failed: {source}"
                        ));
                        error.source = Some(Box::new(source));
                        error
                    })?;
                    let mut transformed = downloaded;
                    for remaining_axis in axis..axis_count {
                        let remaining_len = sizes
                            .as_ref()
                            .and_then(|values| values.get(remaining_axis).copied());
                        transformed = transform_complex_tensor(
                            transformed,
                            remaining_len,
                            Some(remaining_axis + 1),
                            TransformDirection::Inverse,
                            BUILTIN_NAME,
                        )?;
                    }
                    return restore_ifftn_gpu_result(&handle, transformed, symmetric);
                }
                Err(error) => {
                    return Err(crate::runtime_error::with_provider_execution_source(
                        ifftn_provider_error(format!("ifft_dim pass {} failed: {error}", axis + 1)),
                        error,
                    ));
                }
            }
        }

        if !symmetric {
            return Ok(Value::GpuTensor(current));
        }
        let complex = download_owned_provider_complex_tensor(provider, current, BUILTIN_NAME)
            .await
            .map_err(|source| {
                let mut error =
                    ifftn_provider_error(format!("provider result download failed: {source}"));
                error.source = Some(Box::new(source));
                error
            })?;
        return restore_ifftn_gpu_result(&handle, complex, true);
    }

    ifftn_gpu_fallback(handle, sizes, symmetric).await
}

async fn ifftn_gpu_fallback(
    handle: GpuTensorHandle,
    sizes: Option<Vec<usize>>,
    symmetric: bool,
) -> BuiltinResult<Value> {
    let complex = gather_gpu_complex_tensor(&handle, BUILTIN_NAME)
        .await
        .map_err(|source| {
            ifftn_error_with_source(&IFFTN_ERROR_INVALID_INPUT, "gpu gather failed", source)
        })?;
    let transformed = ifftn_complex_tensor(complex, sizes)?;
    restore_ifftn_gpu_result(&handle, transformed, symmetric)
}

fn restore_ifftn_gpu_result(
    source: &GpuTensorHandle,
    transformed: ComplexTensor,
    symmetric: bool,
) -> BuiltinResult<Value> {
    if symmetric {
        let Value::Tensor(real) = finalize_ifftn_output(transformed, true)? else {
            unreachable!("symmetric ifftn produces a real tensor")
        };
        restore_real_gpu_result(source, &real, BUILTIN_NAME)
    } else {
        restore_complex_gpu_result(source, &transformed, BUILTIN_NAME)
    }
}

fn ifftn_complex_tensor(
    tensor: ComplexTensor,
    sizes: Option<Vec<usize>>,
) -> BuiltinResult<ComplexTensor> {
    transform_nd_complex_tensor(
        tensor,
        sizes.as_deref(),
        TransformDirection::Inverse,
        BUILTIN_NAME,
    )
    .map_err(|source| ifftn_error_with_source(&IFFTN_ERROR_INTERNAL, "transform failed", source))
}

fn finalize_ifftn_output(tensor: ComplexTensor, symmetric: bool) -> BuiltinResult<Value> {
    if symmetric {
        complex_tensor_to_real_value(tensor, BUILTIN_NAME).map_err(|source| {
            ifftn_error_with_source(
                &IFFTN_ERROR_INTERNAL,
                "real-value extraction failed",
                source,
            )
        })
    } else {
        Ok(complex_tensor_into_value(tensor))
    }
}

fn parse_ifftn_arguments(
    args: crate::call::FunctionArgumentView<'_>,
) -> BuiltinResult<(Option<Vec<usize>>, bool)> {
    if args.is_empty() {
        return Ok((None, false));
    }

    let (symflag, rem) = split_symflag(args)?;
    let symmetric = symflag.unwrap_or(false);

    let sizes = match rem.len() {
        0 => None,
        1 => Some(parse_sizes_value(&rem[0])?),
        _ => return Err(ifftn_error(&IFFTN_ERROR_ARG_COUNT)),
    };
    Ok((sizes, symmetric))
}

fn split_symflag(
    args: crate::call::FunctionArgumentView<'_>,
) -> BuiltinResult<(Option<bool>, crate::call::FunctionArgumentView<'_>)> {
    if let Some(last) = args.last() {
        let rest = args
            .range(..args.len() - 1)
            .expect("bounded ifftn control range");
        if let Some(flag) = parse_symflag(last, BUILTIN_NAME).map_err(|source| {
            ifftn_error_with_source(&IFFTN_ERROR_INVALID_SYMFLAG, "symflag parse failed", source)
        })? {
            for value in rest {
                if parse_symflag(value, BUILTIN_NAME)
                    .map_err(|source| {
                        ifftn_error_with_source(
                            &IFFTN_ERROR_INVALID_SYMFLAG,
                            "symflag parse failed",
                            source,
                        )
                    })?
                    .is_some()
                {
                    return Err(ifftn_error_with_detail(
                        &IFFTN_ERROR_INVALID_SYMFLAG,
                        "symmetry flag must appear once at the end",
                    ));
                }
            }
            return Ok((Some(flag), rest));
        }
    }

    for value in args {
        if parse_symflag(value, BUILTIN_NAME)
            .map_err(|source| {
                ifftn_error_with_source(
                    &IFFTN_ERROR_INVALID_SYMFLAG,
                    "symflag parse failed",
                    source,
                )
            })?
            .is_some()
        {
            return Err(ifftn_error_with_detail(
                &IFFTN_ERROR_INVALID_SYMFLAG,
                "symmetry flag must appear as the final argument",
            ));
        }
    }

    Ok((None, args))
}

fn parse_sizes_value(value: &Value) -> BuiltinResult<Vec<usize>> {
    validate_size_vector_shape(value)?;
    parse_nd_sizes_value(value, BUILTIN_NAME).map_err(|source| {
        ifftn_error_with_detail(
            &IFFTN_ERROR_INVALID_SIZE,
            format!("SIZE parse failed: {source}"),
        )
    })
}

fn ifftn_input_rank(value: &Value) -> usize {
    let rank = match value {
        Value::Tensor(tensor) => tensor.shape().len(),
        Value::ComplexTensor(tensor) => tensor.shape().len(),
        Value::LogicalArray(array) => array.shape.len(),
        Value::GpuTensor(handle) => handle.shape().len(),
        _ => 2,
    };
    rank.max(2)
}

fn validate_size_vector_shape(value: &Value) -> BuiltinResult<()> {
    let vector_shape = |shape: &[usize]| {
        shape.is_empty()
            || shape.len() == 1
            || (shape.len() == 2 && (shape[0] == 1 || shape[1] == 1))
    };
    match value {
        Value::Tensor(tensor) if !vector_shape(tensor.shape()) => Err(ifftn_error_with_detail(
            &IFFTN_ERROR_INVALID_SIZE,
            "SIZE must be a row or column vector",
        )),
        Value::LogicalArray(array) if !vector_shape(&array.shape) => Err(ifftn_error_with_detail(
            &IFFTN_ERROR_INVALID_SIZE,
            "SIZE must be a row or column vector",
        )),
        Value::Complex(_, _) | Value::ComplexTensor(_) => Err(ifftn_error_with_detail(
            &IFFTN_ERROR_INVALID_SIZE,
            "SIZE must be real-valued",
        )),
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests;
