//! Four-quadrant inverse tangent in degrees, with numeric owner preservation.
use runmat_accelerate_api::{AccelProvider, GpuTensorHandle, GpuTensorStorage};
use runmat_builtins::{
    BuiltinErrorDescriptor, ATAN2D_CHARACTER_INPUT_EXTENSION, ATAN2D_ERROR_COMPLEX_UNSUPPORTED,
    ATAN2D_ERROR_INTERNAL, ATAN2D_ERROR_INVALID_INPUT, ATAN2D_ERROR_SIZE_MISMATCH,
    ATAN2D_ERROR_TOO_MANY_OUTPUTS, ATAN2D_INTEGER_INPUT_EXTENSION, ATAN2D_LOGICAL_INPUT_EXTENSION,
};
use runmat_macros::runtime_builtin;
use runmat_value::{Tensor, Value};

use crate::builtins::common::{
    binary as common_binary, broadcast::BroadcastPlan, gpu_helpers, tensor,
};
use crate::execution::{RootedValue, RootedValueLease};
use crate::{build_runtime_error, BuiltinResult, RuntimeError};

const NAME: &str = "atan2d";
mod tabular;
mod admission;

#[runtime_builtin(
    name = "atan2d",
    binding_variant = "default",
    builtin_path = "crate::builtins::math::trigonometry::atan2d"
)]
async fn atan2d_builtin(y: Value, x: Value) -> BuiltinResult<RootedValue> {
    let _inputs = RootedValueLease::for_values([&y, &x].into_iter())
        .map_err(|cause| cause.into_runtime_error())?;
    crate::output_count::validate_fixed_outputs(
        &runmat_builtins::ATAN2D_DESCRIPTOR,
        &ATAN2D_ERROR_TOO_MANY_OUTPUTS,
        NAME,
    )?;
    match crate::builtins::table::plan_binary(y, x)
        .map_err(|cause| error(&ATAN2D_ERROR_INVALID_INPUT, cause))?
    {
        common_binary::BinaryInputPlan::Values(values) => {
            let (y, x) = *values;
            admission::pair(&y, &x)?;
            admission::host_integer_exactness(&y, &x)?;
            admission::exact_integer_boundaries(&y, &x).await?;
            let output = atan2d_admitted(y, x, &[]).await?;
            RootedValue::new(output).map_err(|cause| cause.into_runtime_error())
        }
        common_binary::BinaryInputPlan::Structured(plan) => {
            let crate::builtins::table::TabularBinaryPlan {
                source,
                variables,
                right_values,
            } = plan;
            tabular::execute(source, variables, right_values).await
        }
    }
}

async fn atan2d_admitted(
    y: Value,
    x: Value,
    protected: &[GpuTensorHandle],
) -> BuiltinResult<Value> {
    let mut sources = Vec::with_capacity(2);
    for input in [&y, &x] {
        if let Value::GpuTensor(handle) = input {
            if runmat_accelerate_api::handle_storage(handle) != GpuTensorStorage::Real {
                return Err(error(&ATAN2D_ERROR_COMPLEX_UNSUPPORTED, "complex input"));
            }
            sources.push(handle.clone());
        }
    }
    let owner: Option<&'static dyn AccelProvider> = match sources.as_slice() {
        [] => None,
        [one] => Some(
            gpu_helpers::exact_provider_for_handle(one)
                .ok_or_else(|| error(&ATAN2D_ERROR_INTERNAL, "GPU input has no owning provider"))?,
        ),
        [left, right] => Some(
            gpu_helpers::exact_provider_for_binary_inputs(left, right)
                .map_err(|cause| error(&ATAN2D_ERROR_INVALID_INPUT, cause))?,
        ),
        _ => unreachable!("two input operands"),
    };
    let y = gather_if_resident(y).await?;
    let x = gather_if_resident(x).await?;
    let output = host(y, x)?;
    let Some(owner) = owner else {
        return Ok(output);
    };
    let prototype = sources
        .iter()
        .find(|source| runmat_accelerate_api::handle_is_explicit(source))
        .unwrap_or(&sources[0]);
    let mut protected_handles = Vec::with_capacity(sources.len() + protected.len());
    protected_handles.extend_from_slice(&sources);
    protected_handles.extend_from_slice(protected);
    crate::builtins::common::provider_restore::upload_value_like_protected(
        owner,
        output,
        NAME,
        prototype,
        &protected_handles,
    )
    .map_err(|cause| contextual_error(&ATAN2D_ERROR_INTERNAL, cause))
}

async fn gather_if_resident(value: Value) -> BuiltinResult<Value> {
    match value {
        Value::GpuTensor(handle) => gpu_helpers::gather_value_async(&Value::GpuTensor(handle))
            .await
            .map_err(|cause| contextual_error(&ATAN2D_ERROR_INTERNAL, cause)),
        other => Ok(other),
    }
}

fn host(y: Value, x: Value) -> BuiltinResult<Value> {
    let y = input_tensor(y)?;
    let x = input_tensor(x)?;
    let result =
        super::atan2::binary_angle::compute(&y, &x, super::atan2::binary_angle::Unit::Degrees)
            .map_err(|cause| match cause {
                super::atan2::binary_angle::ComputeError::SizeMismatch(detail) => {
                    error(&ATAN2D_ERROR_SIZE_MISMATCH, detail)
                }
                super::atan2::binary_angle::ComputeError::Internal(detail) => {
                    error(&ATAN2D_ERROR_INTERNAL, detail)
                }
            })?;
    Ok(tensor::tensor_into_value(result))
}

fn input_tensor(value: Value) -> BuiltinResult<Tensor> {
    match value {
        Value::Complex(_, _) | Value::ComplexTensor(_) => {
            Err(error(&ATAN2D_ERROR_COMPLEX_UNSUPPORTED, "complex input"))
        }
        Value::CharArray(chars) => Tensor::new(
            chars
                .data()
                .iter()
                .map(|character| u32::from(*character) as f64)
                .collect(),
            vec![chars.rows, chars.cols],
        )
        .map_err(|cause| error(&ATAN2D_ERROR_INTERNAL, cause)),
        other => tensor::value_into_tensor_for(NAME, other)
            .map_err(|cause| error(&ATAN2D_ERROR_INVALID_INPUT, cause)),
    }
}

fn error(
    descriptor: &'static BuiltinErrorDescriptor,
    cause: impl std::fmt::Display,
) -> RuntimeError {
    let mut builder =
        build_runtime_error(format!("{}: {cause}", descriptor.message)).with_builtin(NAME);
    if let Some(identifier) = descriptor.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

fn contextual_error(
    descriptor: &'static BuiltinErrorDescriptor,
    cause: RuntimeError,
) -> RuntimeError {
    let mut contextual = error(descriptor, cause.message());
    contextual.source = Some(Box::new(cause));
    contextual
}

#[cfg(test)]
mod tests;
