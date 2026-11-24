//! Pad gpuArray inputs on their owning device.
//!
//! The host plans which source element each output element copies. The
//! provider gathers those elements into the result, and constant padding
//! scatters a filler of the input's class into the added positions. When the
//! provider lacks these indexing kernels, or the fill needs a host class
//! conversion (integer, logical or complex fills), the input pads through the
//! host route and the result returns to the same device.
use super::controls::Options;
use super::*;
use crate::builtins::common::gpu_helpers;
use crate::context::host_allocation::HostTypedWorkspace;
use runmat_accelerate_api::{AccelProvider, GpuTensorHandle, GpuTensorStorage};

pub(super) async fn evaluate(
    runtime: Option<&RuntimeContext>,
    handle: &GpuTensorHandle,
    target: &Value,
    options: Options<'_>,
) -> BuiltinResult<Value> {
    let provider = gpu_helpers::require_resident_compute_owner(handle, || {
        invalid("no acceleration provider owns the gpuArray input")
    })?;
    let _residency = gpu_helpers::ResidencyRestoreGuard::new(handle);
    if let Some(result) = device(runtime, provider, handle, target, options).await? {
        return Ok(result);
    }
    host(runtime, provider, handle, target, options).await
}

/// A real fill the provider can write without a host class conversion.
fn device_fill(handle: &GpuTensorHandle, fill: Option<&Value>) -> Option<f64> {
    let value = match fill {
        None => 0.0,
        Some(Value::Tensor(tensor)) if tensor.is_empty() => 0.0,
        Some(Value::Num(value)) => *value,
        Some(_) => return None,
    };
    if value.to_bits() == 0.0f64.to_bits() {
        return Some(value);
    }
    let floating = runmat_accelerate_api::handle_integer_type(handle).is_none()
        && !runmat_accelerate_api::handle_is_logical(handle)
        && runmat_accelerate_api::handle_storage(handle) == GpuTensorStorage::Real;
    floating.then_some(value)
}

fn provider_failure(
    cause: impl Into<runmat_accelerate_api::ProviderExecutionError>,
) -> RuntimeError {
    let cause = cause.into();
    crate::runtime_error::with_provider_execution_source(
        crate::build_runtime_error(format!("paddata: provider padding failed: {cause}"))
            .with_builtin("paddata")
            .with_identifier("RunMat:paddata:ProviderFailed")
            .build(),
        cause,
    )
}

/// Allocate `shape` in the input's class and fill it on the device.
fn filled(
    provider: &dyn AccelProvider,
    handle: &GpuTensorHandle,
    shape: &[usize],
    fill: f64,
) -> BuiltinResult<Option<GpuTensorHandle>> {
    let zeros = match provider.zeros_like(handle, shape) {
        Ok(Some(zeros)) => zeros,
        Ok(None) => return Ok(None),
        Err(cause) if cause.is_unsupported() => return Ok(None),
        Err(cause) => return Err(provider_failure(cause)),
    };
    if fill.to_bits() == 0.0f64.to_bits() {
        return Ok(Some(zeros));
    }
    match provider.fill_like(&zeros, fill) {
        Ok(filled) => Ok(filled),
        Err(cause) if cause.is_unsupported() => Ok(None),
        Err(cause) => Err(provider_failure(cause)),
    }
}

enum Indices {
    Managed(HostTypedWorkspace<u32>),
    Ordinary(Vec<u32>),
}
impl Indices {
    fn as_mut_slice(&mut self) -> &mut [u32] {
        match self {
            Self::Managed(indices) => indices.as_mut_slice(),
            Self::Ordinary(indices) => indices.as_mut_slice(),
        }
    }
}

async fn device(
    runtime: Option<&RuntimeContext>,
    provider: &dyn AccelProvider,
    handle: &GpuTensorHandle,
    target: &Value,
    options: Options<'_>,
) -> BuiltinResult<Option<Value>> {
    let Some(fill) = device_fill(handle, options.fill) else {
        return Ok(None);
    };
    let shape = handle.shape().to_vec();
    let Some(len) = shape
        .iter()
        .try_fold(1usize, |count, &extent| count.checked_mul(extent))
    else {
        return Ok(None);
    };
    let geometry = super::geometry::prepare(runtime, &shape, len, target, options, |count, _| {
        HostTypedWorkspace::<u32>::quoted_bytes(count)?
            .checked_mul(2)
            .ok_or(HostAllocationError::Overflow)
    })
    .await?;
    let Some(geometry) = geometry else {
        return Ok(Some(Value::GpuTensor(handle.clone())));
    };
    let count = geometry.count;
    if u32::try_from(count).is_err() || u32::try_from(len).is_err() {
        return Ok(None);
    }
    let workspace = |runtime: Option<&RuntimeContext>| -> BuiltinResult<Indices> {
        match (&geometry.receipt, runtime) {
            (Some(receipt), Some(runtime)) => receipt
                .temporary_typed::<u32>(runtime, count)
                .map(Indices::Managed)
                .map_err(|cause| allocation(Some(runtime), cause)),
            _ => {
                let mut indices = runmat_value::exact_capacity_vec(count)
                    .map_err(|cause| allocation(runtime, cause.into()))?;
                indices.resize(count, 0);
                Ok(Indices::Ordinary(indices))
            }
        }
    };
    let mut sources = workspace(runtime)?;
    let mut added = workspace(runtime)?;
    let mut added_count = 0usize;
    let mut budget = runtime.map(RuntimeContext::cpu_cooperation);
    for index in 0..count {
        match geometry.source_index(runtime, index, &mut budget).await? {
            Some(source) => sources.as_mut_slice()[index] = source as u32,
            None => {
                added.as_mut_slice()[added_count] = index as u32;
                added_count += 1;
            }
        }
    }
    geometry.checkpoint(runtime)?;
    let output_shape = geometry.shape().to_vec();
    let output = if added_count == count {
        match filled(provider, handle, &output_shape, fill)? {
            Some(output) => output,
            None => return Ok(None),
        }
    } else {
        let gathered = match provider.gather_linear(handle, sources.as_mut_slice(), &output_shape) {
            Ok(gathered) => gathered,
            Err(cause) if runmat_accelerate_api::is_unsupported_provider_operation(&cause) => {
                return Ok(None)
            }
            Err(cause) => {
                return Err(provider_failure(
                    runmat_accelerate_api::ProviderExecutionError::from(cause),
                ))
            }
        };
        if added_count > 0 {
            let Some(filler) = filled(provider, handle, &[added_count, 1], fill)? else {
                return Ok(None);
            };
            if let Err(cause) =
                provider.scatter_linear(&gathered, &added.as_mut_slice()[..added_count], &filler)
            {
                if runmat_accelerate_api::is_unsupported_provider_operation(&cause) {
                    return Ok(None);
                }
                return Err(gpu_helpers::reject_gpu_output(
                    gathered,
                    provider_failure(
                        runmat_accelerate_api::ProviderExecutionError::from(cause).after_effect(),
                    ),
                ));
            }
        }
        gathered
    };
    geometry.checkpoint(runtime)?;
    let output = gpu_helpers::propagate_owned_output_provenance(output, [handle])?;
    gpu_helpers::resident_gpu_value(output).map(Some)
}

/// Pad through the host owner and return the result to the input's device.
async fn host(
    runtime: Option<&RuntimeContext>,
    provider: &dyn AccelProvider,
    handle: &GpuTensorHandle,
    target: &Value,
    options: Options<'_>,
) -> BuiltinResult<Value> {
    let host = gpu_helpers::download_value_preserving_residency_async(provider, handle).await?;
    let padded = super::numeric::evaluate(runtime, &host, target, options).await?;
    let padded = match padded {
        Value::Num(value) => {
            Value::Tensor(runmat_value::Tensor::new(vec![value], vec![1, 1]).map_err(invalid)?)
        }
        Value::Bool(value) => Value::LogicalArray(
            runmat_value::LogicalArray::new(vec![u8::from(value)], vec![1, 1]).map_err(invalid)?,
        ),
        other => other,
    };
    let output = match padded {
        Value::Tensor(tensor) => {
            gpu_helpers::upload_tensor_protecting(provider, &tensor, &[handle])?
        }
        Value::ComplexTensor(tensor) => {
            gpu_helpers::upload_complex_tensor_protecting(provider, &tensor, &[handle])?
        }
        Value::LogicalArray(array) => runmat_accelerate_api::upload_logical_protecting(
            provider,
            &runmat_accelerate_api::HostLogicalTensorView {
                data: &array.data,
                shape: &array.shape,
            },
            &[handle],
        )
        .map_err(|cause| {
            crate::build_runtime_error(format!("paddata: logical upload failed: {cause}"))
                .with_builtin("paddata")
                .with_source(cause)
                .build()
        })?,
        _ => return Err(invalid("gpuArray download did not retain tensor storage")),
    };
    let output = gpu_helpers::propagate_owned_output_provenance(output, [handle])?;
    gpu_helpers::resident_gpu_value(output)
}
