//! Typed uploads preserve numeric storage and admit logical producer output.
use super::*;

pub(super) fn provider_failure(
    error: runmat_accelerate_api::ProviderExecutionError,
) -> RuntimeError {
    crate::runtime_error::with_provider_execution_source(
        gpu_array_error_with_message(format!("gpuArray: {error}"), &GPUARRAY_ERROR_PROVIDER_IO),
        error,
    )
}

pub(super) fn upload_real_tensor(
    provider: &'static dyn runmat_accelerate_api::AccelProvider,
    tensor: &Tensor,
    logical: bool,
    protected: &[&GpuTensorHandle],
) -> BuiltinResult<GpuTensorHandle> {
    if logical {
        // cast_tensor has already checked the logical conversion and produced
        // canonical zero/one values. Classification belongs to the producer.
        let bits: Vec<u8> = tensor
            .materialize_f64()
            .iter()
            .map(|value| u8::from(*value != 0.0))
            .collect();
        runmat_accelerate_api::upload_logical_protecting(
            provider,
            &runmat_accelerate_api::HostLogicalTensorView {
                data: &bits,
                shape: tensor.shape(),
            },
            protected,
        )
        .map_err(|error| {
            provider_failure(runmat_accelerate_api::ProviderExecutionError::from_source(
                error,
            ))
        })
    } else {
        gpu_helpers::upload_tensor_protecting_typed(provider, tensor, protected).map_err(|error| {
            provider_failure(runmat_accelerate_api::ProviderExecutionError::from_source(
                error,
            ))
        })
    }
}

#[cfg(test)]
mod tests;
