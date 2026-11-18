//! Checked native view changes used by standalone resident DL operations.

use super::provider_failure;
use crate::builtins::common::gpu_helpers::{self, GpuOutputAliasPolicy, UnaryGpuOutputContract};
use crate::BuiltinResult;
use runmat_accelerate_api::{
    handle_precision, AccelProvider, GpuTensorHandle, GpuTensorLayout, GpuTensorStorage,
    ProviderExecutionError,
};

pub(super) fn checked_contiguous(
    provider: &'static dyn AccelProvider,
    input: &GpuTensorHandle,
    output: GpuTensorHandle,
    shape: &[usize],
    alias: GpuOutputAliasPolicy,
    function: &'static str,
) -> BuiltinResult<GpuTensorHandle> {
    if output.view().layout() == GpuTensorLayout::Contiguous
        && gpu_helpers::unary_gpu_output_matches_shape(
            &output,
            input,
            provider,
            shape,
            UnaryGpuOutputContract {
                storage: GpuTensorStorage::Real,
                precision: handle_precision(input),
                integer: None,
                logical: false,
                alias,
            },
        )
    {
        Ok(output)
    } else {
        Err(gpu_helpers::reject_gpu_output(
            output,
            crate::build_runtime_error(format!(
                "{function}: provider returned an invalid resident layout"
            ))
            .with_builtin(function)
            .with_identifier("RunMat:gpu:ProviderPayloadMismatch")
            .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
            .build(),
        ))
    }
}

pub(super) fn reshape(
    provider: &'static dyn AccelProvider,
    input: &GpuTensorHandle,
    shape: &[usize],
    function: &'static str,
) -> BuiltinResult<GpuTensorHandle> {
    if input.shape() == shape && input.view().layout() == GpuTensorLayout::Contiguous {
        return Ok(input.clone());
    }
    let output = provider.reshape(input, shape).map_err(|error| {
        provider_failure(
            function,
            "resident reshape",
            ProviderExecutionError::from(error).with_unproven_effects(),
        )
    })?;
    let alias = if input.view().layout() != GpuTensorLayout::Contiguous
        && input.shape().iter().filter(|&&extent| extent > 1).count() > 1
    {
        GpuOutputAliasPolicy::RequireDistinctAllocation
    } else {
        GpuOutputAliasPolicy::AllowInput
    };
    checked_contiguous(provider, input, output, shape, alias, function)
}
