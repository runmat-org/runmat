//! Lower channel geometry to the same resident row operation as networks.

use super::{provider_failure, validate_unary_forward_result};
use crate::builtins::{
    common::gpu_helpers::{self, GpuOutputAliasPolicy, UnaryGpuOutputContract},
    deep_learning::{deep_learning_error, model::plan::axes::AxisPlan, unsupported_error},
};
use crate::{context::RuntimeContext, BuiltinResult};
use runmat_accelerate_api::{
    handle_is_logical, handle_precision, handle_storage, AccelProvider, GpuTensorHandle,
    GpuTensorLayout, GpuTensorStorage, ProviderExecutionError,
};
use runmat_builtins::DeepLearningAxisLabel;

pub(super) async fn rows(
    provider: &'static dyn AccelProvider,
    matrix: &GpuTensorHandle,
    function: &'static str,
) -> BuiltinResult<GpuTensorHandle> {
    let value = provider
        .activation_softmax_rows(matrix)
        .await
        .map_err(|error| provider_failure(function, "resident row softmax", error))?;
    validate_unary_forward_result(value, matrix, provider, function)
}

pub(in crate::builtins::deep_learning) async fn standalone(
    input: &GpuTensorHandle,
    axes: &AxisPlan,
    runtime: Option<&RuntimeContext>,
    function: &'static str,
) -> BuiltinResult<GpuTensorHandle> {
    let invalid = |detail| deep_learning_error(function, format!("{function}: {detail}"));
    if input.shape() != axes.shape()
        || handle_storage(input) != GpuTensorStorage::Real
        || handle_precision(input).is_none()
        || handle_is_logical(input)
    {
        return Err(invalid(
            "resident softmax requires real single or double data",
        ));
    }
    let channel = axes
        .layout()
        .index(DeepLearningAxisLabel::Channel)
        .ok_or_else(|| invalid("resident softmax requires channel geometry"))?;
    super::mixed::admit_cancellation(runtime, function)?;
    // Empty arrays have no channel values to transform.
    if axes.element_count() == 0 {
        input
            .allocation_lease()
            .validate_live()
            .map_err(|error| provider_failure(function, "resident input lease", error.into()))?;
        return Ok(input.clone());
    }
    let provider = gpu_helpers::require_resident_compute_owner(input, || {
        unsupported_error(
            function,
            format!("{function}: resident softmax needs its original provider"),
        )
    })?;
    let order = (0..input.shape().len())
        .filter(|&axis| axis != channel)
        .chain(std::iter::once(channel))
        .collect::<Vec<_>>();
    let mut inverse = vec![0usize; order.len()];
    for (position, &axis) in order.iter().enumerate() {
        inverse[axis] = position;
    }
    let channels = axes.shape()[channel];
    let matrix_shape = [axes.element_count() / channels, channels];
    let result = async {
        let contiguous = reorder(provider, input, &order, function)?;
        let presented_shape = contiguous.shape().to_vec();
        super::mixed::admit_cancellation(runtime, function)?;
        let matrix = reshape(provider, &contiguous, &matrix_shape, function)?;
        let output = rows(provider, &matrix, function).await?;
        super::mixed::admit_cancellation(runtime, function)?;
        let output = reshape(provider, &output, &presented_shape, function)?;
        let output = reorder(provider, &output, &inverse, function)?;
        super::mixed::admit_cancellation(runtime, function)?;
        gpu_helpers::propagate_owned_output_provenance(output, [input])
    }
    .await;
    result.map_err(|mut error| {
        // Earlier layout steps may already have submitted provider work.
        error.gpu_gather_retry = crate::GpuGatherRetry::Never;
        error
    })
}

fn checked_layout(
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
                "{function}: provider returned an invalid resident softmax layout"
            ))
            .with_builtin(function)
            .with_identifier("RunMat:gpu:ProviderPayloadMismatch")
            .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
            .build(),
        ))
    }
}

fn reshape(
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
            "resident softmax reshape",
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
    checked_layout(provider, input, output, shape, alias, function)
}

fn reorder(
    provider: &'static dyn AccelProvider,
    input: &GpuTensorHandle,
    order: &[usize],
    function: &'static str,
) -> BuiltinResult<GpuTensorHandle> {
    if order.iter().copied().eq(0..order.len()) {
        return Ok(input.clone());
    }
    let shape = order
        .iter()
        .map(|&axis| input.shape()[axis])
        .collect::<Vec<_>>();
    let no_move = order
        .iter()
        .copied()
        .filter(|&axis| input.shape()[axis] > 1)
        .eq((0..order.len()).filter(|&axis| input.shape()[axis] > 1));
    if no_move {
        return reshape(provider, input, &shape, function);
    }
    let output = provider
        .permute(input, order)
        .map_err(|error| provider_failure(function, "resident softmax axis permutation", error))?
        .ok_or_else(|| {
            unsupported_error(
                function,
                format!("{function}: the provider cannot permute the softmax channel axis"),
            )
        })?;
    // A permutation of a lazy transpose may cancel the view and restore its
    // base shape without an allocation. Validate that exact 2-D case.
    if order == [1, 0]
        && input.view().layout() != GpuTensorLayout::Contiguous
        && input.shares_allocation_with(&output)
    {
        let output = super::validate_layout_transpose(output, input, provider, function)?;
        return checked_layout(
            provider,
            input,
            output,
            &shape,
            GpuOutputAliasPolicy::AllowInput,
            function,
        );
    }
    checked_layout(
        provider,
        input,
        output,
        &shape,
        GpuOutputAliasPolicy::RequireDistinctAllocation,
        function,
    )
}
