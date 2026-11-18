//! Lower channel geometry to the same resident row operation as networks.

use super::mixed::{ResidentExecution, ResidentStage, ResidentStageKind, ResidentTrace};
use super::{provider_failure, validate_unary_forward_result};
use crate::builtins::{
    common::gpu_helpers::{self, GpuOutputAliasPolicy, UnaryGpuOutputContract},
    deep_learning::{deep_learning_error, model::plan::axes::AxisPlan, unsupported_error},
};
use crate::{context::RuntimeContext, BuiltinResult};
use runmat_accelerate_api::{
    handle_is_logical, handle_precision, handle_storage, AccelProvider, GpuTensorHandle,
    GpuTensorLayout, GpuTensorStorage, ProviderExecutionError, ProviderResidentAdjointStage,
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
    capture: bool,
    runtime: Option<&RuntimeContext>,
    function: &'static str,
) -> BuiltinResult<ResidentExecution> {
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
        let output = input.clone();
        let trace = capture.then(|| ResidentTrace {
            stages: vec![ResidentStage {
                kind: ResidentStageKind::Materialize,
                input: input.clone(),
                output: output.clone(),
            }],
            output: output.clone(),
        });
        return Ok(ResidentExecution { output, trace });
    }
    let provider = gpu_helpers::require_resident_compute_owner(input, || {
        unsupported_error(
            function,
            format!("{function}: resident softmax needs its original provider"),
        )
    })?;
    let precision = handle_precision(input).expect("floating resident input was admitted");
    if capture
        && (!provider.real_sum_native_dim_supported(precision)
            || !provider.resident_network_adjoint_supported(
                &[ProviderResidentAdjointStage::SoftmaxRows],
                precision,
            ))
    {
        return Err(unsupported_error(
            function,
            format!("{function}: the provider does not support a resident row-softmax adjoint"),
        ));
    }
    let order = (0..input.shape().len())
        .filter(|&axis| axis != channel)
        .chain(std::iter::once(channel))
        .collect::<Vec<_>>();
    let mut inverse = vec![0usize; order.len()];
    for (position, &axis) in order.iter().enumerate() {
        inverse[axis] = position;
    }
    let channels = axes.shape()[channel];
    let layout = RowLayout {
        permuted_shape: order.iter().map(|&axis| axes.shape()[axis]).collect(),
        order,
        inverse,
        matrix_shape: [axes.element_count() / channels, channels],
    };
    let result: BuiltinResult<ResidentExecution> = async {
        let check = || super::mixed::admit_cancellation(runtime, function);
        let matrix = layout.lower(provider, input, &check, function)?;
        let rows = rows(provider, &matrix, function).await?;
        check()?;
        let output = layout.present(provider, &rows, &check, function)?;
        let output = gpu_helpers::propagate_owned_output_provenance(output, [input])?;
        let trace = capture.then(|| ResidentTrace {
            stages: vec![ResidentStage {
                kind: ResidentStageKind::SoftmaxChannels {
                    record: ChannelSoftmaxRecord { rows, layout },
                },
                input: input.clone(),
                output: output.clone(),
            }],
            output: output.clone(),
        });
        Ok(ResidentExecution { output, trace })
    }
    .await;
    result.map_err(|mut error| {
        // Earlier layout steps may already have submitted provider work.
        error.gpu_gather_retry = crate::GpuGatherRetry::Never;
        error
    })
}

struct RowLayout {
    order: Vec<usize>,
    inverse: Vec<usize>,
    permuted_shape: Vec<usize>,
    matrix_shape: [usize; 2],
}

impl RowLayout {
    fn lower(
        &self,
        provider: &'static dyn AccelProvider,
        input: &GpuTensorHandle,
        check: &dyn Fn() -> BuiltinResult<()>,
        function: &'static str,
    ) -> BuiltinResult<GpuTensorHandle> {
        check()?;
        let contiguous = reorder(provider, input, &self.order, function)?;
        check()?;
        let result = reshape(provider, &contiguous, &self.matrix_shape, function)?;
        check()?;
        Ok(result)
    }

    fn present(
        &self,
        provider: &'static dyn AccelProvider,
        input: &GpuTensorHandle,
        check: &dyn Fn() -> BuiltinResult<()>,
        function: &'static str,
    ) -> BuiltinResult<GpuTensorHandle> {
        let shaped = reshape(provider, input, &self.permuted_shape, function)?;
        check()?;
        let result = reorder(provider, &shaped, &self.inverse, function)?;
        check()?;
        Ok(result)
    }
}

/// Exact numerical stencil and normalized output returned by forward.
pub(in crate::builtins::deep_learning) struct ChannelSoftmaxRecord {
    rows: GpuTensorHandle,
    layout: RowLayout,
}

impl ChannelSoftmaxRecord {
    pub(super) async fn reverse(
        &self,
        provider: &'static dyn AccelProvider,
        seed: &GpuTensorHandle,
        check: &dyn Fn() -> BuiltinResult<()>,
    ) -> BuiltinResult<GpuTensorHandle> {
        const FUNCTION: &str = "dlgradient";
        let seed = self.layout.lower(provider, seed, check, FUNCTION)?;
        let gradient =
            super::mixed::softmax_rows_adjoint(provider, &self.rows, &seed, check).await?;
        self.layout.present(provider, &gradient, check, FUNCTION)
    }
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
