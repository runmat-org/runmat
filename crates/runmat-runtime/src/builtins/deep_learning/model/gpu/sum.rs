//! Native full-array reduction for a scalar resident tape loss.

use super::{
    layout::reshape,
    mixed::{
        admit_cancellation, ResidentExecution, ResidentStage, ResidentStageKind, ResidentTrace,
    },
    provider_failure,
};
use crate::builtins::{
    common::gpu_helpers::{self, GpuOutputAliasPolicy, UnaryGpuOutputContract},
    deep_learning::{deep_learning_error, unsupported_error},
};
use crate::{context::RuntimeContext, BuiltinResult};
use runmat_accelerate_api::{
    handle_is_logical, handle_precision, handle_storage, GpuTensorHandle, GpuTensorStorage,
};

const FUNCTION: &str = "sum";

pub(in crate::builtins::deep_learning) async fn all(
    input: &GpuTensorHandle,
    capture: bool,
    runtime: Option<&RuntimeContext>,
) -> BuiltinResult<ResidentExecution> {
    let invalid = || {
        deep_learning_error(
            FUNCTION,
            "sum: resident dlarray requires real single or double input",
        )
    };
    let precision = handle_precision(input).ok_or_else(invalid)?;
    if handle_storage(input) != GpuTensorStorage::Real || handle_is_logical(input) {
        return Err(invalid());
    }
    let elements = input
        .shape()
        .iter()
        .try_fold(1usize, |n, &extent| n.checked_mul(extent))
        .ok_or_else(|| deep_learning_error(FUNCTION, "sum: resident input extent overflows"))?;
    admit_cancellation(runtime, FUNCTION)?;
    let provider = gpu_helpers::require_resident_compute_owner(input, || {
        unsupported_error(
            FUNCTION,
            "sum: resident dlarray needs its original provider",
        )
    })?;
    if !provider.real_sum_native_dim_supported(precision) {
        return Err(unsupported_error(
            FUNCTION,
            "sum: the provider cannot reduce resident dlarray data in its native class",
        ));
    }
    let result: BuiltinResult<ResidentExecution> = async {
        let flattened = reshape(provider, input, &[elements, 1], FUNCTION)?;
        admit_cancellation(runtime, FUNCTION)?;
        let output = provider
            .reduce_real_sum_native_dim(&flattened, 0)
            .await
            .map_err(|error| provider_failure(FUNCTION, "resident full-array sum", error))?;
        if !gpu_helpers::unary_gpu_output_matches_shape(
            &output,
            &flattened,
            provider,
            &[1, 1],
            UnaryGpuOutputContract {
                storage: GpuTensorStorage::Real,
                precision: Some(precision),
                integer: None,
                logical: false,
                alias: if elements == 1 {
                    GpuOutputAliasPolicy::AllowInput
                } else {
                    GpuOutputAliasPolicy::RequireDistinctAllocation
                },
            },
        ) {
            return Err(gpu_helpers::reject_gpu_output(
                output,
                crate::build_runtime_error("sum: provider returned an invalid resident scalar")
                    .with_builtin(FUNCTION)
                    .with_identifier("RunMat:gpu:ProviderPayloadMismatch")
                    .build(),
            ));
        }
        admit_cancellation(runtime, FUNCTION)?;
        let output = gpu_helpers::propagate_owned_output_provenance(output, [input])?;
        let trace = capture.then(|| ResidentTrace {
            stages: vec![ResidentStage {
                kind: ResidentStageKind::SumAll,
                input: input.clone(),
                output: output.clone(),
            }],
            output: output.clone(),
        });
        Ok(ResidentExecution { output, trace })
    }
    .await;
    result.map_err(|mut error| {
        // A reshape may have materialized an input view before reduction.
        error.gpu_gather_retry = crate::GpuGatherRetry::Never;
        error
    })
}
