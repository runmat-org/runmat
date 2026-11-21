//! Exact-device route for supported dense, real resident arrays.

use super::*;
use crate::context::RuntimeContext;
use runmat_accelerate_api::{
    same_provider_instance, AccelProvider, GpuTensorStorage, ProviderElementType,
    ProviderExecutionError, ProviderLayout, ProviderRealElementwiseOperation as Operation,
    ProviderRealElementwiseRecipe, ProviderRealElementwiseRequest, ProviderRepresentation,
    ProviderResidency, ProviderStorage,
};
use std::{future::Future, task::Poll};

struct MomentRecipes {
    mean: ProviderRealElementwiseRecipe,
    variance: Option<ProviderRealElementwiseRecipe>,
}

/// None means an unsupported, effect-free planning result. On completion or
/// error after either moment starts, this call never requests a host replay.
pub(super) async fn evaluate(
    runtime: Option<&RuntimeContext>,
    input: &GpuTensorHandle,
    count: usize,
    check: impl Fn() -> BuiltinResult<()>,
) -> BuiltinResult<Option<Value>> {
    let (provider, precision) = {
        let _selected = runtime.map(RuntimeContext::enter);
        let precision = runmat_accelerate_api::handle_precision(input).ok_or_else(invalid_real)?;
        if input.physical().storage() != GpuTensorStorage::Real
            || !gpu_helpers::gpu_class_metadata_matches(input, Some(precision), None, false)
        {
            return Err(invalid_real());
        }
        (compute_owner(input)?, precision)
    };
    let check = || {
        check()?;
        // A provider can decline during planning. The revalidation before
        // host fallback still belongs to the selected invocation, not the
        // assignment that happens to surround this future's caller.
        let _selected = runtime.map(RuntimeContext::enter);
        let selected = compute_owner(input)?;
        if !same_provider_instance(provider, selected) {
            return Err(terminal(normal_error(
                "tstat",
                "tstat: selected device owner changed",
            )));
        }
        Ok(())
    };
    let prepare = || -> BuiltinResult<Option<MomentRecipes>> {
        let _selected = runtime.map(RuntimeContext::enter);
        check()?;
        if runmat_accelerate_api::handle_is_transposed(input) {
            return Ok(None);
        }
        let shape = input
            .shape()
            .iter()
            .copied()
            .map(u64::try_from)
            .collect::<Result<_, _>>()
            .map_err(|_| invalid_real())?;
        let representation = ProviderRepresentation {
            element_type: match precision {
                ProviderPrecision::F32 => ProviderElementType::F32,
                ProviderPrecision::F64 => ProviderElementType::F64,
            },
            storage: ProviderStorage::DenseReal,
            layout: ProviderLayout::ColumnMajorContiguous,
            residency: ProviderResidency::Device,
            shape,
        };
        let plan = |operation| -> BuiltinResult<Option<ProviderRealElementwiseRecipe>> {
            let planned = ProviderRealElementwiseRecipe::plan(
                provider,
                ProviderRealElementwiseRequest {
                    operation,
                    source: representation.clone(),
                    source_buffer_bytes: input.physical().requested_bytes(),
                },
            )
            .map_err(provider_error)?;
            check()?;
            Ok(planned)
        };
        let Some(mean) = plan(Operation::StudentTMean)? else {
            return Ok(None);
        };
        let variance = if count == 2 {
            let Some(variance) = plan(Operation::StudentTVariance)? else {
                return Ok(None);
            };
            Some(variance)
        } else {
            None
        };
        Ok(Some(MomentRecipes { mean, variance }))
    };
    let Some(MomentRecipes { mean, variance }) = prepare()? else {
        check()?;
        return crate::context::provider_operation::unavailable_provider_route(runtime, provider);
    };
    let mean = execute(runtime, input, &mean, &[], &check).await?;
    let Some(variance) = variance else {
        let _selected = runtime.map(RuntimeContext::enter);
        return publish(mean, input).map(Some);
    };
    let variance = match execute(runtime, input, &variance, &[&mean], &check).await {
        Ok(variance) => variance,
        Err(error) => return Err(gpu_helpers::reject_gpu_output(mean, error)),
    };
    let _selected = runtime.map(RuntimeContext::enter);
    let mean = match publish(mean, input) {
        Ok(mean) => mean,
        Err(error) => return Err(gpu_helpers::reject_gpu_output(variance, error)),
    };
    let variance = match publish(variance, input) {
        Ok(variance) => variance,
        Err(error) => {
            let Value::GpuTensor(mean) = mean else {
                unreachable!("device publication does not move a moment to host");
            };
            return Err(gpu_helpers::reject_gpu_output(mean, error));
        }
    };
    Ok(Some(Value::output_list(vec![mean, variance])))
}

async fn execute(
    runtime: Option<&RuntimeContext>,
    input: &GpuTensorHandle,
    plan: &ProviderRealElementwiseRecipe,
    borrowed: &[&GpuTensorHandle],
    check: impl Fn() -> BuiltinResult<()>,
) -> BuiltinResult<GpuTensorHandle> {
    let mut operation = std::pin::pin!(plan.execute_protected(input, borrowed));
    std::future::poll_fn(|cx| {
        let _selected = runtime.map(RuntimeContext::enter);
        if let Err(error) = check() {
            return Poll::Ready(Err(error));
        }
        operation.as_mut().poll(cx).map(|result| {
            let output = result.map_err(provider_error)?.output;
            match check() {
                Ok(()) => Ok(output),
                Err(error) => Err(gpu_helpers::reject_gpu_output(output, error)),
            }
        })
    })
    .await
}

fn compute_owner(input: &GpuTensorHandle) -> BuiltinResult<&'static dyn AccelProvider> {
    let provider = gpu_helpers::require_resident_compute_owner(input, || {
        normal_error(
            "tstat",
            "tstat: no acceleration provider owns the selected input",
        )
    })
    .map_err(terminal)?;
    crate::context::provider_operation::require_unbounded_provider_recipe(provider, "tstat")?;
    Ok(provider)
}

fn publish(output: GpuTensorHandle, input: &GpuTensorHandle) -> BuiltinResult<Value> {
    let output =
        gpu_helpers::propagate_owned_output_provenance(output, [input]).map_err(terminal)?;
    gpu_helpers::resident_gpu_value(output).map_err(terminal)
}

fn invalid_real() -> RuntimeError {
    terminal(normal_error(
        "tstat",
        "tstat: nu must be real single or double",
    ))
}

fn provider_error(error: ProviderExecutionError) -> RuntimeError {
    terminal(crate::runtime_error::with_provider_execution_source(
        normal_error("tstat", "tstat: resident moment operation failed"),
        error,
    ))
}

fn terminal(mut error: RuntimeError) -> RuntimeError {
    error.gpu_gather_retry = crate::GpuGatherRetry::Never;
    error
}
