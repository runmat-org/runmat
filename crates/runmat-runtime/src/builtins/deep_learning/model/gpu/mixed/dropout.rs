//! Resident dropout stage and exact GPU child-stream preload.

use super::super::stage_failure::StageExecutionFailure;
use super::{admit_cancellation, GpuCapabilityReason, GpuTensorHandle};
use crate::builtins::{
    common::{
        gpu_helpers::{self, GpuOutputAliasPolicy, UnaryGpuOutputContract},
        random::{
            gpu,
            gpu_execution::{self, PreparedExplicitRandom, PreparedRandomFailure},
        },
    },
    deep_learning::{deep_learning_error, unsupported_error},
};
use crate::{context::RuntimeContext, BuiltinResult};
use runmat_accelerate_api::{
    random::{GpuRandomDistribution, GpuRandomRequest},
    AccelProvider, GpuTensorStorage, ProviderPrecision, ResidentMaskCapability, ResidentMaskPlan,
    ResidentMaskResources,
};
use std::collections::VecDeque;

pub(super) struct DeviceMaskPlan {
    classify: ResidentMaskPlan,
    scale: ResidentMaskPlan,
}

impl DeviceMaskPlan {
    pub(super) fn new(
        shape: &[usize],
        precision: ProviderPrecision,
        storage: GpuTensorStorage,
        probability: f64,
        function: &'static str,
    ) -> BuiltinResult<Self> {
        Ok(Self {
            classify: ResidentMaskPlan::uniform_keep(shape, precision, probability)
                .map_err(|source| deep_learning_error(function, source.to_string()))?,
            scale: ResidentMaskPlan::positive_scale(
                shape,
                precision,
                storage,
                1.0 / (1.0 - probability),
            )
            .map_err(|source| deep_learning_error(function, source.to_string()))?,
        })
    }

    pub(super) fn resources(
        &self,
        provider: &dyn AccelProvider,
    ) -> Result<[ResidentMaskResources; 2], GpuCapabilityReason> {
        Ok([
            quote(provider, &self.classify)?,
            quote(provider, &self.scale)?,
        ])
    }

    pub(super) async fn forward(
        self,
        provider: &'static dyn AccelProvider,
        input: &GpuTensorHandle,
        pending: DeviceMaskInvocation<'_>,
        runtime: Option<&RuntimeContext>,
        function: &'static str,
    ) -> Result<(GpuTensorHandle, DeviceMaskRecord), StageExecutionFailure> {
        check_stage_cancellation(runtime, function)?;
        let [mask_resources, scale_resources] = pending.resources;
        let draws = match pending.random.execute_classified() {
            Ok(draws) => draws,
            Err(PreparedRandomFailure::Cancelled(error)) => {
                return Err(StageExecutionFailure::Abandoned(terminal(error)));
            }
            Err(PreparedRandomFailure::Operational { error, .. }) => {
                return Err(terminal(error).into())
            }
        };
        check_stage_cancellation(runtime, function)?;
        let mask = after_mask(
            execute(
                provider,
                &self.classify,
                mask_resources,
                &draws,
                None,
                function,
            )
            .await,
            runtime,
            function,
        )?;
        let output = after_mask(
            execute(
                provider,
                &self.scale,
                scale_resources,
                input,
                Some(&mask),
                function,
            )
            .await,
            runtime,
            function,
        )?;
        Ok((
            output,
            DeviceMaskRecord {
                keep: mask,
                scale: self.scale,
                scale_resources,
            },
        ))
    }
}

fn check_stage_cancellation(
    runtime: Option<&RuntimeContext>,
    function: &'static str,
) -> Result<(), StageExecutionFailure> {
    admit_cancellation(runtime, function)
        .map_err(|error| StageExecutionFailure::Abandoned(terminal(error)))
}

fn after_mask<T>(
    result: BuiltinResult<T>,
    runtime: Option<&RuntimeContext>,
    function: &'static str,
) -> Result<T, StageExecutionFailure> {
    // Preserve a provider failure even when its completion also made a
    // cancellation visible. Only check the token after successful work.
    let output = result.map_err(terminal)?;
    check_stage_cancellation(runtime, function)?;
    Ok(output)
}

pub(super) struct DeviceMaskInvocation<'a> {
    random: PreparedExplicitRandom<'a>,
    resources: [ResidentMaskResources; 2],
}

pub(in crate::builtins::deep_learning) struct DeviceMaskRecord {
    keep: GpuTensorHandle,
    scale: ResidentMaskPlan,
    scale_resources: ResidentMaskResources,
}

impl DeviceMaskRecord {
    pub(super) async fn reverse(
        &self,
        provider: &'static dyn AccelProvider,
        gradient: &GpuTensorHandle,
        check: &dyn Fn() -> BuiltinResult<()>,
    ) -> BuiltinResult<GpuTensorHandle> {
        check()?;
        let output = execute(
            provider,
            &self.scale,
            self.scale_resources,
            gradient,
            Some(&self.keep),
            "dlgradient",
        )
        .await
        .map_err(terminal)?;
        check()?;
        Ok(output)
    }
}

fn quote(
    provider: &dyn AccelProvider,
    plan: &ResidentMaskPlan,
) -> Result<ResidentMaskResources, GpuCapabilityReason> {
    match provider.resident_mask_capability(plan) {
        ResidentMaskCapability::Ready(resources) => Ok(resources),
        ResidentMaskCapability::UnsupportedOperation => Err(GpuCapabilityReason::ProviderOperation),
        ResidentMaskCapability::ResourceLimit => Err(GpuCapabilityReason::ResourceLimit),
    }
}

async fn execute(
    provider: &'static dyn AccelProvider,
    plan: &ResidentMaskPlan,
    resources: ResidentMaskResources,
    input: &GpuTensorHandle,
    keep: Option<&GpuTensorHandle>,
    function: &'static str,
) -> BuiltinResult<GpuTensorHandle> {
    let live =
        quote(provider, plan).map_err(|reason| super::capability_changed(function, reason))?;
    if live != resources {
        return Err(super::capability_changed(
            function,
            GpuCapabilityReason::ResourceLimit,
        ));
    }
    let output = provider
        .resident_mask(plan, input, keep)
        .await
        .map_err(|error| super::provider_failure(function, "resident dropout mask", error))?;
    if !gpu_helpers::unary_gpu_output_matches_shape(
        &output,
        input,
        provider,
        plan.shape(),
        UnaryGpuOutputContract {
            storage: plan.storage(),
            precision: Some(plan.precision()),
            integer: None,
            logical: plan.logical_output(),
            alias: GpuOutputAliasPolicy::RequireDistinctAllocation,
        },
    ) || output.physical().requested_bytes() != resources.output_buffer_bytes
        || keep.is_some_and(|mask| output.shares_allocation_with(mask))
    {
        return Err(gpu_helpers::reject_gpu_output(
            output,
            deep_learning_error(
                function,
                "resident mask output differs from its admitted representation",
            ),
        ));
    }
    gpu_helpers::propagate_owned_output_provenance(output, [input])
}

/// Finish every range/resource admission before the sole stream commitment.
/// The returned receipts borrow the original immutable shape; all admitted
/// stages have that exact shape. They do not borrow the mutable executor.
pub(super) fn preload<'a>(
    provider: &'static dyn AccelProvider,
    stages: &[super::plan::Stage],
    input: &'a GpuTensorHandle,
    runtime: Option<&'a RuntimeContext>,
    function: &'static str,
) -> Result<VecDeque<DeviceMaskInvocation<'a>>, StageExecutionFailure> {
    let mut stages = stages
        .iter()
        .filter_map(|stage| match stage {
            super::plan::Stage::Dropout(plan) => Some(plan),
            _ => None,
        })
        .peekable();
    if stages.peek().is_none() {
        return Ok(VecDeque::new());
    }
    let resource = provider.placement_resources();
    resource
        .validate_typed()
        .map_err(|error| deep_learning_error(function, error.to_string()))?;
    let managed = crate::context::host_allocation::HostAllocationReceipt::capture_owner(runtime)
        .map_err(|error| {
            deep_learning_error(
                function,
                format!("{function}: dropout host admission: {error}"),
            )
        })?;
    if resource.device_id != provider.device_id() || resource.lost {
        return Err(
            deep_learning_error(function, "resident dropout provider is unavailable").into(),
        );
    }
    if managed.is_some()
        || resource.capacity_bytes.is_some()
        || resource.scratch_available_bytes.is_some()
        || resource.queue_limit.is_some()
    {
        return Err(unsupported_error(function,
            "resident dropout needs an unbounded allocation owner until the complete operation has managed mask and queue receipts").into());
    }
    let _entry = runtime.map(RuntimeContext::enter);
    let snapshot = gpu::snapshot()?;
    let mut first = 0usize;
    let mut bytes = 0u64;
    let mut queue = 0u32;
    let overflow = || deep_learning_error(function, "resident dropout route extent overflows");
    let mut prepared = VecDeque::new();
    for plan in stages {
        let [classify, scale] = plan
            .resources(provider)
            .map_err(|reason| super::capability_changed(function, reason))?;
        let elements = plan.classify.elements();
        let reservation = snapshot
            .proposed_subrange(first, elements)
            .ok_or_else(overflow)?;
        first = first.checked_add(elements).ok_or_else(overflow)?;
        let request = GpuRandomRequest {
            shape: input.shape(),
            precision: plan.classify.precision(),
            storage: GpuTensorStorage::Real,
            distribution: GpuRandomDistribution::Uniform,
            reservation,
        };
        let draw = gpu_execution::prepare_explicit_random(
            runtime,
            function,
            provider,
            request,
            Some(input),
        )?;
        let random = draw.physical();
        bytes = random
            .requested_incremental_peak_bytes()
            .and_then(|random_bytes| {
                bytes
                    .checked_add(random_bytes)?
                    .checked_add(classify.output_buffer_bytes)?
                    .checked_add(classify.uniform_buffer_bytes)?
                    .checked_add(scale.output_buffer_bytes)?
                    .checked_add(scale.uniform_buffer_bytes)
            })
            .ok_or_else(overflow)?;
        queue = queue
            .checked_add(random.queue_submissions)
            .and_then(|count| count.checked_add(classify.queue_submissions))
            .and_then(|count| count.checked_add(scale.queue_submissions))
            .ok_or_else(overflow)?;
        prepared.push_back(DeviceMaskInvocation {
            random: draw,
            resources: [classify, scale],
        });
    }
    check_stage_cancellation(runtime, function)?;
    gpu::reserve_if_snapshot(snapshot, first, function)?;
    Ok(prepared)
}

pub(super) fn terminal(mut error: crate::RuntimeError) -> crate::RuntimeError {
    error.gpu_gather_retry = crate::GpuGatherRetry::Never;
    error
}

#[cfg(test)]
mod tests {
    use super::*;
    use runmat_execution::{cancellation::CancellationSource, CancellationReason};
    use std::rc::Rc;

    #[test]
    fn dropout_success_observes_cancellation_but_concurrent_failure_stays_operational() {
        let source = CancellationSource::new();
        let runtime = RuntimeContext::with_cancellation(
            Rc::new(crate::execution::RuntimeExecutionService::new()),
            source.token(),
        );
        assert!(after_mask(Ok(()), Some(&runtime), "forward").is_ok());
        source.cancel(CancellationReason::User);
        let abandoned = after_mask(Ok(()), Some(&runtime), "forward");
        assert!(matches!(
            abandoned,
            Err(StageExecutionFailure::Abandoned(error))
                if error.gpu_gather_retry == crate::GpuGatherRetry::Never
        ));
        let failure = after_mask::<()>(
            Err(deep_learning_error("forward", "mask provider failed")),
            Some(&runtime),
            "forward",
        );
        assert!(matches!(
            failure,
            Err(StageExecutionFailure::Operational(error))
                if error.message() == "mask provider failed"
        ));
    }
}
