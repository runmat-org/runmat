//! Selected invocation for the staged Portfolio value. Default registration
//! does not install these bindings or declare this class.

use super::{
    allocation, asset_names, bounds, box_budget, construct, costs, evaluation, frontier, invalid,
    moments, BuiltinResult, FunctionArgumentView, RootedValue, RuntimeContext, Work,
};
use crate::builtin::{
    admitted_builtin_future_with, continuation_layout_for, rejected_builtin_future,
    BuiltinContinuationInput, RuntimeBuiltinBinding, RuntimeBuiltinFuture,
    RuntimeBuiltinImplementation, RuntimeBuiltinInvocation,
};
use crate::context::host_allocation::{HostAllocationError, HostAllocationPlan};
use crate::execution::RootedValueSequence;
use runmat_builtins::{BuiltinBindingIdentity, PortfolioCall};
use runmat_value::{OutputListInitializationError, OutputListStorage, ValueSequence};

pub(super) fn staged_binding(call: PortfolioCall) -> RuntimeBuiltinBinding {
    let implementation: RuntimeBuiltinImplementation = match call {
        PortfolioCall::Constructor => |input| invoke(input, PortfolioCall::Constructor),
        PortfolioCall::GetBudget => |input| invoke(input, PortfolioCall::GetBudget),
        PortfolioCall::GetAssetMoments => |input| invoke(input, PortfolioCall::GetAssetMoments),
        PortfolioCall::GetBounds => |input| invoke(input, PortfolioCall::GetBounds),
        PortfolioCall::SetBounds => |input| invoke(input, PortfolioCall::SetBounds),
        PortfolioCall::SetDefaultConstraints => {
            |input| invoke(input, PortfolioCall::SetDefaultConstraints)
        }
        PortfolioCall::SetAssetList => |input| invoke(input, PortfolioCall::SetAssetList),
        PortfolioCall::SetInitPort => |input| invoke(input, PortfolioCall::SetInitPort),
        PortfolioCall::SetCosts => |input| invoke(input, PortfolioCall::SetCosts),
        PortfolioCall::GetCosts => |input| invoke(input, PortfolioCall::GetCosts),
        PortfolioCall::EstimatePortRisk => |input| invoke(input, PortfolioCall::EstimatePortRisk),
        PortfolioCall::EstimatePortReturn => {
            |input| invoke(input, PortfolioCall::EstimatePortReturn)
        }
        PortfolioCall::EstimatePortMoments => {
            |input| invoke(input, PortfolioCall::EstimatePortMoments)
        }
        PortfolioCall::EstimateFrontierLimits => {
            |input| invoke(input, PortfolioCall::EstimateFrontierLimits)
        }
        PortfolioCall::EstimateFrontier => |input| invoke(input, PortfolioCall::EstimateFrontier),
        PortfolioCall::EstimateFrontierByReturn => {
            |input| invoke(input, PortfolioCall::EstimateFrontierByReturn)
        }
        PortfolioCall::EstimateFrontierByRisk => {
            |input| invoke(input, PortfolioCall::EstimateFrontierByRisk)
        }
    };
    RuntimeBuiltinBinding::new(
        BuiltinBindingIdentity {
            builtin: call.identity(),
            variant: "default",
        },
        implementation,
    )
    .with_continuation_layout(if is_frontier(call) {
        frontier_layout
    } else {
        layout
    })
}

fn is_frontier(call: PortfolioCall) -> bool {
    matches!(
        call,
        PortfolioCall::EstimateFrontierLimits
            | PortfolioCall::EstimateFrontier
            | PortfolioCall::EstimateFrontierByReturn
            | PortfolioCall::EstimateFrontierByRisk
    )
}

fn frontier_layout() -> Result<u64, HostAllocationError> {
    // Keep the larger solver future out of finite constructor and
    // measurement continuation accounting.
    continuation_layout_for(|input| execute_frontier(input, PortfolioCall::EstimateFrontierLimits))
}

fn layout() -> Result<u64, HostAllocationError> {
    // The call identity is inline data in the same async state type.
    continuation_layout_for(|input| execute(input, PortfolioCall::Constructor))
}

fn invoke(invocation: RuntimeBuiltinInvocation<'_>, call: PortfolioCall) -> RuntimeBuiltinFuture {
    let name = call.identity().name;
    if let Err(error) = crate::output_count::validate_bounded_count(
        call.descriptor(),
        call.output_error(),
        name,
        invocation.requested_outputs,
    ) {
        return rejected_builtin_future(error);
    }
    let input = match invocation.into_continuation_input() {
        Ok(input) => input,
        Err(error) => return rejected_builtin_future(error),
    };
    if is_frontier(call) {
        admitted_builtin_future_with(input.context.clone(), name, move |_| {
            execute_frontier(input, call)
        })
    } else {
        admitted_builtin_future_with(input.context.clone(), name, move |_| execute(input, call))
    }
}

fn selected_runtime(
    input: &BuiltinContinuationInput,
    call: PortfolioCall,
) -> BuiltinResult<&RuntimeContext> {
    let runtime = input.context.as_ref().ok_or_else(|| {
        crate::build_runtime_error("Portfolio requires a selected Runtime session")
            .with_builtin(call.identity().name)
            .with_identifier("RunMat:Portfolio:RuntimeContextUnavailable")
            .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
            .build()
    })?;
    #[cfg(feature = "portfolio-qualification")]
    if !super::qualification::PortfolioQualification::active(runtime) {
        return Err(crate::runtime_error::semantic_error(
            "RunMat:Portfolio:QualificationScope",
            "staged Portfolio requires the originally admitted local invocation",
        ));
    }
    Ok(runtime)
}

async fn execute(
    input: BuiltinContinuationInput,
    call: PortfolioCall,
) -> BuiltinResult<RootedValueSequence> {
    let runtime = selected_runtime(&input, call)?;
    let requested = input.requested_outputs.unwrap_or(1);
    let args = input.args.view();
    let value = match call {
        PortfolioCall::Constructor => construct(runtime, args).await?,
        PortfolioCall::SetBounds => bounds::set_bounds(runtime, args).await?,
        PortfolioCall::SetDefaultConstraints => {
            box_budget::set_default_constraints(runtime, args).await?
        }
        PortfolioCall::SetAssetList => asset_names::set_asset_list(runtime, args).await?,
        PortfolioCall::SetInitPort => costs::set_init_port(runtime, args).await?,
        PortfolioCall::SetCosts => costs::set(runtime, args).await?,
        PortfolioCall::EstimatePortRisk
        | PortfolioCall::EstimatePortReturn
        | PortfolioCall::EstimatePortMoments => {
            let method = match call {
                PortfolioCall::EstimatePortRisk => evaluation::Measure::Risk,
                PortfolioCall::EstimatePortReturn => evaluation::Measure::Return,
                PortfolioCall::EstimatePortMoments => evaluation::Measure::Moments,
                _ => unreachable!("selected Portfolio measurement"),
            };
            let outputs = evaluation::evaluate(runtime, args, method, requested.max(1)).await?;
            return publish_prefix(runtime, call, outputs, requested);
        }
        PortfolioCall::GetBudget
        | PortfolioCall::GetAssetMoments
        | PortfolioCall::GetBounds
        | PortfolioCall::GetCosts => {
            let outputs = match call {
                PortfolioCall::GetBudget => box_budget::get_budget(runtime, args, requested.max(1)),
                PortfolioCall::GetAssetMoments => moments::get(runtime, args, requested.max(1)),
                PortfolioCall::GetBounds => box_budget::get_bounds(runtime, args, requested.max(1)),
                PortfolioCall::GetCosts => costs::get(runtime, args, requested.max(1)),
                _ => unreachable!("selected bound/moment getter"),
            }?;
            return publish_prefix(runtime, call, outputs, requested);
        }
        PortfolioCall::EstimateFrontierLimits
        | PortfolioCall::EstimateFrontier
        | PortfolioCall::EstimateFrontierByReturn
        | PortfolioCall::EstimateFrontierByRisk => unreachable!("frontier has a separate layout"),
    };
    if requested == 0 {
        Ok(RootedValueSequence::empty())
    } else {
        value.try_into_sequence()
    }
}

async fn execute_frontier(
    input: BuiltinContinuationInput,
    call: PortfolioCall,
) -> BuiltinResult<RootedValueSequence> {
    let runtime = selected_runtime(&input, call)?;
    let requested = input.requested_outputs.unwrap_or(1);
    let outputs = invoke_frontier(runtime, call, input.args.view(), requested.max(1)).await?;
    publish_prefix(runtime, call, outputs, requested)
}

async fn invoke_frontier(
    runtime: &RuntimeContext,
    call: PortfolioCall,
    args: FunctionArgumentView<'_>,
    count: usize,
) -> BuiltinResult<[Option<RootedValue>; 3]> {
    if call == PortfolioCall::EstimateFrontierByRisk {
        return frontier::estimate_by_risk(runtime, args, count).await;
    }
    let Some((model, rest)) = args.split_first() else {
        return Err(invalid("a Portfolio receiver is required"));
    };
    match (call, rest.len()) {
        (PortfolioCall::EstimateFrontierLimits, 0..=1) => {
            frontier::estimate(runtime, model, rest.first(), count).await
        }
        (PortfolioCall::EstimateFrontier, 0..=1) => {
            frontier::estimate_frontier(runtime, model, rest.first(), count).await
        }
        (PortfolioCall::EstimateFrontierByReturn, 1) => {
            frontier::estimate_by_return(runtime, model, &rest[0], count).await
        }
        (PortfolioCall::EstimateFrontierLimits, _) => {
            Err(invalid("estimateFrontierLimits expects an optional Choice"))
        }
        (PortfolioCall::EstimateFrontier, _) => {
            Err(invalid("estimateFrontier expects an optional NumPorts"))
        }
        (PortfolioCall::EstimateFrontierByReturn, _) => {
            Err(invalid("estimateFrontierByReturn expects a TargetReturn"))
        }
        _ => unreachable!("selected Portfolio frontier"),
    }
}

fn publish_prefix<const N: usize>(
    runtime: &RuntimeContext,
    call: PortfolioCall,
    mut outputs: [Option<RootedValue>; N],
    requested: usize,
) -> BuiltinResult<RootedValueSequence> {
    if requested == 0 {
        return Ok(RootedValueSequence::empty());
    }
    if outputs
        .get(..requested)
        .is_none_or(|prefix| prefix.iter().any(Option::is_none))
    {
        return Err(crate::runtime_error::semantic_error(
            "RunMat:Portfolio:IncompleteResults",
            "the selected Portfolio operation did not produce its requested result prefix",
        ));
    }
    if requested == 1 {
        return outputs[0]
            .take()
            .expect("verified Portfolio single output")
            .try_into_sequence();
    }
    let outputs = &outputs[..requested];
    let value = |index: usize| {
        outputs[index]
            .as_ref()
            .expect("verified Portfolio output prefix")
            .value()
            .clone()
    };
    let work = Work::capture_for(runtime, call.identity().name)?;
    work.check()?;
    let admit = |error| allocation(runtime, error);
    let bytes =
        OutputListStorage::requested_bytes(requested).map_err(|source| admit(source.into()))?;
    let bytes = u64::try_from(bytes).map_err(|_| admit(HostAllocationError::Overflow))?;
    let retained = HostAllocationPlan::retained_exact_output_bytes(bytes, 1).map_err(admit)?;
    let plan = HostAllocationPlan::new(0, retained).map_err(admit)?;
    let receipt = work.captured.admit(runtime, plan).map_err(admit)?;
    let storage = if let Some(receipt) = receipt {
        let permit = receipt.output_permit(runtime).map_err(admit)?;
        OutputListStorage::try_initialize(requested, &permit, |index| {
            Ok::<_, std::convert::Infallible>(value(index))
        })
        .map_err(|error| match error {
            OutputListInitializationError::Allocation(source) => admit(source.into()),
            OutputListInitializationError::Element(never) => match never {},
        })?
    } else {
        OutputListStorage::unbounded((0..requested).map(value).collect())
    };
    work.check()?;
    let sequence = ValueSequence::from_output_storage(storage)
        .map_err(crate::sequence::sequence_error_to_runtime)?;
    let result = RootedValueSequence::in_context(sequence, runtime)?;
    work.check()?;
    Ok(result)
}
