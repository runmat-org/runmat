//! Select one graph-root execution before polling it. Callable, builtin and
//! parallel-region forwarding frames do not remain active around each other.
use super::*;
use futures::future::Either;
use runmat_execution::ProgramCallable;
use runmat_execution_artifact::GraphInvocationRoots;
use runmat_value::ValueSequence;
use std::future::Future;

pub(super) fn invoke_selected_root<'a>(
    request: &'a GraphExecutionRequest,
    selected: &'a SelectedWorkerGraph,
    runtime: &'a runmat_runtime::context::RuntimeContext,
    values: RootedValues,
) -> impl Future<Output = Result<RootedValueSequence, ProgramExecutionResponse>> + 'a {
    match &request.roots {
        GraphInvocationRoots::Callable { target, .. } => Either::Left(Either::Left(callable(
            request, selected, runtime, values, *target,
        ))),
        GraphInvocationRoots::Builtin { name, .. } => Either::Left(Either::Right(Either::Left(
            builtin(request, selected, runtime, values, name),
        ))),
        GraphInvocationRoots::ParallelRegion { region, owner, .. } => {
            Either::Left(Either::Right(Either::Right(parallel_region(
                request, selected, runtime, values, *region, *owner,
            ))))
        }
        GraphInvocationRoots::ScriptWorkspace { .. } => Either::Right(std::future::ready(Err(
            failure("script workspace execution is not implemented by this worker"),
        ))),
    }
}

async fn callable(
    request: &GraphExecutionRequest,
    selected: &SelectedWorkerGraph,
    runtime: &runmat_runtime::context::RuntimeContext,
    values: RootedValues,
    target: GraphNodeRef,
) -> Result<RootedValueSequence, ProgramExecutionResponse> {
    let invocation = match callable_argument_layout(request.schema_version) {
        Some(CallableArgumentLayout::SuppliedOnly | CallableArgumentLayout::LegacyFlattened) => {
            // Captures and their transport schema retain the original owner.
            invoke_bound_root(request, selected, values, target).await
        }
        None => Err(runmat_runtime::runtime_error::semantic_error(
            "WorkerGraph",
            "graph callable argument schema is unsupported",
        )),
    };
    let result =
        invocation.map_err(|error| graph_runtime_failure_response(error, runtime, selected))?;
    // parfeval(fcn, 0, ...) and batch(fcn, 0, ...) run fcn at nargout 0 and
    // the future has no outputs. A function called at nargout 0 may still
    // produce its first output (the value a statement call binds to ans);
    // the Graph root owns the output request, as for builtin roots below.
    if request.requested_outputs == 0 {
        Ok(RootedValueSequence::empty())
    } else {
        Ok(result)
    }
}

async fn builtin(
    request: &GraphExecutionRequest,
    selected: &SelectedWorkerGraph,
    runtime: &runmat_runtime::context::RuntimeContext,
    values: RootedValues,
    name: &runmat_types::BuiltinId,
) -> Result<RootedValueSequence, ProgramExecutionResponse> {
    if !runmat_builtins::builtin_name_is_known(&name.0) {
        return Err(failure("graph builtin is absent from the worker catalog"));
    }
    let required = runmat_builtins::builtin_required_capabilities(&name.0);
    if !recipe_supports_capabilities(&request.recipe, &required) {
        return Err(failure(
            "graph recipe weakens builtin accelerator requirements",
        ));
    }
    let result = runmat_runtime::call_builtin_sequence_async_with_outputs_in_context(
        runtime,
        &name.0,
        values.values(),
        usize::from(request.requested_outputs),
    )
    .await
    .map_err(|error| graph_runtime_failure_response(error, runtime, selected))?;
    // Direct builtin dispatch retains its legacy presentation value (for
    // example disp's empty placeholder). The Graph root owns the semantic
    // output request, just as CallableDescriptor does for callable roots.
    // Execute first so effects and errors remain observable, then retain no
    // output values for an explicitly zero-output invocation.
    if request.requested_outputs == 0 {
        Ok(RootedValueSequence::empty())
    } else {
        Ok(result)
    }
}

async fn parallel_region(
    request: &GraphExecutionRequest,
    selected: &SelectedWorkerGraph,
    runtime: &runmat_runtime::context::RuntimeContext,
    values: RootedValues,
    region: runmat_types::ParallelRegionId,
    owner: Option<GraphNodeRef>,
) -> Result<RootedValueSequence, ProgramExecutionResponse> {
    let (unit, view, runtime, values) = match owner {
        Some(owner) => {
            let owned = region_owner(request, selected, values, owner).await?;
            (owned.unit, Some(owned.view), owned.runtime, owned.values)
        }
        None => (
            selected
                .units
                .first()
                .ok_or_else(|| failure("parallel graph has no primary selected unit"))?,
            None,
            runtime.clone(),
            values,
        ),
    };
    let owning_body;
    let bytecode = if unit
        .bytecode()
        .parfor_regions
        .iter()
        .any(|candidate| candidate.contract.id == region)
    {
        unit.bytecode()
    } else {
        // Regions in non-entrypoint bodies live on their function, as on the
        // client. Region ordinals are unique within this one unit.
        let registry = view.as_ref().unwrap_or_else(|| unit.registry());
        let body = unit
            .registry()
            .functions
            .values()
            .find(|body| {
                body.parfor_regions
                    .iter()
                    .any(|candidate| candidate.contract.id == region)
            })
            .ok_or_else(|| {
                failure("worker could not find the requested parallel region in its exact program")
            })?;
        owning_body = body.execution_bytecode(registry);
        &owning_body
    };
    let callable = ProgramCallable::parallel_region(region);
    let value = super::super::execute_parallel_region_values(
        &callable,
        &request.context,
        request.requested_outputs,
        &request.recipe,
        bytecode,
        &runtime,
        values,
    )
    .await
    .map_err(|error| match error {
        super::super::ParallelRegionError::Contract(response) => response,
        super::super::ParallelRegionError::Runtime(error) => {
            graph_runtime_failure_response(error, &runtime, selected)
        }
    })?;
    value.with_owned(|value| {
        let sequence = ValueSequence::single(value)
            .map_err(|error| failure(format!("parallel graph result is invalid: {error}")))?;
        RootedValueSequence::new(sequence).map_err(|error| {
            graph_runtime_failure_response(error.into_runtime_error(), &runtime, selected)
        })
    })
}

struct RegionOwner<'a> {
    unit: &'a crate::program_execution::unit_admission::RetainedExecutableUnit,
    view: crate::FunctionRegistry,
    runtime: runmat_runtime::context::RuntimeContext,
    values: RootedValues,
}

/// Resolve the selected body named by a region's owner root and drop that
/// root from the region's captures. The owner selects the unit, its runtime
/// and the definition view the region body runs under.
async fn region_owner<'a>(
    request: &GraphExecutionRequest,
    selected: &'a SelectedWorkerGraph,
    values: RootedValues,
    owner: GraphNodeRef,
) -> Result<RegionOwner<'a>, ProgramExecutionResponse> {
    let Some(runmat_execution::value::GraphNode::Callable(node)) =
        request.graph.nodes.get(owner.0 as usize)
    else {
        return Err(failure("parallel region owner is not a callable node"));
    };
    let runmat_execution::value::GraphCallableOwner::Bound(bound) = node.owner else {
        return Err(failure("parallel region owner has no admitted bound body"));
    };
    let unit = selected.unit(bound).map_err(failure)?;
    let binding = selected
        .bindings
        .get(&bound)
        .ok_or_else(|| failure("parallel region owner definition is absent"))?
        .clone();
    let view = unit
        .registry()
        .owned_view(runmat_hir::FunctionId(binding.function), &binding.authority)
        .ok_or_else(|| failure("parallel region owner definition graph is incomplete"))?;
    let runtime = selected.runtime_for_unit(bound.unit).map_err(failure)?;
    let values = values
        .with_owned_output_storage_async(|storage| async move {
            let mut owned = storage.try_into_owned().map_err(|_| {
                failure("parallel region captures require their original collection owner")
            })?;
            match owned.try_remove(0) {
                Some(Value::BoundFunctionHandle(handle))
                    if handle.function == binding.function
                        && handle.authority == binding.authority => {}
                _ => {
                    return Err(failure(
                        "parallel region owner differs from its selected bound body",
                    ))
                }
            }
            owned.try_into_storage().map_err(|_| {
                failure("parallel region captures could not republish their collection owner")
            })
        })
        .await?;
    let values = RootedValues::from_output_storage_in_context(values, &runtime)
        .map_err(|error| graph_runtime_failure_response(error, &runtime, selected))?;
    Ok(RegionOwner {
        unit,
        view,
        runtime,
        values,
    })
}
