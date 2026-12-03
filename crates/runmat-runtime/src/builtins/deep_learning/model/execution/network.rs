//! One admitted execution route for public network callers.
//!
//! Whole-network geometry, option, parameter, state, and input admission is
//! complete before provider access or host materialization. Callers adapt
//! wrappers, requested outputs, and public compatibility policy separately.

use runmat_value::{Tensor, Value};

use super::{layout, placement, request::*};
use crate::builtins::deep_learning::model::{
    admission::{forward_data, resident_input_handle},
    execution::host::network::HostValue,
    gpu::{self, evaluate_network_gpu},
    plan::host::HostNetworkPlan,
};
use crate::builtins::deep_learning::{autodiff, deep_learning_error, unsupported_error};
use crate::BuiltinResult;

#[cfg(test)]
pub(in crate::builtins::deep_learning) async fn execute_network(
    request: NetworkExecutionRequest<'_>,
) -> BuiltinResult<NetworkExecutionOutcome> {
    execute_network_with_ports(request, &[]).await
}

pub(in crate::builtins::deep_learning) async fn execute_network_with_ports(
    request: NetworkExecutionRequest<'_>,
    hidden_inputs: &[(usize, &Value)],
) -> BuiltinResult<NetworkExecutionOutcome> {
    let function = request.caller.function();
    let plan =
        HostNetworkPlan::admit_with_ports(request.network, request.input, hidden_inputs, function)?;
    let output_layout = request.output_layout.resolve(
        plan.input_axes().shape().len(),
        plan.output_axes().shape().len(),
    );
    let output_axes = layout::target_axes(plan.output_axes(), output_layout, function)?;
    let sink_layout = (request.output_layout, plan.input_axes().shape().len());
    if request.caller == NetworkCaller::Forward
        && (crate::builtins::common::validation::value_has_native_integer_class(forward_data(
            request.input,
        )) || plan.has_integer_parameter())
    {
        crate::compatibility::ensure_builtin_extension_enabled(
            &runmat_builtins::FORWARD_INTEGER_EXTENSION,
            function,
        )?;
    }
    if let Some(runtime) = request.runtime.filter(|runtime| runtime.is_cancelled()) {
        return Err(crate::runtime_error::build_runtime_error(format!(
            "{function}: execution was cancelled"
        ))
        .with_identifier(format!("{}:Cancelled", runtime.error_namespace()))
        .build());
    }
    let active_tape = autodiff::tape_is_active();
    if active_tape {
        plan.require_adjoint()?;
    }
    if plan.is_host_dag() {
        let result =
            execute_prepared_host(plan, request.input, active_tape, request.runtime).await?;
        return present_host_result(
            result,
            output_axes,
            sink_layout,
            request.runtime,
            None,
            function,
        );
    }
    if hidden_inputs
        .iter()
        .any(|(_, value)| resident_input_handle(value).is_some())
    {
        return Err(unsupported_error(
            function,
            format!("{function}: resident explicit GRU hidden inputs are not supported"),
        ));
    }
    gpu::preflight_network_compute_owners(&plan, resident_input_handle(request.input), function)?;
    let resident = resident_input_handle(request.input);
    if plan.has_image_normalization()
        && resident.is_some_and(runmat_accelerate_api::handle_is_explicit)
    {
        return Err(unsupported_error(
            function,
            format!("{function}: image normalization does not support explicit gpuArray input"),
        ));
    }
    if let Some(handle) = resident.filter(|_| !plan.has_image_normalization()) {
        let resident_tape_admission = if active_tape {
            Some(autodiff::admit_resident_tape_parents(
                request.network,
                request.input,
                handle,
                function,
            )?)
        } else {
            None
        };
        if let Some(mixed) = gpu::mixed::forward_with_trace(
            request.network,
            &plan,
            &output_axes,
            active_tape,
            request.runtime,
            function,
        )
        .await?
        {
            match mixed {
                Ok(execution) => {
                    let trace = match (execution.trace, resident_tape_admission) {
                        (Some(trace), Some(admission)) => {
                            Some(NetworkTrace::Resident { trace, admission })
                        }
                        (None, None) => None,
                        _ => {
                            return Err(deep_learning_error(
                                function,
                                "resident execution did not preserve its admitted tape",
                            ));
                        }
                    };
                    return Ok(NetworkExecutionOutcome {
                        sinks: Vec::new(),
                        data: crate::builtins::common::gpu_helpers::resident_gpu_value(
                            execution.output,
                        )?,
                        output_axes,
                        state_updates: Vec::new(),
                        trace,
                        runtime: request.runtime.cloned(),
                        placement: None,
                    });
                }
                Err(reason) if active_tape => {
                    return Err(unsupported_error(
                        function,
                        format!("{function}: resident network adjoint is unavailable: {reason}"),
                    ));
                }
                Err(reason) if runmat_accelerate_api::handle_is_explicit(handle) => {
                    return Err(unsupported_error(
                        function,
                        format!("{function}: {reason} for an explicit gpuArray input"),
                    ));
                }
                Err(_) => {}
            }
        }
        if active_tape {
            return Err(unsupported_error(
                function,
                format!("{function}: resident network adjoint is unavailable for this route"),
            ));
        }
        if let Some(normalization) = plan
            .standalone_normalization()
            .map_err(|error| deep_learning_error(function, format!("{function}: {error}")))?
        {
            let check = || gpu::mixed::admit_cancellation(request.runtime, function);
            match gpu::normalize_network_gpu(
                request.network,
                handle,
                &normalization,
                &output_axes,
                &check,
                function,
            )
            .await
            .map_err(gpu::stage_failure::StageExecutionFailure::into_error)?
            {
                Ok(output) => {
                    return Ok(NetworkExecutionOutcome {
                        sinks: Vec::new(),
                        data: crate::builtins::common::gpu_helpers::resident_gpu_value(output)?,
                        output_axes,
                        state_updates: Vec::new(),
                        trace: None,
                        runtime: request.runtime.cloned(),
                        placement: None,
                    })
                }
                Err(reason) if runmat_accelerate_api::handle_is_explicit(handle) => {
                    return Err(unsupported_error(
                        function,
                        format!("{function}: {reason} for an explicit gpuArray input"),
                    ));
                }
                Err(_) => {}
            }
        }
        let layers = super::super::layer_collection::stored_layers(request.network, function)?;
        let route = gpu::admit_gpu_forward(
            layers,
            handle,
            plan.input_axes(),
            plan.output_axes(),
            &output_axes,
            function,
        )?;
        if let gpu::GpuForwardAdmission::Ready(layout) = &route {
            if let Some(output) = evaluate_network_gpu(
                request.network,
                handle,
                *layout,
                output_layout,
                plan.input_axes(),
                plan.output_axes(),
                &output_axes,
                request.runtime,
                function,
            )
            .await?
            {
                if output.shape() != output_axes.shape() {
                    return Err(crate::builtins::common::gpu_helpers::reject_gpu_output(
                        output,
                        crate::build_runtime_error(format!(
                            "{function}: provider output shape differs from admitted output axes"
                        ))
                        .with_identifier("RunMat:gpu:ProviderPayloadMismatch")
                        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
                        .build(),
                    ));
                }
                return Ok(NetworkExecutionOutcome {
                    sinks: Vec::new(),
                    data: crate::builtins::common::gpu_helpers::resident_gpu_value(output)?,
                    output_axes,
                    state_updates: Vec::new(),
                    trace: None,
                    runtime: request.runtime.cloned(),
                    placement: None,
                });
            }
        }
        if runmat_accelerate_api::handle_is_explicit(handle) {
            let detail = match route {
                gpu::GpuForwardAdmission::UnsupportedCapability(reason) => reason,
                gpu::GpuForwardAdmission::Ready(_) => gpu::GpuCapabilityReason::ProviderOperation,
            };
            return Err(unsupported_error(
                function,
                format!("{function}: {detail} for an explicit gpuArray input"),
            ));
        }
    }

    // A host-origin provider route is eligible only after the same semantic
    // admission as the CPU route. The shared placement service selects one
    // executable route; this call never runs either route as a timing probe.
    let selected = placement::select(&request, &plan, &output_axes, active_tape)?;
    let pending = match selected {
        Some(placement::SelectedNetworkRoute::Provider {
            route,
            mut observation,
            present_resident,
        }) => {
            let route_device = route.provider().device_id();
            let output = match gpu::execute_host_route_selected(route, request.runtime).await {
                Ok(output) => output,
                Err(failure) => {
                    if failure.is_operational() {
                        if let Some(observation) = observation.take() {
                            observation.operational_failure();
                        }
                    }
                    return Err(failure.into_error());
                }
            };
            let expected_element = match plan.execution_precision() {
                runmat_value::NumericDType::F32 => runmat_accelerate_api::NumericElementType::F32,
                runmat_value::NumericDType::F64 => runmat_accelerate_api::NumericElementType::F64,
                _ => {
                    return Err(deep_learning_error(
                        function,
                        "admitted network has no provider floating output class",
                    ));
                }
            };
            if output.shape() != output_axes.shape()
                || output.physical().element_type() != expected_element
                || output.physical().storage() != runmat_accelerate_api::GpuTensorStorage::Real
                || output.device_id() != route_device
            {
                if let Some(observation) = observation.take() {
                    observation.operational_failure();
                }
                return Err(crate::builtins::common::gpu_helpers::reject_gpu_output(
                    output,
                    crate::build_runtime_error(format!(
                        "{function}: provider output differs from admitted shape, class or owner"
                    ))
                    .with_identifier("RunMat:gpu:ProviderPayloadMismatch")
                    .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
                    .build(),
                ));
            }
            if present_resident {
                let data = match crate::builtins::common::gpu_helpers::resident_gpu_value(output) {
                    Ok(data) => data,
                    Err(error) => {
                        if let Some(observation) = observation.take() {
                            observation.operational_failure();
                        }
                        return Err(error);
                    }
                };
                return Ok(NetworkExecutionOutcome {
                    sinks: Vec::new(),
                    data,
                    output_axes,
                    state_updates: Vec::new(),
                    trace: None,
                    runtime: request.runtime.cloned(),
                    placement: observation,
                });
            }
            let tensor =
                match crate::builtins::common::gpu_helpers::gather_tensor_async(&output).await {
                    Ok(tensor) => tensor,
                    Err(error) => {
                        if placement::is_provider_download_failure(&error) {
                            if let Some(observation) = observation.take() {
                                observation.operational_failure();
                            }
                        }
                        return Err(error);
                    }
                };
            if tensor.shape() != output_axes.shape()
                || tensor.numeric_dtype() != plan.execution_precision()
            {
                if let Some(observation) = observation.take() {
                    observation.operational_failure();
                }
                return Err(crate::builtins::common::gpu_helpers::reject_gpu_output(
                    output,
                    crate::build_runtime_error(format!(
                        "{function}: downloaded provider output differs from admitted network"
                    ))
                    .with_identifier("RunMat:gpu:ProviderPayloadMismatch")
                    .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
                    .build(),
                ));
            }
            return Ok(NetworkExecutionOutcome {
                sinks: Vec::new(),
                data: Value::Tensor(tensor),
                output_axes,
                state_updates: Vec::new(),
                trace: None,
                runtime: request.runtime.cloned(),
                placement: observation,
            });
        }
        Some(placement::SelectedNetworkRoute::Host(observation)) => Some(observation),
        None => None,
    };

    let result = execute_prepared_host(plan, request.input, active_tape, request.runtime).await?;
    present_host_result(
        result,
        output_axes,
        sink_layout,
        request.runtime,
        pending,
        function,
    )
}

fn present_host_result(
    result: super::host::network::HostExecutionResult,
    output_axes: crate::builtins::deep_learning::model::plan::axes::AxisPlan,
    sink_layout: (NetworkOutputLayout, usize),
    runtime: Option<&crate::context::RuntimeContext>,
    pending: Option<placement::PendingWholeWorkObservation>,
    function: &'static str,
) -> BuiltinResult<NetworkExecutionOutcome> {
    let value = layout::present_host(result.value, &result.axes, &output_axes, function)?;
    let to_value = |value| match value {
        HostValue::Real(tensor) => Value::Tensor(tensor),
        HostValue::Complex(tensor) => Value::ComplexTensor(tensor),
    };
    let data = to_value(value);
    // Extra results of a multi-output graph use the same presentation rule
    // as the last layer's result, resolved for their own rank.
    let (layout_request, input_rank) = sink_layout;
    let sinks = result
        .sinks
        .into_iter()
        .map(|(index, value, axes)| {
            let layout = layout_request.resolve(input_rank, axes.shape().len());
            let target = layout::target_axes(&axes, layout, function)?;
            let value = layout::present_host(value, &axes, &target, function)?;
            Ok((index, to_value(value), target))
        })
        .collect::<BuiltinResult<Vec<_>>>()?;
    Ok(NetworkExecutionOutcome {
        sinks,
        data,
        output_axes,
        state_updates: result.next_state,
        // The immutable trace remains in the executor's axes. `forward`
        // preserves those axes; `predict` currently returns raw scores and
        // does not publish an autodiff node for a reordered result.
        trace: result.trace.map(NetworkTrace::Host),
        runtime: runtime.cloned(),
        placement: pending,
    })
}

async fn execute_prepared_host(
    plan: HostNetworkPlan<'_>,
    input: &Value,
    capture: bool,
    runtime: Option<&crate::context::RuntimeContext>,
) -> BuiltinResult<super::host::network::HostExecutionResult> {
    if plan.is_host_dag() {
        use crate::context::host_allocation::{HostAllocationPolicy, HostAllocationReceipt};
        let policy = HostAllocationReceipt::policy(runtime).map_err(|source| {
            let function = plan.function();
            let namespace = runtime.map_or_else(
                || "RunMat".to_owned(),
                crate::context::RuntimeContext::error_namespace,
            );
            crate::build_runtime_error(format!(
                "{function}: host allocation admission failed: {source}"
            ))
            .with_builtin(function)
            .with_identifier(format!(
                "{namespace}:{}",
                source.runtime_identifier_suffix()
            ))
            .with_source(source)
            .build()
        })?;
        if policy == HostAllocationPolicy::Managed {
            return Err(unsupported_error(
                plan.function(),
                "host DAG inference does not support a managed host budget",
            ));
        }
    }
    let prepared = plan.prepare().await?;
    let input = prepared.prepare_input(input).await?;
    prepared.execute(input, capture, runtime).await
}

/// Classifiers consume real host scores rather than a prediction tape or
/// resident tensor. Keep the same geometry, execution, and layout owners.
pub(in crate::builtins::deep_learning) async fn host_classification_scores(
    network: &runmat_value::ObjectInstance,
    input: &Value,
    runtime: Option<&crate::context::RuntimeContext>,
    shape: [usize; 2],
) -> BuiltinResult<Tensor> {
    const FUNCTION: &str = "classify";
    use crate::builtins::deep_learning::model::custom_layers;
    use runmat_builtins::DeepLearningAxisLabel::{Batch, Channel};
    if custom_layers::has_custom_layers(network) {
        let formatted =
            custom_layers::formatted_input(runtime, network, input.clone(), FUNCTION).await?;
        let output = custom_layers::execute(
            runtime,
            network,
            formatted,
            custom_layers::Pass::Predict,
            FUNCTION,
        )
        .await?;
        let scores = custom_layers::observation_rows(runtime, &output, FUNCTION).await?;
        if scores.shape() != shape {
            return Err(deep_learning_error(
                FUNCTION,
                "classify: output size differs from the declared classes",
            ));
        }
        return Ok(scores);
    }
    let plan = HostNetworkPlan::admit_with_ports(network, input, &[], FUNCTION)?;
    // Scores are N-by-K; singleton spatial axes after global pooling
    // (1-by-1-by-K-by-N) present as trailing extents of 1.
    let axes = layout::target_axes(
        plan.output_axes(),
        NetworkOutputLayout::VectorObservationMajor,
        FUNCTION,
    )?;
    // One observation without a batch axis (1-by-1-by-K) scores as 1-by-K.
    let single = shape[0] == 1
        && axes.layout().index(Batch).is_none()
        && axes
            .layout()
            .axes()
            .iter()
            .zip(axes.shape())
            .all(|(&label, &extent)| {
                if label == Channel {
                    extent == shape[1]
                } else {
                    extent == 1
                }
            })
        && axes.layout().index(Channel).is_some();
    let batched = axes.layout().axes().get(..2) == Some(&[Batch, Channel][..])
        && axes.shape().get(..2) == Some(&shape[..])
        && axes.shape()[2..].iter().all(|&extent| extent == 1);
    if !single && !batched {
        return Err(deep_learning_error(
            FUNCTION,
            format!(
                "classify: output axes {} of size {:?} differ from {} observations of {} declared classes",
                axes.layout().labels(),
                axes.shape(),
                shape[0],
                shape[1]
            ),
        ));
    }
    if plan
        .parameter_views()
        .iter()
        .filter_map(|row| row.value)
        .chain(plan.state_views().iter().map(|row| row.value))
        .any(crate::dispatcher::value_contains_gpu)
    {
        return Err(unsupported_error(FUNCTION, "classify: resident learnables or state require an explicit transfer before classification"));
    }
    let result = execute_prepared_host(plan, input, false, runtime).await?;
    match layout::present_host(result.value, &result.axes, &axes, FUNCTION)? {
        HostValue::Real(scores) => scores
            .reshape(shape.to_vec())
            .map_err(|error| deep_learning_error(FUNCTION, format!("classify: {error}"))),
        HostValue::Complex(_) => Err(deep_learning_error(
            FUNCTION,
            "classify: predicted scores must be real",
        )),
    }
}

#[cfg(test)]
mod tests;
