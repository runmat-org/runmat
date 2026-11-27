//! Host GPU inventory language projection. All public indices come from the
//! retained physical driver catalog, including rows without compute support.
use super::*;
use crate::context::host_allocation::{
    CapturedHostAllocation, HostAllocationError, HostAllocationPlan,
};
use runmat_accelerate_api::{
    GpuDeviceInventoryRow, GpuDeviceInventorySnapshot, GpuDeviceSupport, GpuInventoryQuery,
};
use runmat_value::{NumericDType, OutputListStorage, ValueSequence};

fn error(operation: &str, message: impl Into<String>) -> RuntimeError {
    crate::build_runtime_error(message)
        .with_builtin(operation)
        .with_identifier(format!("RunMat:{operation}:Inventory"))
        .build()
}

fn query(
    runtime: Option<&RuntimeContext>,
    operation: &str,
    computation: bool,
) -> BuiltinResult<GpuInventoryQuery> {
    if let Some(runtime) = runtime {
        let managed = crate::context::host_allocation::HostAllocationReceipt::policy(Some(runtime))
            .map_err(|cause| error(operation, cause.to_string()))?
            == crate::context::host_allocation::HostAllocationPolicy::Managed;
        if managed || (computation && runtime.execution_assignment().is_some()) {
            return Err(error(operation, "full physical inventory support/materialization is not yet admitted in a finite allocation or scheduled worker; no hardware count is inferred from registered providers"));
        }
    }
    Ok(if computation {
        GpuInventoryQuery::Computation
    } else {
        GpuInventoryQuery::Detected
    })
}

async fn snapshot(
    query: GpuInventoryQuery,
    operation: &str,
) -> BuiltinResult<GpuDeviceInventorySnapshot> {
    runmat_accelerate_api::gpu_device_inventory_snapshot(query)
        .await
        .map_err(|cause| error(operation, cause.to_string()))
}

pub(super) async fn provider_at_index(
    runtime: &RuntimeContext,
    index: u32,
) -> BuiltinResult<&'static dyn AccelProvider> {
    if let Some(provider) = runmat_accelerate_api::gpu_inventory_registered_provider(index) {
        return if runmat_accelerate_api::device_control_provider_is_authorized(provider) {
            Ok(provider)
        } else {
            Err(gpu_device_error(&GPU_DEVICE_ERROR_DEVICE_NOT_AVAILABLE))
        };
    }
    let computation = runtime.execution_assignment().is_none();
    let rows = snapshot(query(Some(runtime), "gpuDevice", computation)?, "gpuDevice").await?;
    let row = rows
        .rows
        .get(index.saturating_sub(1) as usize)
        .filter(|row| row.index == index)
        .ok_or_else(|| gpu_device_error(&GPU_DEVICE_ERROR_DEVICE_NOT_AVAILABLE))?;
    match &row.support {
        GpuDeviceSupport::Supported(provider) if runmat_accelerate_api::device_control_provider_is_authorized(*provider) => Ok(*provider),
        GpuDeviceSupport::NotQueried => Err(error("gpuDevice", "this indexed physical GPU has no already-admitted computation owner in the worker; parent driver selection is required")),
        _ => Err(gpu_device_error(&GPU_DEVICE_ERROR_DEVICE_NOT_AVAILABLE)),
    }
}

pub(super) async fn current_provider(
    runtime: &RuntimeContext,
    preferred: Option<&'static dyn AccelProvider>,
) -> BuiltinResult<(&'static dyn AccelProvider, u32)> {
    if let Some(provider) = preferred {
        if runmat_accelerate_api::device_control_provider_is_authorized(provider) {
            if let Some(index) = runmat_accelerate_api::gpu_inventory_registered_index(provider) {
                return Ok((provider, index));
            }
        }
    }
    for index in 1..=runmat_accelerate_api::MAX_GPU_INVENTORY_DEVICES as u32 {
        if let Some(provider) = runmat_accelerate_api::gpu_inventory_registered_provider(index) {
            if runmat_accelerate_api::device_control_provider_is_authorized(provider) {
                return Ok((provider, index));
            }
        }
    }
    let computation = runtime.execution_assignment().is_none();
    let inventory = snapshot(query(Some(runtime), "gpuDevice", computation)?, "gpuDevice").await?;
    let mut first = None;
    for row in &inventory.rows {
        if let GpuDeviceSupport::Supported(provider) = &row.support {
            if !runmat_accelerate_api::device_control_provider_is_authorized(*provider) {
                continue;
            }
            first.get_or_insert((*provider, row.index));
            if preferred.is_some_and(|preferred| {
                runmat_accelerate_api::same_provider_instance(preferred, *provider)
            }) {
                return Ok((*provider, row.index));
            }
        }
    }
    first.ok_or_else(|| gpu_device_error(&GPU_DEVICE_ERROR_NO_PROVIDER))
}

pub(super) fn available(runtime: Option<&RuntimeContext>, row: &GpuDeviceInventoryRow) -> bool {
    let GpuDeviceSupport::Supported(provider) = &row.support else {
        return false;
    };
    provider_available(runtime, *provider)
}

fn provider_available(runtime: Option<&RuntimeContext>, provider: &dyn AccelProvider) -> bool {
    if !runmat_accelerate_api::device_control_provider_is_authorized(provider) {
        return false;
    }
    if runtime.is_some_and(|runtime| {
        matches!(
            runtime.gpu_device_selection(),
            crate::context::gpu_device::GpuDeviceSelection::Resetting(active)
                | crate::context::gpu_device::GpuDeviceSelection::ResetFailed(active)
                if runmat_accelerate_api::same_provider_instance(active, provider)
        )
    }) {
        return false;
    }
    provider
        .gpu_device_control()
        .is_some_and(|control| control.gpu_device_facts().available)
}

fn worker_available_indices(
    runtime: &RuntimeContext,
    assignment: &runmat_execution::ProgramExecutionAssignment,
) -> BuiltinResult<Vec<u32>> {
    // Allocation-free registry lookups only. The scheduled worker cannot
    // probe or initialize a different accelerator to answer availability.
    let leases = &assignment.resources.accelerator_leases;
    let mut indices = Vec::new();
    let _scope = runtime.enter();
    for lease in leases {
        let (index, provider) = (1..=runmat_accelerate_api::MAX_GPU_INVENTORY_DEVICES as u32)
            .find_map(|index| {
                let provider = runmat_accelerate_api::gpu_inventory_registered_provider(index)?;
                runmat_accelerate_api::provider_matches_execution_lease(provider, lease)
                    .then_some((index, provider))
            })
            .ok_or_else(|| {
                error(
                    "gpuDeviceCount",
                    "the assigned GPU does not have a retained physical device index",
                )
            })?;
        if provider_available(Some(runtime), provider) {
            indices.push(index);
        }
    }
    indices.sort_unstable();
    indices.dedup();
    Ok(indices)
}

pub(super) fn selected_indices(
    runtime: Option<&RuntimeContext>,
    rows: &[GpuDeviceInventoryRow],
    mode: &str,
) -> Vec<u32> {
    rows.iter()
        .filter(|row| match mode {
            "all" => true,
            "supported" => matches!(row.support, GpuDeviceSupport::Supported(_)),
            _ => available(runtime, row),
        })
        .map(|row| row.index)
        .collect()
}

fn is_selected(runtime: Option<&RuntimeContext>, row: &GpuDeviceInventoryRow) -> bool {
    let GpuDeviceSupport::Supported(owner) = &row.support else {
        return false;
    };
    let selected = match runtime.map(RuntimeContext::gpu_device_selection) {
        Some(crate::context::gpu_device::GpuDeviceSelection::Selected(selected)) => Some(selected),
        None | Some(crate::context::gpu_device::GpuDeviceSelection::Inherit) => {
            runmat_accelerate_api::provider_without_registry_allocation()
        }
        _ => None,
    };
    selected.is_some_and(|selected| runmat_accelerate_api::same_provider_instance(*owner, selected))
}

#[runtime_builtin(
    name = "gpuDeviceCount",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::acceleration::gpu::gpudevice::physical_inventory"
)]
pub(super) async fn count_builtin(
    runtime: Option<RuntimeContext>,
    arguments: crate::call::BuiltinArguments,
) -> BuiltinResult<crate::execution::RootedValueSequence> {
    if arguments.len() > 1 {
        return Err(error(
            "gpuDeviceCount",
            "gpuDeviceCount accepts at most one count mode",
        ));
    }
    let captured = runtime
        .as_ref()
        .map(CapturedHostAllocation::capture)
        .transpose()
        .map_err(count_allocation)?;
    let authority = runtime.as_ref().zip(captured.as_ref());
    let mode = arguments
        .first()
        .map(count_mode)
        .transpose()?
        .unwrap_or("all");
    let count = crate::output_count::current_output_count_in(runtime.as_ref()).unwrap_or(1);
    if count > 2 {
        return Err(error(
            "gpuDeviceCount",
            "gpuDeviceCount returns at most count and device indices",
        ));
    }
    if let Some((runtime, captured)) = authority {
        if mode == "available" && runtime.worker_has_accelerator_leases() == Some(false) {
            return empty_worker_count(runtime, captured, count);
        }
    }
    let _ = query(runtime.as_ref(), "gpuDeviceCount", false)?;
    let assignment = runtime
        .as_ref()
        .filter(|_| mode == "available")
        .and_then(|runtime| {
            runtime
                .execution_assignment()
                .map(|assignment| (runtime, assignment))
        });
    let indices = if let Some((runtime, assignment)) = assignment {
        worker_available_indices(runtime, &assignment)?
    } else {
        let inventory = snapshot(
            query(runtime.as_ref(), "gpuDeviceCount", mode != "all")?,
            "gpuDeviceCount",
        )
        .await?;
        selected_indices(runtime.as_ref(), &inventory.rows, mode)
    };
    let mut values = vec![Value::Num(indices.len() as f64)];
    if count == 2 {
        let length = indices.len();
        values.push(Value::Tensor(
            runmat_value::Tensor::new(
                indices.into_iter().map(f64::from).collect(),
                vec![1, length],
            )
            .map_err(|cause| error("gpuDeviceCount", cause))?,
        ));
    }
    let sequence = runmat_value::ValueSequence::comma_separated(values)
        .map_err(crate::sequence::sequence_error_to_runtime)?;
    match runtime.as_ref() {
        Some(runtime) => crate::execution::RootedValueSequence::in_context(sequence, runtime),
        None => crate::execution::RootedValueSequence::new(sequence)
            .map_err(|cause| cause.into_runtime_error()),
    }
}

fn count_allocation(cause: HostAllocationError) -> RuntimeError {
    error("gpuDeviceCount", cause.to_string())
}

fn count_mode(value: &Value) -> BuiltinResult<&'static str> {
    for mode in ["all", "supported", "available"] {
        let matched = crate::builtins::common::arg_tokens::scalar_keyword_eq_exact(
            value,
            mode,
            "gpuDeviceCount",
        )
        .map_err(|_| error("gpuDeviceCount", "count mode must be scalar text"))?;
        if matched {
            return Ok(mode);
        }
    }
    Err(error(
        "gpuDeviceCount",
        "count mode must be 'all', 'supported' or 'available'",
    ))
}

fn empty_worker_count(
    runtime: &RuntimeContext,
    captured: &CapturedHostAllocation,
    count: usize,
) -> BuiltinResult<crate::execution::RootedValueSequence> {
    captured.check(runtime).map_err(count_allocation)?;
    let result = if count != 2 {
        ValueSequence::single(Value::Num(0.0))
    } else if !captured.is_managed() {
        ValueSequence::comma_separated(vec![
            Value::Num(0.0),
            Value::Tensor(
                runmat_value::Tensor::new(Vec::new(), vec![1, 0])
                    .map_err(|cause| error("gpuDeviceCount", cause))?,
            ),
        ])
    } else {
        let shape = [1, 0];
        let array_bytes = HostAllocationPlan::retained_tensor_bytes(NumericDType::F64, &shape)
            .map_err(count_allocation)?;
        let list_bytes = u64::try_from(
            OutputListStorage::requested_bytes(2)
                .map_err(|cause| count_allocation(cause.into()))?,
        )
        .map_err(|_| count_allocation(HostAllocationError::Overflow))?;
        let list_bytes = HostAllocationPlan::retained_exact_output_bytes(list_bytes, 1)
            .map_err(count_allocation)?;
        let total = array_bytes
            .checked_add(list_bytes)
            .ok_or_else(|| count_allocation(HostAllocationError::Overflow))?;
        let plan = HostAllocationPlan::new(0, total).map_err(count_allocation)?;
        let receipt = captured
            .admit(runtime, plan)
            .map_err(count_allocation)?
            .ok_or_else(|| count_allocation(HostAllocationError::MissingManagedOwner))?;
        let indices = receipt
            .exact_output_tensor(runtime, NumericDType::F64, &shape)
            .map_err(count_allocation)?
            .into_tensor()
            .map_err(|cause| count_allocation(cause.into()))?;
        let permit = receipt.output_permit(runtime).map_err(count_allocation)?;
        let mut pair = OutputListStorage::try_begin(2, &permit)
            .map_err(|cause| count_allocation(cause.into()))?;
        pair.try_push(Value::Num(0.0))
            .map_err(|_| error("gpuDeviceCount", "the output list rejected its count"))?;
        pair.try_push(Value::Tensor(indices))
            .map_err(|_| error("gpuDeviceCount", "the output list rejected its indices"))?;
        let pair = pair
            .try_finish()
            .map_err(|_| error("gpuDeviceCount", "the output list was incomplete"))?;
        receipt.checkpoint(runtime).map_err(count_allocation)?;
        ValueSequence::from_output_storage(pair)
    }
    .map_err(crate::sequence::sequence_error_to_runtime)?;
    let result = crate::execution::RootedValueSequence::in_context(result, runtime)?;
    captured.check(runtime).map_err(count_allocation)?;
    Ok(result)
}

#[runtime_builtin(
    name = "gpuDeviceTable",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::acceleration::gpu::gpudevice::physical_inventory"
)]
async fn table_builtin(
    runtime: Option<RuntimeContext>,
    arguments: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    if arguments.len() > 1 {
        return Err(error(
            "gpuDeviceTable",
            "gpuDeviceTable accepts at most one property list",
        ));
    }
    if crate::output_count::current_output_count_in(runtime.as_ref()).is_some_and(|count| count > 1)
    {
        return Err(error("gpuDeviceTable", "gpuDeviceTable returns one table"));
    }
    let selected_query = query(runtime.as_ref(), "gpuDeviceTable", true)?;
    if arguments.first().is_some_and(|value| match value {
        Value::StringArray(array) => array.data().len() > 32,
        Value::Cell(cell) => cell.data().len() > 32,
        _ => false,
    }) {
        return Err(error(
            "gpuDeviceTable",
            "property list exceeds the supported property inventory",
        ));
    }
    let properties = match arguments.first() {
        None => vec!["Index".into(), "Name".into(), "ComputeCapability".into(), "DeviceAvailable".into(), "DeviceSelected".into()],
        Some(Value::StringArray(array)) => array.data().iter().map(|element| element.as_str().map(str::to_owned).ok_or_else(|| error("gpuDeviceTable", "property names cannot be missing"))).collect::<BuiltinResult<Vec<_>>>()?,
        Some(Value::Cell(cell)) => cell.data().iter().map(|value| String::try_from(value).map_err(|_| error("gpuDeviceTable", "properties must be text names"))).collect::<BuiltinResult<Vec<_>>>()?,
        Some(value) => vec![String::try_from(value).map_err(|_| error("gpuDeviceTable", "properties must be scalar text, a string array or a cell array of character vectors"))?],
    };
    // Every property `gpuDevice` returns (R2026a gpuDeviceTable page); an
    // empty list gives a table with one row per device and no variables.
    let mut unique = std::collections::BTreeSet::new();
    for property in &properties {
        if GpuDeviceProperty::from_name(property).is_none() || !unique.insert(property.clone()) {
            return Err(error(
                "gpuDeviceTable",
                format!("property '{property}' is not a GPUDevice property or is duplicated"),
            ));
        }
    }
    let inventory = snapshot(selected_query, "gpuDeviceTable").await?;
    let mut columns = Vec::with_capacity(properties.len());
    for property in &properties {
        columns.push(column(runtime.as_ref(), &inventory.rows, property)?);
    }
    if properties.is_empty() {
        return crate::builtins::table::empty_table_with_rows(inventory.rows.len());
    }
    crate::builtins::table::table_from_columns(properties, columns)
}

pub(super) fn column(
    runtime: Option<&RuntimeContext>,
    rows: &[GpuDeviceInventoryRow],
    property: &str,
) -> BuiltinResult<Value> {
    use super::object::DeviceFact;
    let property = GpuDeviceProperty::from_name(property).ok_or_else(|| {
        error(
            "gpuDeviceTable",
            format!("'{property}' is not a GPUDevice property"),
        )
    })?;
    let count = rows.len();
    let mut texts = Vec::new();
    let mut logicals = Vec::new();
    let mut numbers = Vec::new();
    let mut width = 1;
    let mut datetimes = false;
    for row in rows {
        let facts;
        let fact = match &row.support {
            GpuDeviceSupport::Supported(provider) => {
                let control = provider.gpu_device_control().ok_or_else(|| {
                    error("gpuDeviceTable", "device-control facts are unavailable")
                })?;
                facts = control.gpu_device_facts();
                let accessed =
                    runtime.and_then(|runtime| super::object::last_accessed(runtime, *provider));
                DeviceFact::of(
                    &facts,
                    row.index,
                    is_selected(runtime, row),
                    accessed,
                    property,
                )
            }
            _ => DeviceFact::unsupported(&row.name, row.index, property),
        };
        let fact = match (property, fact) {
            (GpuDeviceProperty::Name, _) => {
                DeviceFact::Text(std::borrow::Cow::Borrowed(row.name.as_str()))
            }
            (GpuDeviceProperty::DeviceAvailable, _) => DeviceFact::Logical(available(runtime, row)),
            (GpuDeviceProperty::ComputeCapability, _) => {
                texts.push(
                    row.compute_capability.map_or_else(
                        runmat_value::StringElement::missing,
                        |cap| {
                            runmat_value::StringElement::from(format!(
                                "{}.{}",
                                cap.major, cap.minor
                            ))
                        },
                    ),
                );
                continue;
            }
            (_, fact) => fact,
        };
        match fact {
            DeviceFact::Text(text) => {
                texts.push(runmat_value::StringElement::from(text.into_owned()))
            }
            DeviceFact::Logical(value) => logicals.push(u8::from(value)),
            DeviceFact::Number(value) => numbers.push(value),
            DeviceFact::Row(values) => {
                width = 3;
                numbers.extend(values);
            }
            DeviceFact::Datetime(serial) => {
                datetimes = true;
                numbers.push(serial);
            }
        }
    }
    let table_error = |cause| error("gpuDeviceTable", cause);
    match property.fact().kind {
        runmat_types::ValueKindFact::Character => Ok(Value::StringArray(
            runmat_value::StringArray::from_elements_unbounded(texts, vec![count, 1])
                .map_err(table_error)?,
        )),
        runmat_types::ValueKindFact::Logical => Ok(Value::LogicalArray(
            runmat_value::LogicalArray::new(logicals, vec![count, 1]).map_err(table_error)?,
        )),
        _ if datetimes || property == GpuDeviceProperty::LastAccessed => {
            let runtime = runtime
                .ok_or_else(|| error("gpuDeviceTable", "LastAccessed requires a session"))?;
            super::object::datetime_column(runtime, numbers)
        }
        _ => {
            // Row-vector properties become count-by-3 matrix variables.
            let mut data = vec![0.0; count * width];
            for (row, values) in numbers.chunks(width).enumerate() {
                for (column, value) in values.iter().enumerate() {
                    data[row + column * count] = *value;
                }
            }
            Ok(Value::Tensor(
                runmat_value::Tensor::new(data, vec![count, width]).map_err(table_error)?,
            ))
        }
    }
}
