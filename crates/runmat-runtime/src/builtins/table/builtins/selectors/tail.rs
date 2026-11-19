//! Select the last rows through the array and tabular indexing owners.
use super::*;
use crate::builtins::table::object::temporal_row_fields;
use crate::context::{host_allocation::require_unbounded_workspace, RuntimeContext};
use crate::indexing::{plan, value as indexing};
use runmat_value::NumericScalar;

pub(super) async fn evaluate(
    runtime: Option<&RuntimeContext>,
    value: Value,
    rest: &crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    let outputs = crate::output_count::current_output_count_in(runtime);
    crate::output_count::validate_bounded_outputs_in(
        &runmat_builtins::TAIL_DESCRIPTOR,
        &runmat_builtins::TAIL_TOO_MANY_OUTPUTS,
        "tail",
        runtime,
    )?;
    if rest.len() > 1 {
        return Err(invalid(
            "expected an array and an optional positive row count",
        ));
    }
    let limit = rest.first().map(row_limit).transpose()?.unwrap_or(8);
    if let Value::Distributed(handle) = value {
        return select_distributed(runtime, handle, limit, outputs).await;
    }
    if outputs == Some(0) {
        require_unbounded_workspace(
            runtime,
            "tail",
            "row preview formatting requires an unrestricted workspace",
        )?;
    }
    let selected = select(runtime, value, limit)?;
    if outputs == Some(0) {
        let host = if matches!(selected, Value::GpuTensor(_)) {
            Some(crate::dispatcher::gather_if_needed_in_context_async(&selected, runtime).await?)
        } else {
            None
        };
        let _scope = runtime.map(RuntimeContext::enter);
        let lines = crate::builtins::io::disp::format_for_disp(host.as_ref().unwrap_or(&selected));
        if !lines.is_empty() {
            crate::console::record_console_line(
                crate::console::ConsoleStream::Stdout,
                lines.join("\n"),
            )?;
        }
        Ok(Value::output_list(Vec::<Value>::new()))
    } else {
        Ok(selected)
    }
}

async fn select_distributed(
    runtime: Option<&RuntimeContext>,
    handle: runmat_value::SharedDistributedHandle,
    limit: usize,
    outputs: Option<usize>,
) -> BuiltinResult<Value> {
    if outputs == Some(0) {
        return Err(crate::runtime_error::semantic_error(
            "RunMat:tail:DistributedDisplayUnavailable",
            "tail: assign the distributed result, then gather it explicitly to display its rows",
        ));
    }
    let runtime = runtime.ok_or_else(|| {
        crate::runtime_error::semantic_error(
            "RunMat:tail:DistributedPlacementUnavailable",
            "tail: distributed row selection requires an active execution context",
        )
    })?;
    require_unbounded_workspace(
        Some(runtime),
        "tail",
        "distributed row selection requires an unrestricted workspace",
    )?;
    crate::parallel::lease::validate_distributed(runtime, &handle)?;
    let service = runtime
        .service_ports()
        .require_distributed("tail")
        .map_err(|error| error.into_runtime_error())?;
    service
        .select_row_suffix(runtime.clone(), handle, limit)
        .await
        .map(Value::Distributed)
}

fn select(runtime: Option<&RuntimeContext>, value: Value, limit: usize) -> BuiltinResult<Value> {
    let owner = plan::admission::Owner::new(runtime)?;
    if let Some(object) = table_object(&value) {
        let rows = table_height(object)?;
        if rows <= limit {
            return Ok(value);
        }
        let managed =
            crate::context::host_allocation::HostAllocationReceipt::capture_owner(runtime)
                .map_err(|cause| {
                    crate::context::host_allocation::host_allocation_runtime_error(
                        runtime,
                        "RunMat:tail:HostAllocation",
                        "table selection authority failed",
                        cause,
                    )
                })?;
        let selected = plan::admission::array(runtime, limit, |index| Ok(rows - limit + index))?;
        if managed.is_none() {
            let result = select_tabular_preview(runtime, object, selected.as_slice(), "tail")?;
            owner.check()?;
            return Ok(result);
        }
        let result = table_select_observations_owned(runtime, object, selected.as_slice())?;
        owner.check()?;
        return Ok(result.into_value_and_lease().0);
    }
    let temporal = temporal_row_fields(&value).is_some();
    if temporal || matches!(&value, Value::Object(object) if object.is_class(CATEGORICAL_CLASS)) {
        let rows = value_row_count(&value)?;
        if rows <= limit {
            return Ok(value);
        }
        if !temporal {
            require_unbounded_workspace(
                runtime,
                "tail",
                "categorical subset metadata requires an unrestricted workspace",
            )?;
        }
        let selected = plan::admission::array(runtime, limit, |index| Ok(rows - limit + index))?;
        let result = select_rows_in_context(runtime, &value, selected.as_slice())?;
        owner.check()?;
        return Ok(result);
    }
    if let Value::Complex(..) = value {
        return Ok(value);
    }
    if indexing::shape_borrowed(&value).is_none() {
        return Err(invalid("expected an indexable array, table, or timetable"));
    }
    let dimensions = crate::builtins::common::shape::value_dimensions_borrowed(&value)?;
    let rows = dimensions.first().copied().unwrap_or(1);
    if rows <= limit {
        return Ok(value);
    }
    let plan = plan::build_row_span_plan(runtime, dimensions.as_slice(), rows - limit..rows)?;
    let result = indexing::read_with_plan_in_context(runtime, value, &plan)?;
    owner.check()?;
    Ok(result)
}

fn row_limit(value: &Value) -> BuiltinResult<usize> {
    let error = || invalid("row count must be a positive real integer scalar");
    let value = match value {
        Value::Num(value) => Some(NumericScalar::F64(*value)),
        Value::Int(value) => Some(value.clone().into()),
        Value::Tensor(value) if value.len() == 1 => value.numeric_value_at(0),
        Value::SparseTensor(value) if value.rows == 1 && value.cols == 1 && !value.is_logical() => {
            value.numeric_value_at(0)
        }
        _ => None,
    }
    .ok_or_else(error)?;
    if let Some(integer) = value.into_int_value() {
        let exact = integer.to_i128();
        return if exact > 0 {
            Ok(usize::try_from(exact).unwrap_or(usize::MAX))
        } else {
            Err(error())
        };
    }
    let number = value.materialize_f64();
    if number.is_finite() && number >= 1.0 && number.fract() == 0.0 {
        // A count above the platform's possible row count selects every row.
        Ok(number as usize)
    } else {
        Err(error())
    }
}

fn invalid(message: &str) -> crate::RuntimeError {
    crate::build_runtime_error(format!("tail: {message}"))
        .with_builtin("tail")
        .with_identifier("RunMat:tail:InvalidArgument")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}
