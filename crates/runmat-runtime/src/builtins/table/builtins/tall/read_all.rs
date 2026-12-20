//! Materialize the full datastore independently of its current cursor.
use super::*;
use crate::execution::RootedValue;
use runmat_builtins::{READALL_DESCRIPTOR, READALL_TOO_MANY_OUTPUTS};

#[runtime_builtin(
    name = "readall",
    context = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::table::builtins::tall::read_all"
)]
pub(crate) async fn readall_builtin(
    runtime: Option<RuntimeContext>,
    source: Value,
    options: crate::call::BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    read_selected(runtime, source, options).await
}

#[runtime_builtin(
    name = "parquetDatastore.readall",
    context = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::table::builtins::tall::read_all"
)]
pub(crate) async fn parquet_readall_builtin(
    runtime: Option<RuntimeContext>,
    source: Value,
    options: crate::call::BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    read_selected(runtime, source, options).await
}

async fn read_selected(
    runtime: Option<RuntimeContext>,
    source: Value,
    options: crate::call::BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    crate::output_count::validate_bounded_outputs_in(
        &READALL_DESCRIPTOR,
        &READALL_TOO_MANY_OUTPUTS,
        "readall",
        runtime.as_ref(),
    )?;
    let options = options.view();
    let parallel = match options.len() {
        0 => false,
        2 if crate::builtins::table::parsing::scalar_text(&options[0], "readall option")?
            .eq_ignore_ascii_case("UseParallel") =>
        {
            match &options[1] {
                Value::Bool(value) => *value,
                Value::LogicalArray(value) if value.len() == 1 => value.data[0] != 0,
                _ => return Err(invalid("UseParallel must be a logical scalar")),
            }
        }
        _ => {
            return Err(invalid(
                "expected only the optional UseParallel name-value pair",
            ))
        }
    };
    let runtime = runtime.as_ref().ok_or_else(|| {
        error(
            "readall",
            "RunMat:readall:MissingSession",
            "a selected datastore requires an active execution session",
        )
    })?;
    let allocation = CapturedHostAllocation::capture(runtime).map_err(|source| {
        host_allocation_runtime_error(
            Some(runtime),
            "RunMat:readall:HostAllocation",
            "readall: the selected allocation authority is unavailable",
            source,
        )
    })?;
    if allocation.is_managed() {
        return Err(error(
            "readall",
            "RunMat:readall:ManagedUnsupported",
            "Datastore decoding requires an unrestricted workspace",
        ));
    }
    let source = RootedValue::in_captured_context(source, runtime, &allocation)?;
    if let Value::Object(ds) = source.value() {
        let array = ds.is_class(ARRAY_DATASTORE_CLASS);
        if !array
            && !ds.is_class(FILE_DATASTORE_CLASS)
            && !ds.is_class(runmat_builtins::TEXT_DATASTORE_CLASS)
        {
            return Err(invalid("expected a datastore"));
        }
        if parallel {
            return Err(invalid("parallel reads require a parquetDatastore"));
        }
        if array
            && ds.property("OutputType").is_some_and(|value| {
                crate::builtins::table::parsing::scalar_text(value, "OutputType")
                    .is_ok_and(|s| s == "cell")
            })
        {
            let slices =
                super::super::datastores::array::ArraySlices::admit(source.value(), "readall")?;
            let count = slices.count();
            let mut rows = Vec::new();
            rows.try_reserve_exact(count)
                .map_err(|_| invalid("too many array observations"))?;
            let mut budget = runtime.cpu_cooperation();
            for start in (0..count).step_by(256) {
                let indices = (start..count.min(start.saturating_add(256)))
                    .map(|i| i as u64)
                    .collect::<Vec<_>>();
                rows.extend(slices.select(&indices, Some(runtime))?);
                budget
                    .checkpoint(1)
                    .await
                    .map_err(|cause| cause.into_runtime_error_in_context(Some(runtime)))?;
            }
            let cells = runmat_value::CellArray::new(rows, count, 1)
                .map_err(|_| invalid("invalid observation geometry"))?;
            return RootedValue::in_captured_context(Value::Cell(cells), runtime, &allocation);
        }
        // Reuse the pinned file reader and uniform/nonuniform row assembly.
        let plan = tall_builtin(Some(runtime.clone()), source.value().clone())?;
        return gather_tall(Some(runtime), &plan)
            .await?
            .ok_or_else(|| invalid("expected a datastore read plan"));
    }
    if !matches!(source.value(),Value::HandleObject(handle) if handle.class_name.is(PARQUET_DATASTORE_CLASS))
    {
        return Err(invalid("expected a datastore"));
    }
    let result = runtime
        .scope(parquet_datastore::read_all(
            runtime,
            &allocation,
            &source,
            parallel,
        ))
        .await;
    result.map_err(|mut cause| {
        cause.context = cause.context.with_builtin("readall");
        cause
    })
}

fn invalid(message: &'static str) -> RuntimeError {
    error("readall", "RunMat:readall:InvalidArgument", message)
}
