//! Selected Parquet readall uses the same tabular projection in both modes.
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
    if !matches!(&source, Value::HandleObject(handle) if handle.class_name.is(PARQUET_DATASTORE_CLASS))
    {
        return Err(invalid("expected a selected parquetDatastore handle"));
    }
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
            "Parquet datastore decoding requires an unrestricted workspace",
        ));
    }
    let source = RootedValue::in_captured_context(source, runtime, &allocation)?;
    #[cfg(not(target_arch = "wasm32"))]
    let result = runtime
        .scope(parquet_datastore::read_all(
            runtime,
            &allocation,
            &source,
            parallel,
        ))
        .await;
    #[cfg(target_arch = "wasm32")]
    let result = {
        drop(source);
        Err(if parallel {
            error(
                "readall",
                "RunMat:readall:ParallelUnavailable",
                "the selected host has no bounded native Parquet worker",
            )
        } else {
            error(
                "readall",
                "RunMat:readall:NativeHostRequired",
                "Parquet datastore decoding requires a native host",
            )
        })
    };
    result.map_err(|mut cause| {
        cause.context = cause.context.with_builtin("readall");
        cause
    })
}

fn invalid(message: &'static str) -> RuntimeError {
    error("readall", "RunMat:readall:InvalidArgument", message)
}
