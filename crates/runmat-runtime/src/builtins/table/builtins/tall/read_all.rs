//! Serial readall shares the pinned datastore scan with tall gather.
use super::*;
use crate::execution::RootedValue;
use runmat_builtins::{READALL_DESCRIPTOR, READALL_TOO_MANY_OUTPUTS};

#[runtime_builtin(
    name = "readall",
    context = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::table::builtins::tall"
)]
pub(crate) async fn readall_builtin(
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
    let Value::Object(descriptor) = &source else {
        return Err(invalid("expected a selected parquetDatastore descriptor"));
    };
    if !descriptor.is_class(PARQUET_DATASTORE_CLASS) {
        return Err(invalid("expected a selected parquetDatastore descriptor"));
    }
    let options = options.view();
    match options.len() {
        0 => {}
        2 if crate::builtins::table::parsing::scalar_text(&options[0], "readall option")?
            .eq_ignore_ascii_case("UseParallel") =>
        {
            let parallel = match &options[1] {
                Value::Bool(value) => *value,
                Value::LogicalArray(value) if value.len() == 1 => value.data[0] != 0,
                _ => return Err(invalid("UseParallel must be a logical scalar")),
            };
            if parallel {
                return Err(error(
                    "readall",
                    "RunMat:readall:ParallelUnavailable",
                    "the selected datastore has no parallel reader",
                ));
            }
        }
        _ => {
            return Err(invalid(
                "expected only the optional UseParallel name-value pair",
            ))
        }
    }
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
        .scope(parquet_datastore::read_all(runtime, &allocation, &source))
        .await;
    #[cfg(target_arch = "wasm32")]
    let result = {
        drop(source);
        Err(error(
            "readall",
            "RunMat:readall:NativeHostRequired",
            "Parquet datastore decoding requires a native host",
        ))
    };
    result.map_err(|mut cause| {
        cause.context = cause.context.with_builtin("readall");
        cause
    })
}

fn invalid(message: &'static str) -> RuntimeError {
    error("readall", "RunMat:readall:InvalidArgument", message)
}
