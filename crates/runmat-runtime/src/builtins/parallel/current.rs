use crate::execution::RootedValueSequence;
use runmat_macros::runtime_builtin;
use runmat_value::Value;
mod computational_threads;
#[cfg(target_arch = "wasm32")]
pub(crate) use computational_threads::__runmat_wasm_register_builtin_max_num_comp_threads_builtin;

fn active_context(operation: &str) -> crate::BuiltinResult<crate::context::RuntimeContext> {
    crate::context::legacy::active().ok_or_else(|| {
        crate::build_runtime_error(format!("{operation}: no active runtime context"))
            .with_builtin(operation)
            .with_identifier("RunMat:parallel:RuntimeContextUnavailable")
            .build()
    })
}

#[runtime_builtin(
    name = "dctSchedulerMessage",
    binding_variant = "default",
    context = true,
    requested_outputs = true,
    output_sequence = true,
    builtin_path = "crate::builtins::parallel::current"
)]
async fn dct_scheduler_message_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    requested_outputs: Option<usize>,
    arguments: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<RootedValueSequence> {
    let runtime = scheduler_context(runtime, requested_outputs)?;
    crate::context::scheduler_messages::publish(&runtime, arguments).await
}

#[runtime_builtin(
    name = "setSchedulerMessageHandler",
    binding_variant = "default",
    context = true,
    requested_outputs = true,
    output_sequence = true,
    builtin_path = "crate::builtins::parallel::current"
)]
fn set_scheduler_message_handler_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    requested_outputs: Option<usize>,
    arguments: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<RootedValueSequence> {
    let runtime = scheduler_context(runtime, requested_outputs)?;
    let Some(callback) = arguments.first().filter(|_| arguments.len() == 1) else {
        return Err(crate::runtime_error::semantic_error(
            "RunMat:setSchedulerMessageHandler:InvalidInput",
            "setSchedulerMessageHandler expects one function handle",
        ));
    };
    crate::context::scheduler_messages::install(&runtime, callback)
}

fn scheduler_context(
    runtime: Option<crate::context::RuntimeContext>,
    requested: Option<usize>,
) -> crate::BuiltinResult<crate::context::RuntimeContext> {
    if requested.is_some_and(|count| count > 0) {
        return Err(crate::runtime_error::semantic_error(
            "RunMat:schedulerMessages:TooManyOutputs",
            "scheduler diagnostics do not return values",
        ));
    }
    runtime.ok_or_else(|| {
        crate::runtime_error::semantic_error(
            "RunMat:parallel:RuntimeContextUnavailable",
            "scheduler diagnostics require an active runtime context",
        )
    })
}

#[runtime_builtin(
    name = "batchStartupOptionUsed",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::parallel::current"
)]
async fn batch_startup_option_used_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    arguments: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    const NAME: &str = "batchStartupOptionUsed";
    require_no_arguments(NAME, arguments.view())?;
    let context = runtime.ok_or_else(|| {
        crate::runtime_error::semantic_error(
            "RunMat:parallel:RuntimeContextUnavailable",
            "batchStartupOptionUsed requires an active runtime context",
        )
    })?;
    if crate::output_count::current_output_count_in(Some(&context)).is_some_and(|count| count > 1) {
        return Err(crate::runtime_error::semantic_error(
            "RunMat:batchStartupOptionUsed:TooManyOutputs",
            "batchStartupOptionUsed returns one logical scalar",
        ));
    }
    Ok(Value::Bool(
        context.startup_mode() == crate::context::RuntimeStartupMode::Batch,
    ))
}

#[runtime_builtin(
    name = "getCurrentTask",
    binding_variant = "default",
    builtin_path = "crate::builtins::parallel::current"
)]
async fn get_current_task_builtin(
    arguments: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    require_no_arguments("getCurrentTask", arguments.view())?;
    Ok(crate::parallel::current::task(&active_context(
        "getCurrentTask",
    )?))
}

#[runtime_builtin(
    name = "getCurrentWorker",
    binding_variant = "default",
    builtin_path = "crate::builtins::parallel::current"
)]
async fn get_current_worker_builtin(
    arguments: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    require_no_arguments("getCurrentWorker", arguments.view())?;
    Ok(crate::parallel::current::worker(&active_context(
        "getCurrentWorker",
    )?))
}

#[runtime_builtin(
    name = "getCurrentJob",
    binding_variant = "default",
    builtin_path = "crate::builtins::parallel::current"
)]
async fn get_current_job_builtin(
    arguments: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    require_no_arguments("getCurrentJob", arguments.view())?;
    Ok(crate::parallel::current::job(&active_context(
        "getCurrentJob",
    )?))
}

fn require_no_arguments(
    name: &str,
    arguments: crate::call::FunctionArgumentView<'_>,
) -> crate::BuiltinResult<()> {
    if arguments.is_empty() {
        Ok(())
    } else {
        Err(crate::runtime_error::semantic_error(
            "RunMat:parallel:TooManyInputs",
            format!("{name} does not accept input arguments"),
        ))
    }
}

#[runtime_builtin(
    name = "getCurrentCluster",
    binding_variant = "default",
    builtin_path = "crate::builtins::parallel::current"
)]
async fn get_current_cluster_builtin(
    arguments: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    require_no_arguments("getCurrentCluster", arguments.view())?;
    let context = active_context("getCurrentCluster")?;
    if crate::output_count::current_output_count_in(Some(&context)).is_some_and(|count| count > 1) {
        return Err(crate::runtime_error::semantic_error(
            "RunMat:getCurrentCluster:TooManyOutputs",
            "getCurrentCluster returns one cluster object or empty double matrix",
        ));
    }
    crate::parallel::current::cluster(&context)
}

#[runtime_builtin(
    name = "getAttachedFilesFolder",
    binding_variant = "default",
    builtin_path = "crate::builtins::parallel::current"
)]
async fn get_attached_files_folder_builtin(
    arguments: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    if arguments.len() > 1 {
        return Err(crate::runtime_error::semantic_error(
            "RunMat:getAttachedFilesFolder:InvalidInput",
            "getAttachedFilesFolder accepts at most one filename",
        ));
    }
    let filename = arguments
        .first()
        .map(|value| {
            if !matches!(
                value,
                Value::String(_) | Value::StringArray(_) | Value::CharArray(_)
            ) {
                return Err(crate::runtime_error::semantic_error(
                    "RunMat:getAttachedFilesFolder:InvalidInput",
                    "filename must be scalar string or a character vector",
                ));
            }
            let text = String::try_from(value).map_err(|_| {
                crate::runtime_error::semantic_error(
                    "RunMat:getAttachedFilesFolder:InvalidInput",
                    "filename must be nonmissing scalar text",
                )
            })?;
            if text.len() > 4096 || text.contains('\0') {
                return Err(crate::runtime_error::semantic_error(
                    "RunMat:getAttachedFilesFolder:InvalidInput",
                    "filename exceeds its text bound or contains NUL",
                ));
            }
            Ok(text)
        })
        .transpose()?;
    let context = active_context("getAttachedFilesFolder")?;
    if crate::output_count::current_output_count_in(Some(&context)).is_some_and(|count| count > 1) {
        return Err(crate::runtime_error::semantic_error(
            "RunMat:getAttachedFilesFolder:TooManyOutputs",
            "getAttachedFilesFolder returns one path or path collection",
        ));
    }
    crate::parallel::current::attached_files(&context, filename.as_deref())
}
