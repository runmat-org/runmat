use runmat_macros::runtime_builtin;
use runmat_value::Value;

fn active_context(operation: &str) -> crate::BuiltinResult<crate::context::RuntimeContext> {
    crate::context::legacy::active().ok_or_else(|| {
        crate::build_runtime_error(format!("{operation}: no active runtime context"))
            .with_builtin(operation)
            .with_identifier("RunMat:parallel:RuntimeContextUnavailable")
            .build()
    })
}

#[runtime_builtin(
    name = "parpool",
    binding_variant = "default",
    builtin_path = "crate::builtins::parallel::pool"
)]
async fn parpool_builtin(arguments: crate::call::BuiltinArguments) -> crate::BuiltinResult<Value> {
    crate::parallel::pool::ensure(&active_context("parpool")?, arguments.view()).await
}

#[runtime_builtin(
    name = "backgroundPool",
    binding_variant = "default",
    builtin_path = "crate::builtins::parallel::pool"
)]
async fn background_pool_builtin() -> crate::BuiltinResult<Value> {
    if crate::output_count::current_output_count().is_some_and(|n| n > 1) {
        return Err(crate::runtime_error::semantic_error(
            "backgroundPool:TooManyOutputs",
            "backgroundPool returns one pool",
        ));
    }
    let context = active_context("backgroundPool")?;
    context
        .execution()
        .background_pool()
        .map(|snapshot| Value::Pool(snapshot.into()))
        .map_err(|error| {
            crate::build_runtime_error(format!("backgroundPool: {error}"))
                .with_builtin("backgroundPool")
                .with_identifier("RunMat:backgroundPool:ExecutionService")
                .build()
        })
}

#[runtime_builtin(
    name = "gcp",
    binding_variant = "default",
    builtin_path = "crate::builtins::parallel::pool"
)]
async fn gcp_builtin(arguments: crate::call::BuiltinArguments) -> crate::BuiltinResult<Value> {
    crate::parallel::pool::current(&active_context("gcp")?, arguments.view())
}

#[runtime_builtin(
    name = "parcluster",
    binding_variant = "default",
    builtin_path = "crate::builtins::parallel::pool"
)]
async fn parcluster_builtin(
    arguments: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    crate::parallel::cluster::select(&active_context("parcluster")?, arguments.view()).await
}

fn scheduler_cluster(
    name: &'static str,
    kind: runmat_execution::BatchScheduler,
) -> crate::BuiltinResult<Value> {
    let runtime = active_context(name)?;
    crate::parallel::cluster::require_local_jobs(&runtime)?;
    let settings = crate::parallel::cluster::profiles::ProfileSettings {
        scheduler: Some(kind),
        ..Default::default()
    };
    crate::parallel::cluster::class::create(&runtime, settings.cluster_type(), &settings)
}

#[runtime_builtin(
    name = "parallel.cluster.Generic",
    binding_variant = "default",
    builtin_path = "crate::builtins::parallel::pool"
)]
async fn generic_cluster_builtin() -> crate::BuiltinResult<Value> {
    scheduler_cluster(
        "parallel.cluster.Generic",
        runmat_execution::BatchScheduler::Generic,
    )
}

#[runtime_builtin(
    name = "parallel.cluster.Slurm",
    binding_variant = "default",
    builtin_path = "crate::builtins::parallel::pool"
)]
async fn slurm_cluster_builtin() -> crate::BuiltinResult<Value> {
    scheduler_cluster(
        "parallel.cluster.Slurm",
        runmat_execution::BatchScheduler::Slurm,
    )
}

/// The save calls return no output; `x = saveProfile(c)` is an error.
fn no_outputs(builtin: &str) -> crate::BuiltinResult<Value> {
    if crate::output_count::current_output_count().is_some_and(|count| count > 0) {
        return Err(crate::runtime_error::semantic_error(
            &format!("RunMat:{builtin}:TooManyOutputs"),
            format!("{builtin} returns no outputs"),
        ));
    }
    Ok(Value::Num(0.0))
}

fn char_value(text: &str) -> Value {
    Value::CharArray(runmat_value::CharArray::new_row(text))
}

fn profile_name(builtin: &str, value: &Value) -> crate::BuiltinResult<String> {
    String::try_from(value)
        .ok()
        .filter(|name| !name.is_empty())
        .ok_or_else(|| {
            crate::runtime_error::semantic_error(
                &format!("RunMat:{builtin}:InvalidProfile"),
                format!("{builtin}: the profile name must be nonempty scalar text"),
            )
        })
}

#[runtime_builtin(
    name = "parallel.importProfile",
    binding_variant = "default",
    requested_outputs = true,
    builtin_path = "crate::builtins::parallel::pool"
)]
async fn import_profile_builtin(
    requested_outputs: Option<usize>,
    path: Value,
) -> crate::BuiltinResult<Value> {
    if requested_outputs.is_some_and(|count| count > 1) {
        return Err(crate::runtime_error::semantic_error(
            "RunMat:parallel:TooManyOutputs",
            "parallel.importProfile returns one profile name",
        ));
    }
    let name = profile_name("parallel.importProfile", &path)?;
    let context = active_context("parallel.importProfile")?;
    let saved =
        crate::parallel::cluster::profiles::import(&context, std::path::Path::new(&name)).await?;
    Ok(char_value(&saved))
}

#[runtime_builtin(
    name = "parallel.listProfiles",
    binding_variant = "default",
    requested_outputs = true,
    builtin_path = "crate::builtins::parallel::pool"
)]
async fn list_profiles_builtin(requested_outputs: Option<usize>) -> crate::BuiltinResult<Value> {
    if requested_outputs.is_some_and(|count| count > 2) {
        return Err(crate::runtime_error::semantic_error(
            "RunMat:parallel:TooManyOutputs",
            "parallel.listProfiles returns at most two outputs",
        ));
    }
    let context = active_context("parallel.listProfiles")?;
    let (names, default) = crate::parallel::cluster::profiles::list_profiles(&context).await?;
    let count = names.len();
    let names = Value::Cell(
        runmat_value::CellArray::new(names.iter().map(|n| char_value(n)).collect(), 1, count)
            .map_err(|e| crate::runtime_error::semantic_error("RunMat:parallel:ProfileList", e))?,
    );
    Ok(if requested_outputs == Some(2) {
        Value::output_list(vec![names, char_value(&default)])
    } else {
        names
    })
}

/// `profile = parallel.defaultProfile` and
/// `oldProfile = parallel.defaultProfile(newProfile)` (MATLAB R2026a).
#[runtime_builtin(
    name = "parallel.defaultProfile",
    binding_variant = "default",
    builtin_path = "crate::builtins::parallel::pool"
)]
async fn default_profile_builtin(
    arguments: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    let context = active_context("parallel.defaultProfile")?;
    match arguments.len() {
        0 => {
            crate::parallel::cluster::profiles::default_profile(&context, "parallel.defaultProfile")
                .await
                .map(|name| char_value(&name))
        }
        1 => {
            let name = profile_name("parallel:defaultProfile", &arguments[0])?;
            crate::parallel::cluster::profiles::set_default_profile(&context, &name)
                .await
                .map(|previous| char_value(&previous))
        }
        _ => Err(crate::runtime_error::semantic_error(
            "RunMat:parallel:TooManyInputs",
            "parallel.defaultProfile accepts at most one profile name",
        )),
    }
}

/// `saveProfile(cluster)` (MATLAB R2026a).
#[runtime_builtin(
    name = "saveProfile",
    binding_variant = "default",
    builtin_path = "crate::builtins::parallel::pool"
)]
async fn save_profile_builtin(cluster: Value) -> crate::BuiltinResult<Value> {
    let context = active_context("saveProfile")?;
    no_outputs("saveProfile")?;
    crate::parallel::cluster::class::save(&context, "saveProfile", &cluster, None).await?;
    no_outputs("saveProfile")
}

/// `saveAsProfile(cluster, profileName)` (MATLAB R2026a).
#[runtime_builtin(
    name = "saveAsProfile",
    binding_variant = "default",
    builtin_path = "crate::builtins::parallel::pool"
)]
async fn save_as_profile_builtin(cluster: Value, profile: Value) -> crate::BuiltinResult<Value> {
    let context = active_context("saveAsProfile")?;
    let name = profile_name("saveAsProfile", &profile)?;
    no_outputs("saveAsProfile")?;
    crate::parallel::cluster::class::save(&context, "saveAsProfile", &cluster, Some(&name)).await?;
    no_outputs("saveAsProfile")
}

#[runtime_builtin(
    name = "__runmat_cluster_get_num_workers",
    binding_variant = "default",
    builtin_path = "crate::builtins::parallel::pool"
)]
async fn cluster_num_workers_builtin(cluster: Value) -> crate::BuiltinResult<Value> {
    crate::parallel::cluster::class::num_workers(&cluster)
}

#[runtime_builtin(
    name = "__runmat_cluster_get_jobs",
    binding_variant = "default",
    builtin_path = "crate::builtins::parallel::pool"
)]
async fn cluster_jobs_builtin(cluster: Value) -> crate::BuiltinResult<Value> {
    let context = active_context("parcluster")?;
    crate::parallel::cluster::class::jobs(&context, &cluster)
}

#[runtime_builtin(
    name = "__runmat_cluster_set_num_workers",
    binding_variant = "default",
    builtin_path = "crate::builtins::parallel::pool"
)]
async fn cluster_set_num_workers_builtin(
    cluster: Value,
    value: Value,
) -> crate::BuiltinResult<Value> {
    let context = active_context("parcluster")?;
    crate::parallel::cluster::class::set_num_workers(&context, cluster, &value)
}

#[runtime_builtin(
    name = "__runmat_cluster_set_num_threads",
    binding_variant = "default",
    builtin_path = "crate::builtins::parallel::pool"
)]
async fn cluster_set_num_threads_builtin(
    cluster: Value,
    value: Value,
) -> crate::BuiltinResult<Value> {
    let context = active_context("parcluster")?;
    crate::parallel::cluster::class::set_num_threads(&context, cluster, &value)
}

#[runtime_builtin(
    name = "__runmat_cluster_set_preferred_pool_num_workers",
    binding_variant = "default",
    builtin_path = "crate::builtins::parallel::pool"
)]
async fn cluster_set_preferred_pool_builtin(
    cluster: Value,
    value: Value,
) -> crate::BuiltinResult<Value> {
    let context = active_context("parcluster")?;
    crate::parallel::cluster::class::set_preferred_pool_num_workers(&context, cluster, &value)
}

#[runtime_builtin(
    name = "__runmat_cluster_set_job_storage_location",
    binding_variant = "default",
    builtin_path = "crate::builtins::parallel::pool"
)]
async fn cluster_set_job_storage_builtin(
    cluster: Value,
    value: Value,
) -> crate::BuiltinResult<Value> {
    let context = active_context("parcluster")?;
    crate::parallel::cluster::class::set_job_storage_location(&context, cluster, &value)
}

/// `job = createJob(cluster)` (MATLAB R2026a createJob).
#[runtime_builtin(
    name = "createJob",
    binding_variant = "default",
    builtin_path = "crate::builtins::parallel::pool"
)]
async fn create_job_builtin(cluster: Value) -> crate::BuiltinResult<Value> {
    let context = active_context("createJob")?;
    crate::parallel::cluster::job_group::create(&context, &cluster)
}

/// `t = createTask(job, fcn, N, {args})` (MATLAB R2026a createTask).
#[runtime_builtin(
    name = "createTask",
    binding_variant = "default",
    builtin_path = "crate::builtins::parallel::pool"
)]
async fn create_task_builtin(
    job: Value,
    function: Value,
    outputs: Value,
    arguments: Value,
) -> crate::BuiltinResult<Value> {
    let context = active_context("createTask")?;
    crate::parallel::cluster::job_group::create_task(&context, &job, function, outputs, arguments)
}

/// `submit(job)` captures task callables, so the executor lowers it.
#[runtime_builtin(
    name = "submit",
    binding_variant = "default",
    builtin_path = "crate::builtins::parallel::pool"
)]
async fn submit_builtin(_job: Value) -> crate::BuiltinResult<Value> {
    Err(crate::runtime_error::semantic_error(
        "RunMat:submit:ExecutorRequired",
        "submit must be lowered by the active executor",
    ))
}

#[runtime_builtin(
    name = "__runmat_job_get_state",
    binding_variant = "default",
    builtin_path = "crate::builtins::parallel::pool"
)]
async fn job_state_builtin(job: Value) -> crate::BuiltinResult<Value> {
    let context = active_context("createJob")?;
    crate::parallel::cluster::job_group::state(&context, &job).await
}

#[runtime_builtin(
    name = "__runmat_task_get_error",
    binding_variant = "default",
    builtin_path = "crate::builtins::parallel::pool"
)]
async fn task_error_builtin(task: Value) -> crate::BuiltinResult<Value> {
    let context = active_context("createTask")?;
    crate::parallel::cluster::job_group::task_error(&context, &task).await
}

#[runtime_builtin(
    name = "Composite",
    binding_variant = "default",
    builtin_path = "crate::builtins::parallel::pool"
)]
async fn composite_builtin(
    arguments: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    if crate::output_count::current_output_count().is_some_and(|n| n > 1) {
        return Err(crate::runtime_error::semantic_error(
            "CompositeTooManyOutputs",
            "Composite returns one output",
        ));
    }
    crate::parallel::composite::create(&active_context("Composite")?, arguments).await
}

pub(crate) fn ensure_constant_registered() {
    use crate::class_registry::declaration::{immutable_properties, register_value_class};
    use crate::execution::value_codec::{
        register_immutable_value_class, ImmutableValueClassSchema,
    };
    use runmat_types::standard::POOL_CONSTANT;
    const FIELDS: &[&str] = &["Value"];
    static SCHEMA: std::sync::Once = std::sync::Once::new();
    SCHEMA.call_once(|| {
        register_immutable_value_class(ImmutableValueClassSchema {
            class_name: POOL_CONSTANT.display_name(),
            type_identity: "runmat.parallel.pool.constant",
            schema_version: 1,
            allowed_fields: &["Value", "InitializerID"],
            required_fields: FIELDS,
            validate: |object| {
                if !object.is_class(POOL_CONSTANT)
                    || object.has_native_payload()
                    || !crate::parallel::constant::valid_fields(object)
                {
                    return Err("Invalid parallel.pool.Constant payload".into());
                }
                Ok(())
            },
        })
        .expect("unique parallel constant schema");
    });
    static CLASS: crate::class_registry::ClassRegistration =
        crate::class_registry::ClassRegistration::new(POOL_CONSTANT);
    CLASS.ensure(|| {
        register_value_class(
            POOL_CONSTANT.display_name(),
            immutable_properties(FIELDS),
            Default::default(),
        )
    });
}

#[runtime_builtin(
    name = "parallel.pool.Constant",
    context = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::parallel::pool"
)]
async fn pool_constant_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    value: Value,
) -> crate::BuiltinResult<crate::execution::RootedValue> {
    if crate::output_count::current_output_count().is_some_and(|n| n > 1) {
        return Err(crate::runtime_error::semantic_error(
            "ConstantTooManyOutputs",
            "parallel.pool.Constant returns one output",
        ));
    }
    if matches!(value, Value::Composite(_)) {
        return Err(crate::runtime_error::semantic_error(
            "ConstantWorkerInitialization",
            "This input requires initialization on each worker",
        ));
    }
    {
        let _entry = runtime.as_ref().map(crate::context::RuntimeContext::enter);
        ensure_constant_registered();
    }
    let identity = value
        .is_function_handle()
        .then(|| Value::string(uuid::Uuid::new_v4().to_string()));
    crate::execution::object::construct_object_from_borrowed_fields(
        runtime.as_ref(),
        runmat_types::standard::POOL_CONSTANT.display_name(),
        std::iter::once(("Value", &value)).chain(identity.as_ref().map(|id| ("InitializerID", id))),
    )
}

#[runtime_builtin(
    name = "parallel.pool.DataQueue",
    binding_variant = "default",
    builtin_path = "crate::builtins::parallel::pool"
)]
async fn data_queue_builtin(
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<crate::execution::RootedValue> {
    use crate::parallel::queue;
    let outputs = crate::output_count::current_output_count();
    if !matches!(args.len(), 0) || outputs.is_some_and(|n| n > 1) {
        return Err(crate::runtime_error::semantic_error(
            "RunMat:parallel:QueueArity",
            "Invalid input or output count for parallel.pool.DataQueue",
        ));
    }
    let runtime = active_context("parallel.pool.DataQueue")?;
    queue::create(&runtime, false, false)
}
#[runtime_builtin(
    name = "parallel.pool.PollableDataQueue",
    binding_variant = "default",
    builtin_path = "crate::builtins::parallel::pool"
)]
async fn pollable_queue_builtin(
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<crate::execution::RootedValue> {
    use crate::parallel::queue;
    let outputs = crate::output_count::current_output_count();
    if !matches!(args.len(), 0 | 2) || outputs.is_some_and(|n| n > 1) {
        return Err(crate::runtime_error::semantic_error(
            "RunMat:parallel:QueueArity",
            "Invalid input or output count for parallel.pool.PollableDataQueue",
        ));
    }
    let runtime = active_context("parallel.pool.PollableDataQueue")?;
    let any = if args.is_empty() {
        false
    } else {
        let name = String::try_from(&args[0]).map_err(queue_argument_error)?;
        let destination = String::try_from(&args[1]).map_err(queue_argument_error)?;
        if !name.eq_ignore_ascii_case("Destination") {
            return Err(queue_argument_error("expected Destination"));
        }
        match destination.to_ascii_lowercase().as_str() {
            "creator" => false,
            "any" => true,
            _ => return Err(queue_argument_error("expected creator or any")),
        }
    };
    queue::create(&runtime, true, any)
}
#[runtime_builtin(
    name = "send",
    binding_variant = "default",
    builtin_path = "crate::builtins::parallel::pool"
)]
async fn queue_send_builtin(
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<crate::execution::RootedValue> {
    use crate::parallel::queue;
    let outputs = crate::output_count::current_output_count();
    if !matches!(args.len(), 2) || outputs.is_some_and(|n| n > 0) {
        return Err(crate::runtime_error::semantic_error(
            "RunMat:parallel:QueueArity",
            "Invalid input or output count for send",
        ));
    }
    let runtime = active_context("send")?;
    queue::send(&runtime, &args[0], &args[1]).await?;
    crate::execution::RootedValue::in_optional_context(Value::Num(0.0), Some(&runtime))
}
#[runtime_builtin(
    name = "poll",
    binding_variant = "default",
    builtin_path = "crate::builtins::parallel::pool"
)]
async fn queue_poll_builtin(
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<crate::execution::RootedValue> {
    use crate::parallel::queue;
    let outputs = crate::output_count::current_output_count();
    if !matches!(args.len(), 1 | 2) || outputs.is_some_and(|n| n > 2) {
        return Err(crate::runtime_error::semantic_error(
            "RunMat:parallel:QueueArity",
            "Invalid input or output count for poll",
        ));
    }
    let runtime = active_context("poll")?;
    let seconds = if let Some(timeout) = args.get(1) {
        crate::builtins::common::tensor::scalar_f64_from_host_value(timeout)
            .map_err(queue_argument_error)?
            .ok_or_else(|| queue_argument_error("expected scalar timeout"))?
    } else {
        0.0
    };
    queue::poll(&runtime, &args[0], seconds, outputs == Some(2)).await
}
#[runtime_builtin(
    name = "afterEach",
    binding_variant = "default",
    builtin_path = "crate::builtins::parallel::pool"
)]
async fn queue_after_each_builtin(
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<crate::execution::RootedValue> {
    use crate::parallel::queue;
    let outputs = crate::output_count::current_output_count();
    if !matches!(args.len(), 2) || outputs.is_some_and(|n| n > 1) {
        return Err(crate::runtime_error::semantic_error(
            "RunMat:parallel:QueueArity",
            "Invalid input or output count for afterEach",
        ));
    }
    let runtime = active_context("afterEach")?;
    queue::listen(&runtime, &args[0], &args[1]).await
}
fn queue_argument_error(message: impl ToString) -> crate::RuntimeError {
    crate::runtime_error::semantic_error("RunMat:parallel:QueueArgument", message.to_string())
}

#[runtime_builtin(
    name = "getCurrentValueStore",
    binding_variant = "default",
    builtin_path = "crate::builtins::parallel::pool"
)]
async fn store_current_builtin(
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<crate::execution::RootedValue> {
    if !args.is_empty() || crate::output_count::current_output_count().is_some_and(|n| n > 1) {
        return Err(crate::runtime_error::semantic_error(
            "RunMat:parallel:StoreArity",
            "Expected store = getCurrentValueStore()",
        ));
    }
    let runtime = active_context("getCurrentValueStore")?;
    if runtime.execution_assignment().is_none() {
        return crate::execution::RootedValue::in_optional_context(
            Value::Tensor(runmat_value::Tensor::zeros(vec![0, 0])),
            Some(&runtime),
        );
    }
    crate::parallel::queue::current_store(&runtime).await
}
#[runtime_builtin(
    name = "parallel.ValueStore.subsref",
    binding_variant = "default",
    builtin_path = "crate::builtins::parallel::pool"
)]
async fn store_subsref_builtin(
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<crate::execution::RootedValue> {
    if args.len() != 2 || crate::output_count::current_output_count().is_some_and(|n| n > 1) {
        return Err(crate::runtime_error::semantic_error(
            "RunMat:parallel:StoreArity",
            "Expected value = store(key)",
        ));
    }
    let runtime = active_context("parallel.ValueStore.subsref")?;
    crate::parallel::queue::store_call(&runtime, "subsref", args).await
}
#[runtime_builtin(
    name = "parallel.ValueStore.subsasgn",
    binding_variant = "default",
    builtin_path = "crate::builtins::parallel::pool"
)]
async fn store_subsasgn_builtin(
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<crate::execution::RootedValue> {
    if args.len() != 3 || crate::output_count::current_output_count().is_some_and(|n| n > 1) {
        return Err(crate::runtime_error::semantic_error(
            "RunMat:parallel:StoreArity",
            "Expected store(key) = value",
        ));
    }
    let runtime = active_context("parallel.ValueStore.subsasgn")?;
    crate::parallel::queue::store_call(&runtime, "subsasgn", args).await
}
#[runtime_builtin(
    name = "parallel.ValueStore.get",
    binding_variant = "default",
    builtin_path = "crate::builtins::parallel::pool"
)]
async fn store_get_builtin(
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<crate::execution::RootedValue> {
    if args.len() != 2 || crate::output_count::current_output_count().is_some_and(|n| n > 1) {
        return Err(crate::runtime_error::semantic_error(
            "RunMat:parallel:StoreArity",
            "Expected value = get(store,key)",
        ));
    }
    let runtime = active_context("parallel.ValueStore.get")?;
    crate::parallel::queue::store_call(&runtime, "get", args).await
}
#[runtime_builtin(
    name = "parallel.ValueStore.put",
    binding_variant = "default",
    builtin_path = "crate::builtins::parallel::pool"
)]
async fn store_put_builtin(
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<crate::execution::RootedValue> {
    if args.len() != 3 || crate::output_count::current_output_count().is_some_and(|n| n > 0) {
        return Err(crate::runtime_error::semantic_error(
            "RunMat:parallel:StoreArity",
            "Expected put(store,key,value)",
        ));
    }
    let runtime = active_context("parallel.ValueStore.put")?;
    crate::parallel::queue::store_call(&runtime, "put", args).await
}
#[runtime_builtin(
    name = "parallel.ValueStore.keys",
    binding_variant = "default",
    builtin_path = "crate::builtins::parallel::pool"
)]
async fn store_keys_builtin(
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<crate::execution::RootedValue> {
    if args.len() != 1 || crate::output_count::current_output_count().is_some_and(|n| n > 1) {
        return Err(crate::runtime_error::semantic_error(
            "RunMat:parallel:StoreArity",
            "Expected names = keys(store)",
        ));
    }
    let runtime = active_context("parallel.ValueStore.keys")?;
    crate::parallel::queue::store_call(&runtime, "keys", args).await
}
#[runtime_builtin(
    name = "parallel.ValueStore.isKey",
    binding_variant = "default",
    builtin_path = "crate::builtins::parallel::pool"
)]
async fn store_iskey_builtin(
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<crate::execution::RootedValue> {
    if args.len() != 2 || crate::output_count::current_output_count().is_some_and(|n| n > 1) {
        return Err(crate::runtime_error::semantic_error(
            "RunMat:parallel:StoreArity",
            "Expected tf = isKey(store,key)",
        ));
    }
    let runtime = active_context("parallel.ValueStore.isKey")?;
    crate::parallel::queue::store_call(&runtime, "isKey", args).await
}
#[runtime_builtin(
    name = "parallel.ValueStore.remove",
    binding_variant = "default",
    builtin_path = "crate::builtins::parallel::pool"
)]
async fn store_remove_builtin(
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<crate::execution::RootedValue> {
    if args.len() != 2 || crate::output_count::current_output_count().is_some_and(|n| n > 0) {
        return Err(crate::runtime_error::semantic_error(
            "RunMat:parallel:StoreArity",
            "Expected remove(store,key)",
        ));
    }
    let runtime = active_context("parallel.ValueStore.remove")?;
    crate::parallel::queue::store_call(&runtime, "remove", args).await
}
