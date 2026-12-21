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
