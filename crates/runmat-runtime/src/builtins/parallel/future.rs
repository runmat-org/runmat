use runmat_macros::runtime_builtin;
use runmat_value::Value;

fn lowering_error(name: &str) -> crate::RuntimeError {
    crate::build_runtime_error(format!(
        "{name}: this call must be lowered by an execution-capable RunMat executor"
    ))
    .with_builtin(name)
    .with_identifier("RunMat:parallel:LoweringRequired")
    .build()
}

#[runtime_builtin(
    name = "parfeval",
    binding_variant = "default",
    builtin_path = "crate::builtins::parallel::future"
)]
async fn parfeval_builtin(
    _arguments: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    Err(lowering_error("parfeval"))
}

#[runtime_builtin(
    name = "parfevalOnAll",
    binding_variant = "default",
    builtin_path = "crate::builtins::parallel::future"
)]
async fn parfeval_on_all_builtin(
    _arguments: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    Err(lowering_error("parfevalOnAll"))
}

#[runtime_builtin(
    name = "fetchOutputs",
    binding_variant = "default",
    builtin_path = "crate::builtins::parallel::future"
)]
async fn fetch_outputs_builtin(_future: Value) -> crate::BuiltinResult<Value> {
    if crate::parallel::cluster::job_group::is_job(&_future) {
        let context =
            crate::context::legacy::active().ok_or_else(|| lowering_error("fetchOutputs"))?;
        return crate::parallel::cluster::job_group::fetch(&context, &_future).await;
    }
    if matches!(_future, Value::Job(_)) {
        let context =
            crate::context::legacy::active().ok_or_else(|| lowering_error("fetchOutputs"))?;
        return crate::parallel::cluster::fetch(&context, _future).await;
    }
    Err(lowering_error("fetchOutputs"))
}

#[runtime_builtin(
    name = "batch",
    binding_variant = "default",
    builtin_path = "crate::builtins::parallel::future"
)]
async fn batch_builtin(_arguments: crate::call::BuiltinArguments) -> crate::BuiltinResult<Value> {
    Err(lowering_error("batch"))
}

#[runtime_builtin(
    name = "wait",
    binding_variant = "default",
    builtin_path = "crate::builtins::parallel::future"
)]
async fn wait_builtin(
    job: Value,
    options: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    if options.len() > 2 {
        return Err(crate::runtime_error::semantic_error(
            "RunMat:wait:UnsupportedOptions",
            "wait accepts a scalar job, optional state and optional timeout",
        ));
    }
    let context = crate::context::legacy::active().ok_or_else(|| lowering_error("wait"))?;
    let output_count = crate::output_count::current_output_count_in(Some(&context)).unwrap_or(0);
    if output_count > usize::from(options.len() == 2) {
        return Err(crate::runtime_error::semantic_error(
            "RunMat:wait:TooManyOutputs",
            "only wait(job,state,timeout) returns one logical output",
        ));
    }
    let job_group = crate::parallel::cluster::job_group::is_job(&job);
    if options.is_empty() {
        if job_group {
            crate::parallel::cluster::job_group::wait(&context, &job, None, None).await?;
            return crate::aggregate::structure::operations::empty_numeric_in_context(Some(
                &context,
            ));
        }
        return crate::parallel::cluster::wait(&context, job).await;
    }
    let state = options.first().expect("state option");
    if !matches!(
        state,
        Value::String(_) | Value::StringArray(_) | Value::CharArray(_)
    ) {
        return Err(crate::runtime_error::semantic_error(
            "RunMat:wait:InvalidState",
            "job state must be scalar text",
        ));
    }
    let historical = if wait_state_equals(state, "queued") {
        Some(crate::execution::HistoricalJobState::Queued)
    } else if wait_state_equals(state, "running") {
        Some(crate::execution::HistoricalJobState::Running)
    } else if wait_state_equals(state, "finished") {
        None
    } else {
        return Err(crate::runtime_error::semantic_error(
            "RunMat:wait:InvalidState",
            "job state must be nonmissing scalar text naming queued, running or finished",
        ));
    };
    let timeout = options
        .get(1)
        .map(|value| {
            if !matches!(value, Value::Int(_) | Value::Num(_) | Value::Tensor(_)) {
                return Err(crate::runtime_error::semantic_error(
                    "RunMat:wait:InvalidTimeout",
                    "timeout must be a nonnegative finite scalar integer in seconds",
                ));
            }
            let seconds = f64::try_from(value).map_err(|_| {
                crate::runtime_error::semantic_error(
                    "RunMat:wait:InvalidTimeout",
                    "timeout must be scalar numeric seconds",
                )
            })?;
            if !seconds.is_finite() || seconds < 0.0 || seconds.fract() != 0.0 {
                return Err(crate::runtime_error::semantic_error(
                    "RunMat:wait:InvalidTimeout",
                    "timeout must be a nonnegative finite scalar integer in seconds",
                ));
            }
            let duration = std::time::Duration::try_from_secs_f64(seconds).map_err(|_| {
                crate::runtime_error::semantic_error(
                    "RunMat:wait:InvalidTimeout",
                    "timeout exceeds this host's duration range",
                )
            })?;
            #[cfg(not(target_arch = "wasm32"))]
            if runmat_time::Instant::now().checked_add(duration).is_none() {
                return Err(crate::runtime_error::semantic_error(
                    "RunMat:wait:InvalidTimeout",
                    "timeout exceeds this host's monotonic clock range",
                ));
            }
            Ok(duration)
        })
        .transpose()?;
    let finished = match historical {
        _ if job_group => {
            crate::parallel::cluster::job_group::wait(&context, &job, historical, timeout).await?
        }
        Some(state) => {
            crate::parallel::cluster::wait_historical(&context, &job, state, timeout).await?
        }
        None => crate::parallel::cluster::wait_finished(&context, &job, timeout).await?,
    };
    if timeout.is_some() {
        Ok(Value::Bool(finished))
    } else {
        crate::aggregate::structure::operations::empty_numeric_in_context(Some(&context))
    }
}

// The only accepted state names are fixed ASCII words. Compare their existing
// UTF-8/UTF-16 backing directly; no temporary text owner needs allocation.
fn wait_state_equals(value: &Value, expected: &str) -> bool {
    match value {
        Value::String(text) => text.as_str() == Some(expected),
        Value::StringArray(array) if array.data().len() == 1 => {
            array.data()[0].as_str() == Some(expected)
        }
        Value::CharArray(array)
            if array.rows == 1
                && crate::builtins::common::shape::effective_rank(&array.shape) <= 2
                && array.validate_layout().is_ok() =>
        {
            array
                .data()
                .iter()
                .map(|unit| unit.raw())
                .eq(expected.encode_utf16())
        }
        _ => false,
    }
}

#[runtime_builtin(
    name = "fetchNext",
    binding_variant = "default",
    builtin_path = "crate::builtins::parallel::future"
)]
async fn fetch_next_builtin(
    _futures: Value,
    _rest: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    Err(lowering_error("fetchNext"))
}
