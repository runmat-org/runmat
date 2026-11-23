//! MATLAB batch-job adapter over the session's durable execution service.
use crate::context::RuntimeContext;
use crate::{BuiltinResult, RuntimeError};
use runmat_execution::ExecutionHandleState;
use runmat_value::{CellArray, UnboundedObjectBuilder, Value};

const CLUSTER_CLASS: runmat_types::StaticClassIdentity =
    runmat_types::StaticClassIdentity::new("parallel.cluster.Local");
const SCOPE: &str = "__runmat_execution_scope";
const JOB_CLASS: runmat_types::StaticClassIdentity =
    runmat_types::StaticClassIdentity::new("parallel.job.CJSIndependentJob");
const REMOTE_CLUSTER_CLASS: runmat_types::StaticClassIdentity =
    runmat_types::StaticClassIdentity::new("parallel.cluster.Generic");
const REMOTE_TARGET: &str = "__runmat_remote_cluster_selection";
const REMOTE_PROFILE: &str = "__runmat_remote_cluster_profile";

pub enum BatchJobTarget {
    Local,
    Remote(String),
}

pub async fn select(
    context: &RuntimeContext,
    arguments: crate::call::FunctionArgumentView<'_>,
) -> BuiltinResult<Value> {
    if arguments.len() > 1 {
        return local(context, arguments);
    }
    let Some(value) = arguments.first() else {
        return local(context, arguments);
    };
    let profile = String::try_from(value).map_err(|_| {
        error(
            "RunMat:parcluster:InvalidProfile",
            "cluster profile must be scalar text",
        )
    })?;
    if matches!(profile.to_ascii_lowercase().as_str(), "local" | "processes") {
        return local(context, arguments);
    }
    if !context.execution().supports_remote_jobs() {
        return Err(error(
            "RunMat:parcluster:UnsupportedProfile",
            "this host has no remote cluster transport",
        ));
    }
    let selected = context
        .execution()
        .resolve_remote_cluster_in_context(&profile, context)
        .map_err(|error| error.into_runtime_error())?
        .await
        .map_err(|error| error.into_runtime_error())?;
    let mut cluster = UnboundedObjectBuilder::new(REMOTE_CLUSTER_CLASS.to_string());
    cluster.insert("Profile".into(), Value::string(selected.profile.clone()));
    cluster.insert(REMOTE_PROFILE.into(), Value::string(selected.profile));
    cluster.insert(
        SCOPE.into(),
        Value::string(context.execution().scope_id().to_string()),
    );
    cluster.insert(REMOTE_TARGET.into(), Value::string(selected.token));
    Ok(Value::Object(cluster.finish()))
}

fn error(identifier: &str, message: impl Into<String>) -> RuntimeError {
    crate::runtime_error::semantic_error(identifier, message)
}

pub fn local(
    context: &RuntimeContext,
    arguments: crate::call::FunctionArgumentView<'_>,
) -> BuiltinResult<Value> {
    if arguments.len() > 1 {
        return Err(error(
            "RunMat:parcluster:InvalidInput",
            "parcluster accepts at most one local profile name",
        ));
    }
    if let Some(value) = arguments.first() {
        let name = String::try_from(value).map_err(|_| {
            error(
                "RunMat:parcluster:InvalidProfile",
                "cluster profile must be scalar text",
            )
        })?;
        if !matches!(name.to_ascii_lowercase().as_str(), "local" | "processes") {
            return Err(error("RunMat:parcluster:UnsupportedProfile",
                "parcluster currently supports only the local Processes supervisor; remote and saved MATLAB profiles are not supported"));
        }
    }
    require_local_jobs(context)?;
    Ok(local_for_scope(
        context.execution().scope_id(),
        context.execution().local_cluster_capacity(),
    ))
}

/// Project a scheduler-owned local association without granting submission
/// privileges. `job_target` still checks the invoking service and scope.
/// The properties follow the MathWorks parallel.Cluster reference; capacity
/// comes from the issuing execution service. `Jobs` is read live through
/// [`load_member`].
pub(super) fn local_for_scope(
    scope: runmat_execution::ExecutionScopeId,
    capacity: Option<crate::execution::LocalClusterCapacity>,
) -> Value {
    let mut cluster = UnboundedObjectBuilder::new(CLUSTER_CLASS.to_string());
    cluster.insert("Profile".into(), Value::string("Processes"));
    cluster.insert("Type".into(), Value::string("local"));
    cluster.insert("Modified".into(), Value::Bool(false));
    cluster.insert("Host".into(), Value::string(host_name()));
    cluster.insert(
        "OperatingSystem".into(),
        Value::string(operating_system_name()),
    );
    cluster.insert("RequiresOnlineLicensing".into(), Value::Bool(false));
    cluster.insert("LicenseNumber".into(), Value::string(""));
    cluster.insert("UserData".into(), empty_double());
    if let Some(capacity) = capacity {
        cluster.insert(
            "NumWorkers".into(),
            Value::Num(f64::from(capacity.num_workers)),
        );
        cluster.insert(
            "PreferredPoolNumWorkers".into(),
            Value::Num(f64::from(capacity.num_workers)),
        );
        cluster.insert(
            "NumThreads".into(),
            Value::Num(f64::from(capacity.num_threads)),
        );
        cluster.insert(
            "JobStorageLocation".into(),
            Value::string(capacity.job_storage_location.unwrap_or_default()),
        );
    }
    cluster.insert(SCOPE.into(), Value::string(scope.to_string()));
    Value::Object(cluster.finish())
}

fn empty_double() -> Value {
    empty(vec![0, 0])
}

fn empty(shape: Vec<usize>) -> Value {
    Value::Tensor(runmat_value::Tensor::new(Vec::new(), shape).expect("empty shape is valid"))
}

fn host_name() -> String {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let name = gethostname::gethostname();
        if !name.is_empty() {
            return name.to_string_lossy().into_owned();
        }
    }
    "localhost".into()
}

/// MATLAB reports `unix`, `windows` or `mixed`; macOS and Linux are `unix`.
fn operating_system_name() -> &'static str {
    if cfg!(target_os = "windows") {
        "windows"
    } else {
        "unix"
    }
}

/// Read a live local cluster property. `Jobs` lists the jobs this session
/// submitted to the cluster, in submission order.
pub(super) fn load_member(
    context: &RuntimeContext,
    value: &Value,
    property: &str,
) -> Option<BuiltinResult<Value>> {
    let Value::Object(object) = value else {
        return None;
    };
    if !object.class_name().is(CLUSTER_CLASS) || !property.eq_ignore_ascii_case("Jobs") {
        return None;
    }
    if object.properties().get(SCOPE)
        != Some(&Value::string(context.execution().scope_id().to_string()))
    {
        return Some(Ok(empty(vec![0, 1])));
    }
    let jobs = context.execution().local_cluster_jobs();
    Some(match jobs.len() {
        0 => Ok(empty(vec![0, 1])),
        1 => Ok(Value::Job(jobs.into_iter().next().expect("one job").into())),
        count => runmat_value::ObjectArray::new(
            JOB_CLASS.to_string(),
            jobs.into_iter().map(|job| Value::Job(job.into())).collect(),
            vec![count, 1],
        )
        .map(Value::ObjectArray)
        .map_err(|cause| error("RunMat:parcluster:JobsUnavailable", cause)),
    })
}

pub fn is_cluster(value: &Value) -> bool {
    matches!(value, Value::Object(object) if object.class_name().is(CLUSTER_CLASS) || object.class_name().is(REMOTE_CLUSTER_CLASS))
}

pub fn job_target(context: &RuntimeContext, value: &Value) -> BuiltinResult<BatchJobTarget> {
    if let Value::Object(object) = value {
        if object.class_name().is(REMOTE_CLUSTER_CLASS)
            && object.properties().get(SCOPE)
                == Some(&Value::string(context.execution().scope_id().to_string()))
            && object.properties().get("Profile") == object.properties().get(REMOTE_PROFILE)
        {
            if let Some(token) = object
                .properties()
                .get(REMOTE_TARGET)
                .and_then(|value| String::try_from(value).ok())
            {
                return Ok(BatchJobTarget::Remote(token));
            }
        }
    }
    validate(context, value)?;
    Ok(BatchJobTarget::Local)
}

pub fn validate(context: &RuntimeContext, value: &Value) -> BuiltinResult<()> {
    require_local_jobs(context)?;
    match value {
        Value::Object(object) if object.class_name().is(CLUSTER_CLASS)
            && object.properties().get(SCOPE) == Some(&Value::string(context.execution().scope_id().to_string()))
            && object.properties().get("Profile") == Some(&Value::string("Processes")) => Ok(()),
        _ => Err(error("RunMat:batch:InvalidCluster", "batch cluster must belong to the current execution session and retain its Processes profile")),
    }
}

pub fn require_local_jobs(context: &RuntimeContext) -> BuiltinResult<()> {
    if context.execution().supports_local_jobs() {
        Ok(())
    } else {
        Err(error(
            "RunMat:parallel:DurableJobsUnavailable",
            "this execution host does not provide the local durable-job supervisor",
        ))
    }
}

pub async fn wait(context: &RuntimeContext, job: Value) -> BuiltinResult<Value> {
    wait_terminal(context, &job, false).await?;
    crate::aggregate::structure::operations::empty_numeric_in_context(Some(context))
}

/// A timeout retires only this client wait future, never the submitted job.
pub async fn wait_finished(
    context: &RuntimeContext,
    job: &Value,
    timeout: Option<std::time::Duration>,
) -> BuiltinResult<bool> {
    if timeout.is_some_and(|duration| duration.is_zero()) {
        let Value::Job(handle) = job else {
            return Err(error(
                "RunMat:wait:InvalidJob",
                "wait accepts one scalar batch job",
            ));
        };
        let inspection = async {
            context
                .execution()
                .inspect_job_in_context(handle, context)
                .map_err(|failure| failure.into_runtime_error())?
                .await
                .map_err(|failure| failure.into_runtime_error())
        };
        return match observe_once(context, inspection).await? {
            Some(snapshot) => terminal_for_wait(snapshot.state, true),
            None => Ok(false),
        };
    }
    wait_with_deadline(context, wait_terminal(context, job, true), timeout).await
}

pub async fn wait_historical(
    context: &RuntimeContext,
    job: &Value,
    state: crate::execution::HistoricalJobState,
    timeout: Option<std::time::Duration>,
) -> BuiltinResult<bool> {
    let Value::Job(handle) = job else {
        return Err(error(
            "RunMat:wait:InvalidJob",
            "wait accepts one scalar batch job",
        ));
    };
    let once = timeout.is_some_and(|duration| duration.is_zero());
    let observing = async {
        context
            .execution()
            .wait_for_job_state_in_context(handle, state, once, context)
            .map_err(|failure| failure.into_runtime_error())?
            .await
            .map_err(|failure| failure.into_runtime_error())
    };
    if once {
        return observe_once(context, observing)
            .await
            .map(|result| result.unwrap_or(false));
    }
    wait_with_deadline(
        context,
        async {
            if observing.await? {
                Ok(())
            } else {
                Err(error(
                    "RunMat:wait:StateNotReached",
                    "the issuing state waiter returned before observing the requested state",
                ))
            }
        },
        timeout,
    )
    .await
}

async fn observe_once<T>(
    context: &RuntimeContext,
    observing: impl std::future::Future<Output = BuiltinResult<T>>,
) -> BuiltinResult<Option<T>> {
    let mut observing = std::pin::pin!(observing);
    std::future::poll_fn(|poll| {
        if context.is_cancelled() {
            return std::task::Poll::Ready(Err(
                crate::execution::ExecutionServiceError::Cancelled.into_runtime_error()
            ));
        }
        let observed = std::future::Future::poll(observing.as_mut(), poll);
        if context.is_cancelled() {
            return std::task::Poll::Ready(Err(
                crate::execution::ExecutionServiceError::Cancelled.into_runtime_error()
            ));
        }
        std::task::Poll::Ready(match observed {
            std::task::Poll::Ready(completed) => completed.map(Some),
            std::task::Poll::Pending => Ok(None),
        })
    })
    .await
}

async fn wait_with_deadline(
    context: &RuntimeContext,
    waiting: impl std::future::Future<Output = BuiltinResult<()>>,
    timeout: Option<std::time::Duration>,
) -> BuiltinResult<bool> {
    let Some(timeout) = timeout else {
        return waiting.await.map(|()| true);
    };
    if timeout.is_zero() {
        return observe_once(context, waiting)
            .await
            .map(|observed| observed.is_some());
    }
    crate::context::host_allocation::require_unbounded_workspace(
        Some(context),
        "wait",
        "timed job wait race does not yet have a finite control-allocation plan",
    )?;
    let waiting = Box::pin(waiting);
    let timing = context.service_ports().timing()?;
    let deadline = timing
        .monotonic_elapsed()
        .checked_add(timeout)
        .ok_or_else(|| {
            error(
                "RunMat:wait:InvalidTimeout",
                "timeout exceeds the selected timing service's monotonic range",
            )
        })?;
    let expired = Box::pin(async move {
        // A cold sleep starts only when polled. Include preparation/inspection
        // time in the same selected clock domain before scheduling its remainder.
        let remaining = deadline.saturating_sub(timing.monotonic_elapsed());
        timing.sleep(remaining).await
    });
    context
        .cpu_cooperation()
        .await_cancellable(async move {
            match futures::future::select(waiting, expired).await {
                futures::future::Either::Left((finished, _sleep)) => finished.map(|()| true),
                futures::future::Either::Right((elapsed, _waiting)) => elapsed.map(|()| false),
            }
        })
        .await
        .map_err(crate::execution::ExecutionServiceError::into_runtime_error)?
}

fn terminal_for_wait(state: ExecutionHandleState, require_finished: bool) -> BuiltinResult<bool> {
    match state {
        ExecutionHandleState::Finished | ExecutionHandleState::Cancelled => Ok(true),
        ExecutionHandleState::Failed if require_finished => Err(error("RunMat:wait:JobFailed", "the scheduler reported a failed job rather than a finished task; inspect the job before retrying")),
        ExecutionHandleState::Failed => Ok(true),
        _ => Ok(false),
    }
}

async fn wait_terminal(
    context: &RuntimeContext,
    job: &Value,
    require_finished: bool,
) -> BuiltinResult<()> {
    let Value::Job(handle) = job else {
        return Err(error(
            "RunMat:wait:InvalidJob",
            "wait accepts one scalar batch job",
        ));
    };
    loop {
        let state = context
            .execution()
            .inspect_job_in_context(handle, context)
            .map_err(|error| error.into_runtime_error())?
            .await
            .map_err(|error| error.into_runtime_error())?
            .state;
        if terminal_for_wait(state, require_finished)? {
            return Ok(());
        }
        if let Err(failure) = wait_progress(context, job).await {
            if context.is_cancelled() {
                return Err(failure);
            }
            let state = context
                .execution()
                .inspect_job_in_context(handle, context)
                .map_err(|error| error.into_runtime_error())?
                .await
                .map_err(|error| error.into_runtime_error())?
                .state;
            // The issuing progress owner may already have returned the exact
            // scheduler/transport failure, including its selected source.
            // A coarse failed snapshot must not replace that specific error
            // with JobFailed. Plain waits keep their terminal-state behavior.
            if require_finished && state == ExecutionHandleState::Failed {
                return Err(failure);
            }
            if !terminal_for_wait(state, require_finished)? {
                return Err(failure);
            }
            return Ok(());
        }
    }
}

async fn wait_progress(context: &RuntimeContext, job: &Value) -> BuiltinResult<()> {
    let waiting = context
        .execution()
        .wait_pending(job, context)
        .map_err(|error| error.into_runtime_error())?
        .ok_or_else(|| {
            error(
                "RunMat:wait:ProgressUnavailable",
                "the execution host cannot wait for durable-job progress",
            )
        })?;
    waiting.await.map_err(|error| error.into_runtime_error())
}

async fn completed(
    context: &RuntimeContext,
    job: Value,
) -> BuiltinResult<crate::execution::RootedValueSequence> {
    loop {
        match context
            .execution()
            .begin_await_in_context(job.clone(), context)
            .map_err(|error| error.into_runtime_error())?
        {
            crate::execution::AwaitAction::Completed(outputs) => return Ok(outputs),
            crate::execution::AwaitAction::Pending(value) => {
                wait_progress(context, &value).await?;
            }
            _ => {
                return Err(error(
                    "RunMat:wait:InvalidJob",
                    "the execution service did not recognize this durable job",
                ))
            }
        }
    }
}

pub async fn fetch(context: &RuntimeContext, job: Value) -> BuiltinResult<Value> {
    let Value::Job(handle) = &job else {
        return Err(error(
            "RunMat:fetchOutputs:InvalidJob",
            "fetchOutputs expects a scalar batch job",
        ));
    };
    let state = context
        .execution()
        .inspect_job_in_context(handle, context)
        .map_err(|error| error.into_runtime_error())?
        .await
        .map_err(|error| error.into_runtime_error())?
        .state;
    if matches!(
        state,
        ExecutionHandleState::Deferred
            | ExecutionHandleState::Queued
            | ExecutionHandleState::Running
    ) {
        return Err(error(
            "RunMat:fetchOutputs:JobNotFinished",
            "wait for the batch job to finish before fetching its outputs",
        ));
    }
    // Completion may still be draining console output. Preserve that service
    // owner and the original failure while awaiting publication.
    let outputs = completed(context, job).await?;
    outputs.with_owned_sequence(|sequence| {
        let count = sequence.len();
        let cell = CellArray::from_shared_storage(
            sequence.into_output_storage(),
            runmat_value::SharedShape::new_unmanaged(vec![1, count]),
        )
        .map_err(|message| error("RunMat:fetchOutputs:InvalidResult", message))?;
        Ok(Value::Cell(cell))
    })
}

#[cfg(test)]
#[path = "cluster/finite_wait_tests.rs"]
mod finite_wait_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use std::rc::Rc;

    #[test]
    fn timed_wait_retires_only_the_wait_and_preserves_completion_and_cancellation() {
        use std::cell::Cell;
        use std::time::Duration;
        let cancellation = runmat_execution::cancellation::CancellationSource::new();
        let context = RuntimeContext::with_cancellation(
            Rc::new(crate::execution::RuntimeExecutionService::new()),
            cancellation.token(),
        );
        let dropped = Rc::new(Cell::new(false));
        struct RetainedWait(Rc<Cell<bool>>);
        impl Drop for RetainedWait {
            fn drop(&mut self) {
                self.0.set(true);
            }
        }
        let retained = RetainedWait(dropped.clone());
        let unfinished = async move {
            let _retained = retained;
            std::future::pending::<BuiltinResult<()>>().await
        };
        assert!(!futures::executor::block_on(wait_with_deadline(
            &context,
            unfinished,
            Some(Duration::ZERO)
        ))
        .unwrap());
        assert!(dropped.get());
        assert!(
            !cancellation.token().is_cancelled(),
            "timeout must not cancel the job/session authority"
        );
        assert!(futures::executor::block_on(wait_with_deadline(
            &context,
            std::future::ready(Ok(())),
            Some(Duration::ZERO)
        ))
        .unwrap());
        assert!(terminal_for_wait(ExecutionHandleState::Cancelled, true).unwrap());
        assert!(terminal_for_wait(ExecutionHandleState::Failed, true).is_err());
        assert!(terminal_for_wait(ExecutionHandleState::Failed, false).unwrap());
        cancellation.cancel(runmat_execution::CancellationReason::User);
        assert!(futures::executor::block_on(wait_with_deadline(
            &context,
            std::future::pending(),
            Some(Duration::ZERO)
        ))
        .is_err());
    }

    #[test]
    fn local_cluster_requires_a_real_durable_service_and_never_creates_a_pool() {
        let context =
            RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()));
        let arguments = crate::call::BuiltinArguments::from_borrowed(&[], Some(&context)).unwrap();
        let failure = local(&context, arguments.view()).unwrap_err();
        assert!(failure.to_string().contains("durable-job supervisor"));
        assert!(context.execution().current_pool().unwrap().is_none());
    }

    #[test]
    fn unknown_profiles_are_not_reinterpreted_as_local() {
        let context =
            RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()));
        let arguments = crate::call::BuiltinArguments::from_borrowed(
            &[Value::string("remote")],
            Some(&context),
        )
        .unwrap();
        let failure = local(&context, arguments.view()).unwrap_err();
        assert!(failure
            .to_string()
            .contains("remote and saved MATLAB profiles"));
    }
}
