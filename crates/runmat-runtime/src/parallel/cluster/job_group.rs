//! Independent jobs (MATLAB R2026a createJob, createTask, submit): a handle
//! object of class `parallel.job.CJSIndependentJob` that groups one durable
//! function job per task. `createTask` records each task's function, output
//! count and arguments; the `submit` executor intrinsic captures and submits
//! them through the session's execution service and records the task jobs
//! here. `State`, `wait` and `fetchOutputs` read those task jobs.
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

use runmat_execution::ExecutionHandleState;
use runmat_types::{MemberAccess, MemberName, MethodName};
use runmat_value::{CellArray, HandleRef, UnboundedObjectBuilder, Value};

use super::class::{method, property, publish_object};
use super::{error, SCOPE};
use crate::class_registry::{ClassRegistration, RuntimeClass};
use crate::context::RuntimeContext;
use crate::BuiltinResult;

pub(crate) const JOB_CLASS: runmat_types::StaticClassIdentity =
    runmat_types::StaticClassIdentity::new("parallel.job.CJSIndependentJob");
const TASK_CLASS: runmat_types::StaticClassIdentity =
    runmat_types::StaticClassIdentity::new("parallel.task.CJSTask");
static TASK_REGISTERED: ClassRegistration = ClassRegistration::new(TASK_CLASS);
const OWNER: &str = "__runmat_task_owner";
const ERROR_GETTER: &str = "__runmat_task_get_error";
static REGISTERED: ClassRegistration = ClassRegistration::new(JOB_CLASS);
static NEXT_JOB_ID: AtomicU64 = AtomicU64::new(1);

/// Durable task jobs (1-by-N cell of jobs), empty until `submit`.
const TASK_JOBS: &str = "__runmat_job_task_jobs";
const SUBMITTED: &str = "__runmat_job_submitted";
/// The cluster that created the job; `submit` applies its settings.
const CLUSTER: &str = "__runmat_job_cluster";
pub(crate) const STATE_GETTER: &str = "__runmat_job_get_state";

const READ_ONLY: &[&str] = &["ID", "Type", "Tasks"];

fn ensure_class() {
    TASK_REGISTERED.ensure(|| {
        let mut properties = HashMap::new();
        for name in [
            "ID",
            "Function",
            "NumOutputArguments",
            "InputArguments",
            "Error",
        ] {
            properties.insert(
                MemberName::from(name),
                property(
                    name,
                    MemberAccess::Public,
                    MemberAccess::Private,
                    name == "Error",
                ),
            );
        }
        properties.insert(
            OWNER.into(),
            property(OWNER, MemberAccess::Private, MemberAccess::Private, false),
        );
        let getter = MethodName::property_getter(&MemberName::from("Error"));
        let mut methods = HashMap::new();
        methods.insert(getter.clone(), method(getter, ERROR_GETTER));
        crate::class_registry::register_builtin_class(
            TASK_CLASS,
            RuntimeClass {
                display: None,
                name: TASK_CLASS.into(),
                parent: None,
                methods,
                properties,
                events: Default::default(),
            },
        );
    });
    REGISTERED.ensure(|| {
        let mut properties = HashMap::new();
        for name in READ_ONLY {
            properties.insert(
                MemberName::from(*name),
                property(name, MemberAccess::Public, MemberAccess::Private, false),
            );
        }
        properties.insert(
            "UserData".into(),
            property(
                "UserData",
                MemberAccess::Public,
                MemberAccess::Public,
                false,
            ),
        );
        properties.insert(
            "State".into(),
            property("State", MemberAccess::Public, MemberAccess::Private, true),
        );
        for name in [SCOPE, TASK_JOBS, SUBMITTED, CLUSTER] {
            properties.insert(
                name.into(),
                property(name, MemberAccess::Private, MemberAccess::Private, false),
            );
        }
        let state: MemberName = "State".into();
        let getter = MethodName::property_getter(&state);
        let mut methods = HashMap::new();
        methods.insert(getter.clone(), method(getter, STATE_GETTER));
        crate::class_registry::register_builtin_class(
            JOB_CLASS,
            RuntimeClass {
                display: None,
                name: JOB_CLASS.into(),
                parent: Some(runmat_types::standard::HANDLE.into()),
                methods,
                properties,
                events: Default::default(),
            },
        );
    });
}

fn empty_cell(rows: usize, cols: usize) -> BuiltinResult<Value> {
    CellArray::new(Vec::new(), rows, cols)
        .map(Value::Cell)
        .map_err(|message| error("RunMat:createJob:Allocation", message))
}

/// `createJob(cluster)`: a pending independent job on a local cluster that
/// `parcluster` returned in this session.
pub(crate) fn create(runtime: &RuntimeContext, cluster: &Value) -> BuiltinResult<Value> {
    super::require_local_jobs(runtime)?;
    if super::class::session_cluster(runtime, cluster).is_none() {
        return Err(error(
            "RunMat:createJob:InvalidCluster",
            "createJob requires a local cluster object that parcluster returned in this session",
        ));
    }
    ensure_class();
    let scope = runtime.execution().scope_id().to_string();
    let id = NEXT_JOB_ID.fetch_add(1, Ordering::Relaxed);
    let empty = Value::Tensor(
        runmat_value::Tensor::new(Vec::new(), vec![0, 0])
            .map_err(|message| error("RunMat:createJob:Allocation", message))?,
    );
    let fields: Vec<(&str, Value)> = vec![
        ("ID", Value::Num(id as f64)),
        ("Type", Value::from("independent")),
        ("Tasks", task_array(Vec::new())?),
        ("UserData", empty),
        (SCOPE, Value::from(scope.as_str())),
        (TASK_JOBS, empty_cell(1, 0)?),
        (SUBMITTED, Value::Bool(false)),
        (CLUSTER, cluster.clone()),
        (crate::HANDLE_VALID_FLAG_PROPERTY, Value::Bool(true)),
    ];
    let object = crate::execution::object::construct_object_from_borrowed_fields(
        Some(runtime),
        JOB_CLASS.display_name(),
        fields.iter().map(|(name, value)| (*name, value)),
    )?;
    object.with_owned(|object| {
        let target = runmat_gc::gc_allocate_rooted(object).map_err(|cause| {
            error(
                "RunMat:createJob:Allocation",
                format!("job allocation failed: {cause}"),
            )
        })?;
        let handle = Value::HandleObject(HandleRef {
            class_name: JOB_CLASS.into(),
            target: target.handle(),
            valid: true,
        });
        target.unroot().map_err(|cause| {
            error(
                "RunMat:createJob:Allocation",
                format!("job publication failed: {cause}"),
            )
        })?;
        Ok(handle)
    })
}

fn live_object(value: &Value) -> Option<(HandleRef, runmat_value::ObjectInstance)> {
    let Value::HandleObject(handle) = value else {
        return None;
    };
    if !handle.class_name.is(JOB_CLASS) || !handle.valid || !crate::is_handle_valid(handle) {
        return None;
    }
    runmat_gc::gc_with_value(&handle.target, |target| match target {
        Value::Object(object) if object.is_class(JOB_CLASS) => Some(object.clone()),
        _ => None,
    })
    .ok()
    .flatten()
    .map(|object| (handle.clone(), object))
}

/// A job that `createJob` returned.
pub fn is_job(value: &Value) -> bool {
    live_object(value).is_some()
}

/// A `createTask` task object (scalar or array). MATLAB copies no task
/// objects to workers, so Script and expression workspaces leave it out.
pub fn is_task(value: &Value) -> bool {
    match value {
        Value::Object(task) => task.is_class(TASK_CLASS),
        Value::ObjectArray(tasks) => tasks.class_name().is(TASK_CLASS),
        _ => false,
    }
}

fn session_job(
    runtime: &RuntimeContext,
    builtin: &str,
    value: &Value,
) -> BuiltinResult<(HandleRef, runmat_value::ObjectInstance)> {
    let scope = runtime.execution().scope_id().to_string();
    live_object(value)
        .filter(|(_, object)| object.property(SCOPE) == Some(&Value::from(scope.as_str())))
        .ok_or_else(|| {
            error(
                &format!("RunMat:{builtin}:InvalidJob"),
                format!("{builtin} requires a job that createJob returned in this session"),
            )
        })
}

fn submitted(object: &runmat_value::ObjectInstance) -> bool {
    matches!(object.property(SUBMITTED), Some(Value::Bool(true)))
}

fn task_array(tasks: Vec<Value>) -> BuiltinResult<Value> {
    runmat_value::ObjectArray::row(TASK_CLASS.to_string(), tasks)
        .map(Value::ObjectArray)
        .map_err(|message| error("RunMat:createTask:Allocation", message))
}

fn job_tasks(object: &runmat_value::ObjectInstance) -> BuiltinResult<&[Value]> {
    match object.property("Tasks") {
        Some(Value::ObjectArray(tasks)) if tasks.class_name().is(TASK_CLASS) => Ok(tasks.data()),
        _ => Err(error(
            "RunMat:parallel:InvalidJob",
            "job has no valid task array",
        )),
    }
}

fn cell_values(value: Option<&Value>) -> Vec<Value> {
    match value {
        Some(Value::Cell(cell)) => cell.to_column_major(),
        _ => Vec::new(),
    }
}

fn is_function(value: &Value) -> bool {
    match value {
        Value::FunctionHandle(_)
        | Value::ExternalFunctionHandle(_)
        | Value::BoundFunctionHandle(_)
        | Value::ScopedFunctionHandle(_)
        | Value::MethodFunctionHandle(_)
        | Value::Closure(_) => true,
        Value::String(_) | Value::StringArray(_) | Value::CharArray(_) => {
            String::try_from(value).is_ok_and(|name| !name.is_empty())
        }
        _ => false,
    }
}

/// Append a single task or one task per nested argument list to a pending job.
pub(crate) fn create_task(
    runtime: &RuntimeContext,
    job: &Value,
    function: Value,
    outputs: Value,
    arguments: Value,
) -> BuiltinResult<Value> {
    let (handle, object) = session_job(runtime, "createTask", job)?;
    if submitted(&object) {
        return Err(error(
            "RunMat:createTask:JobNotPending",
            "createTask adds tasks only to a pending job; this job was already submitted",
        ));
    }
    if !is_function(&function) {
        return Err(error(
            "RunMat:createTask:InvalidFunction",
            "createTask requires a function handle or scalar function name",
        ));
    }
    let count = f64::try_from(&outputs)
        .ok()
        .filter(|n| n.is_finite() && *n >= 0.0 && n.fract() == 0.0)
        .ok_or_else(|| {
            error(
                "RunMat:createTask:InvalidOutputCount",
                "the number of task outputs must be a nonnegative integer scalar",
            )
        })?;
    let Value::Cell(cell) = &arguments else {
        return Err(error(
            "RunMat:createTask:InvalidArguments",
            "task arguments must be supplied in a cell array",
        ));
    };
    cell.validate_layout()
        .map_err(|cause| error("RunMat:createTask:InvalidArguments", cause))?;
    let mut tasks = job_tasks(&object)?.to_vec();
    let first = tasks.len();
    let inputs =
        if !cell.data().is_empty() && cell.data().iter().all(|v| matches!(v, Value::Cell(_))) {
            cell.to_column_major()
        } else {
            vec![arguments]
        };
    for input in inputs {
        if let Value::Cell(args) = &input {
            args.validate_layout()
                .map_err(|cause| error("RunMat:createTask:InvalidArguments", cause))?;
        }
        let mut task = UnboundedObjectBuilder::new(TASK_CLASS.to_string());
        task.insert("ID".into(), Value::Num((tasks.len() + 1) as f64));
        // The job handle remains valid when a caller keeps a task returned
        // before submission. Read its current durable jobs at property access.
        task.insert(OWNER.into(), job.clone());
        task.insert("Function".into(), function.clone());
        task.insert("NumOutputArguments".into(), Value::Num(count));
        task.insert("InputArguments".into(), input);
        tasks.push(Value::Object(task.finish()));
    }
    let created = match &tasks[first..] {
        [single] => single.clone(),
        batch => task_array(batch.to_vec())?,
    };
    publish_object(
        runtime,
        "createTask",
        &handle,
        &object,
        &[("Tasks", task_array(tasks)?)],
    )?;
    Ok(created)
}

/// One task that `submit` captures as a function job.
pub struct PendingTask {
    pub function: Value,
    pub outputs: Value,
    pub arguments: Value,
}

/// The tasks of a pending job in this session, in creation order.
pub fn pending_tasks(runtime: &RuntimeContext, job: &Value) -> BuiltinResult<Vec<PendingTask>> {
    let (_, object) = session_job(runtime, "submit", job)?;
    if submitted(&object) {
        return Err(error(
            "RunMat:submit:JobNotPending",
            "submit accepts only a pending job; this job was already submitted",
        ));
    }
    let tasks = job_tasks(&object)?;
    if tasks.is_empty() {
        return Err(error(
            "RunMat:submit:NoTasks",
            "the job has no tasks; add tasks with createTask before submit",
        ));
    }
    tasks
        .iter()
        .map(|task| match task {
            Value::Object(task) if task.is_class(TASK_CLASS) => {
                let field = |name: &str| task.property(name).cloned().unwrap_or(Value::Bool(false));
                Ok(PendingTask {
                    function: field("Function"),
                    outputs: field("NumOutputArguments"),
                    arguments: field("InputArguments"),
                })
            }
            _ => Err(error(
                "RunMat:submit:InvalidJob",
                "job task list is invalid",
            )),
        })
        .collect()
}

/// Settings of the cluster that created `job`, read when `submit` runs, as
/// MATLAB jobs use their parent cluster's current properties.
pub fn cluster_settings(
    runtime: &RuntimeContext,
    job: &Value,
) -> BuiltinResult<super::profiles::ProfileSettings> {
    let (_, object) = session_job(runtime, "submit", job)?;
    object
        .property(CLUSTER)
        .and_then(|cluster| super::class::session_cluster(runtime, cluster))
        .map(|(_, settings)| settings)
        .ok_or_else(|| {
            error(
                "RunMat:submit:InvalidCluster",
                "the job's cluster is no longer a valid local cluster of this session",
            )
        })
}

/// Record the durable task jobs that `submit` created.
pub fn record_submitted(
    runtime: &RuntimeContext,
    job: &Value,
    task_jobs: Vec<Value>,
) -> BuiltinResult<()> {
    let (handle, object) = session_job(runtime, "submit", job)?;
    let count = task_jobs.len();
    let jobs = CellArray::new(task_jobs, 1, count)
        .map(Value::Cell)
        .map_err(|message| error("RunMat:submit:Allocation", message))?;
    publish_object(
        runtime,
        "submit",
        &handle,
        &object,
        &[(TASK_JOBS, jobs), (SUBMITTED, Value::Bool(true))],
    )
}

fn task_jobs(
    runtime: &RuntimeContext,
    builtin: &str,
    job: &Value,
) -> BuiltinResult<Option<Vec<Value>>> {
    let (_, object) = session_job(runtime, builtin, job)?;
    Ok(submitted(&object).then(|| cell_values(object.property(TASK_JOBS))))
}

/// Read only the selected task. Pending and successful tasks have no error,
/// even when another task in the same job has failed.
pub(crate) async fn task_error(runtime: &RuntimeContext, task: &Value) -> BuiltinResult<Value> {
    let invalid = || {
        error(
            "RunMat:parallel:InvalidTask",
            "expected a task created in this session",
        )
    };
    let Value::Object(object) = task else {
        return Err(invalid());
    };
    if !object.is_class(TASK_CLASS) {
        return Err(invalid());
    }
    let owner = object.property(OWNER).ok_or_else(invalid)?;
    let Some(Value::Num(id)) = object.property("ID") else {
        return Err(invalid());
    };
    let index = (*id as usize).checked_sub(1).ok_or_else(invalid)?;
    let empty = || {
        runmat_value::Tensor::new(Vec::new(), vec![0, 0])
            .map(Value::Tensor)
            .map_err(|message| error("RunMat:parallel:Allocation", message))
    };
    let Some(jobs) = task_jobs(runtime, "createTask", owner)? else {
        return empty();
    };
    // Cancelling an unsubmitted group seals it without creating workers.
    if jobs.is_empty() {
        return empty();
    }
    let selected = jobs.get(index).ok_or_else(invalid)?;
    let Value::Job(handle) = selected else {
        return Err(invalid());
    };
    let state = runtime
        .execution()
        .inspect_job_in_context(handle, runtime)
        .map_err(|failure| failure.into_runtime_error())?
        .await
        .map_err(|failure| failure.into_runtime_error())?
        .state;
    // Native and remote jobs that delivered a language exception have
    // finished normally at the transport layer. The durable response
    // distinguishes their exception from a successful task result.
    if matches!(
        state,
        ExecutionHandleState::Finished
            | ExecutionHandleState::Failed
            | ExecutionHandleState::Cancelled
    ) {
        if let Err(failure) = super::completed(runtime, selected.clone()).await {
            return Ok(Value::MException(
                crate::runtime_error::exception_from_error(failure),
            ));
        }
    }
    empty()
}

/// Cancel every unfinished task even if another task rejects cancellation.
/// A pending group has no worker handles. Sealing it with an empty job list
/// makes its terminal state visible through every alias without launching work.
pub(crate) async fn cancel(runtime: &RuntimeContext, job: &Value) -> BuiltinResult<()> {
    let Some(jobs) = task_jobs(runtime, "cancel", job)? else {
        return record_submitted(runtime, job, Vec::new());
    };
    let mut first = None;
    for task in &jobs {
        let result = async {
            let Value::Job(handle) = task else {
                return Err(error(
                    "RunMat:cancel:InvalidTask",
                    "expected a submitted task job",
                ));
            };
            let state = runtime
                .execution()
                .inspect_job_in_context(handle, runtime)
                .map_err(|e| e.into_runtime_error())?
                .await
                .map_err(|e| e.into_runtime_error())?
                .state;
            if matches!(
                state,
                ExecutionHandleState::Queued
                    | ExecutionHandleState::Running
                    | ExecutionHandleState::Deferred
            ) {
                runtime
                    .execution()
                    .cancel_in_context(task, runmat_execution::CancellationReason::User, runtime)
                    .map_err(|e| e.into_runtime_error())?
                    .await
                    .map_err(|e| e.into_runtime_error())?;
            }
            Ok(())
        }
        .await;
        if let Err(e) = result {
            first.get_or_insert(e);
        }
    }
    first.map_or(Ok(()), Err)
}

/// `job.State`: pending before submit; then queued, running or finished from
/// the task jobs (MATLAB reports a job whose tasks errored as finished).
pub(crate) async fn state(runtime: &RuntimeContext, job: &Value) -> BuiltinResult<Value> {
    let Some(jobs) = task_jobs(runtime, "createJob", job)? else {
        return Ok(Value::from("pending"));
    };
    let mut running = false;
    let mut waiting = false;
    for task in &jobs {
        let Value::Job(handle) = task else { continue };
        let state = runtime
            .execution()
            .inspect_job_in_context(handle, runtime)
            .map_err(|failure| failure.into_runtime_error())?
            .await
            .map_err(|failure| failure.into_runtime_error())?
            .state;
        match state {
            ExecutionHandleState::Running => running = true,
            ExecutionHandleState::Deferred | ExecutionHandleState::Queued => waiting = true,
            ExecutionHandleState::Finished
            | ExecutionHandleState::Failed
            | ExecutionHandleState::Cancelled => {}
        }
    }
    Ok(Value::from(if running {
        "running"
    } else if waiting {
        "queued"
    } else {
        "finished"
    }))
}

fn not_submitted(builtin: &str) -> crate::RuntimeError {
    error(
        &format!("RunMat:{builtin}:JobNotSubmitted"),
        "submit the job before waiting for it or fetching its outputs",
    )
}

/// `wait(job)`, `wait(job, state)` and `tf = wait(job, state, timeout)` for
/// an independent job: every task job must reach the state.
pub(crate) async fn wait(
    runtime: &RuntimeContext,
    job: &Value,
    historical: Option<crate::execution::HistoricalJobState>,
    timeout: Option<std::time::Duration>,
) -> BuiltinResult<bool> {
    let jobs = task_jobs(runtime, "wait", job)?.ok_or_else(|| not_submitted("wait"))?;
    let deadline = timeout.and_then(|timeout| runmat_time::Instant::now().checked_add(timeout));
    for task in &jobs {
        let remaining = deadline
            .map(|deadline| deadline.saturating_duration_since(runmat_time::Instant::now()));
        let reached = match historical {
            Some(state) => super::wait_historical(runtime, task, state, remaining).await?,
            None if timeout.is_none() => {
                super::wait(runtime, task.clone()).await?;
                true
            }
            None => super::wait_finished(runtime, task, remaining).await?,
        };
        if !reached {
            return Ok(false);
        }
    }
    Ok(true)
}

/// `fetchOutputs(job)`: an M-by-N cell array, one row per task and N the
/// largest task output count; a task with fewer outputs leaves `[]`.
pub async fn fetch(runtime: &RuntimeContext, job: &Value) -> BuiltinResult<Value> {
    let jobs =
        task_jobs(runtime, "fetchOutputs", job)?.ok_or_else(|| not_submitted("fetchOutputs"))?;
    if jobs.is_empty() {
        return Err(error(
            "RunMat:fetchOutputs:JobCancelled",
            "the job was cancelled before submission",
        ));
    }
    let mut rows = Vec::with_capacity(jobs.len());
    for task in &jobs {
        let Value::Cell(outputs) = super::fetch(runtime, task.clone()).await? else {
            return Err(error(
                "RunMat:fetchOutputs:InvalidResult",
                "task outputs are not a cell array",
            ));
        };
        rows.push(outputs.to_column_major());
    }
    let width = rows.iter().map(Vec::len).max().unwrap_or(0);
    let count = rows.len();
    let mut data = Vec::with_capacity(count * width);
    for mut row in rows {
        while row.len() < width {
            row.push(Value::Tensor(
                runmat_value::Tensor::new(Vec::new(), vec![0, 0])
                    .map_err(|message| error("RunMat:fetchOutputs:Allocation", message))?,
            ));
        }
        data.extend(row);
    }
    CellArray::new(data, count, width)
        .map(Value::Cell)
        .map_err(|message| error("RunMat:fetchOutputs:Allocation", message))
}
