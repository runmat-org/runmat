use runmat_execution::{PoolBackend, ProgramExecutionAssignment};
use runmat_value::{Tensor, UnboundedObjectBuilder, Value};

use crate::context::RuntimeContext;

mod attachments;
pub use attachments::attached_files;
pub(crate) use attachments::{project_attached_files, AttachmentSuffix};

const TASK_CLASS: runmat_types::StaticClassIdentity =
    runmat_types::StaticClassIdentity::new("parallel.Task");
const WORKER_CLASS: runmat_types::StaticClassIdentity =
    runmat_types::StaticClassIdentity::new("parallel.Worker");
const JOB_CLASS: runmat_types::StaticClassIdentity =
    runmat_types::StaticClassIdentity::new("parallel.Job");

pub fn task(context: &RuntimeContext) -> Value {
    context
        .execution_assignment()
        .map(task_object)
        .unwrap_or_else(empty_double)
}

pub fn worker(context: &RuntimeContext) -> Value {
    context
        .execution_assignment()
        .map(worker_object)
        .unwrap_or_else(empty_double)
}

pub fn job(context: &RuntimeContext) -> Value {
    context
        .execution_job()
        .map(job_object)
        .unwrap_or_else(empty_double)
}

pub fn cluster(context: &RuntimeContext) -> crate::BuiltinResult<Value> {
    let Some(assignment) = context.execution_assignment() else {
        if context.execution_job().is_some() {
            return Err(cluster_authority_unavailable());
        }
        return Ok(empty_double());
    };
    match assignment.backend {
        PoolBackend::Serial | PoolBackend::LocalProcesses => {
            super::cluster::local_for_worker(context)
        }
        PoolBackend::BrowserWorkers | PoolBackend::Remote => Err(cluster_authority_unavailable()),
    }
}

fn cluster_authority_unavailable() -> crate::RuntimeError {
    crate::runtime_error::semantic_error(
        "RunMat:getCurrentCluster:ClusterAuthorityUnavailable",
        "this worker invocation does not carry an authenticated parent cluster selection; getCurrentCluster cannot infer it from a job, pool or backend name",
    )
}

fn task_object(assignment: ProgramExecutionAssignment) -> Value {
    let mut object = UnboundedObjectBuilder::new(TASK_CLASS.to_string());
    insert_text(&mut object, "ID", assignment.task_id);
    insert_text(&mut object, "AttemptID", assignment.attempt_id);
    insert_text(&mut object, "PoolID", assignment.pool_id);
    insert_text(&mut object, "WorkerID", assignment.worker_id);
    object.insert("State".into(), Value::String("running".into()));
    Value::Object(object.finish())
}

fn worker_object(assignment: ProgramExecutionAssignment) -> Value {
    let mut object = UnboundedObjectBuilder::new(WORKER_CLASS.to_string());
    insert_text(&mut object, "ID", assignment.worker_id);
    insert_text(&mut object, "PoolID", assignment.pool_id);
    object.insert(
        "Backend".into(),
        Value::String(backend_name(assignment.backend).into()),
    );
    Value::Object(object.finish())
}

fn job_object(job_id: runmat_execution::JobId) -> Value {
    let mut object = UnboundedObjectBuilder::new(JOB_CLASS.to_string());
    insert_text(&mut object, "ID", job_id);
    Value::Object(object.finish())
}

fn insert_text(object: &mut UnboundedObjectBuilder, property: &str, value: impl std::fmt::Display) {
    object.insert(property.into(), Value::string(value.to_string()));
}

const fn backend_name(backend: PoolBackend) -> &'static str {
    match backend {
        PoolBackend::Serial => "serial",
        PoolBackend::LocalProcesses => "local_processes",
        PoolBackend::BrowserWorkers => "browser_workers",
        PoolBackend::Remote => "remote",
    }
}

fn empty_double() -> Value {
    Value::Tensor(Tensor::new(Vec::new(), vec![0, 0]).expect("empty matrix shape is valid"))
}

/// A value that names the issuing session's parallel resources: a job or task
/// (handle or `parallel.Job`/`parallel.Task` object), a pool, a future, a
/// Composite or a cluster object. No other process can use it, so a Script
/// job's workspace transfer leaves it out (MATLAB R2026a `batch`: "Job and
/// task objects are not copied to workers").
pub fn is_session_handle(value: &Value) -> bool {
    match value {
        Value::Job(_)
        | Value::Task(_)
        | Value::Pool(_)
        | Value::Future(_)
        | Value::Composite(_) => true,
        // A `createJob` job is a job object; MATLAB copies no job objects
        // (its `createTask` tasks are handled with the other task objects).
        Value::HandleObject(_) => {
            super::cluster::is_cluster(value) || super::cluster::job_group::is_job(value)
        }
        Value::Object(object) => {
            let class = object.class_name();
            class.is(JOB_CLASS)
                || class.is(TASK_CLASS)
                || class.is(super::future::FEVAL_FUTURE_CLASS)
                || class.is(super::future::FEVAL_ON_ALL_FUTURE_CLASS)
                || super::cluster::is_cluster(value)
                || super::cluster::job_group::is_task(value)
        }
        Value::ObjectArray(array) => {
            let class = array.class_name();
            class.is(super::future::FEVAL_FUTURE_CLASS)
                || class.is(super::future::FEVAL_ON_ALL_FUTURE_CLASS)
                || class.is(JOB_CLASS)
                || class.is(TASK_CLASS)
                || super::cluster::job_group::is_task(value)
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests;
