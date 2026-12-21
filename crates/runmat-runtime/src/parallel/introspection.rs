use runmat_execution::{ExecutionHandleSnapshot, ExecutionHandleState, PoolSnapshot};
use runmat_value::Value;

use crate::context::RuntimeContext;
use crate::RuntimeError;

pub async fn load_member_in_context(
    context: &RuntimeContext,
    value: &Value,
    property: &str,
) -> Option<Result<Value, RuntimeError>> {
    if let Value::Object(object) = value {
        if object.is_class(runmat_types::standard::POOL_CONSTANT) && property == "Value" {
            return Some(super::constant::get(context, object).await);
        }
    }
    if let Some(result) = super::queue::property(context, value, property).await {
        return Some(result);
    }
    if let Value::Job(handle) = value {
        if property.eq_ignore_ascii_case("state") {
            return Some(
                job_state_name_in_context(context, handle)
                    .await
                    .map(Value::string),
            );
        }
    }
    load_member(context, value, property)
}

/// Resolve the ordinary Job State spelling from exactly one admitted snapshot.
pub(crate) async fn job_state_name_in_context(
    context: &RuntimeContext,
    handle: &runmat_value::SharedJobHandle,
) -> Result<&'static str, RuntimeError> {
    context
        .execution()
        .inspect_job_in_context(handle, context)
        .map_err(|error| service_error("job", error))?
        .await
        .map(|snapshot| job_state_name(snapshot.state))
        .map_err(|error| service_error("job", error))
}

/// Resolve a property on an execution handle.
///
/// `None` means the value is not an execution handle. Handle properties are
/// queried from the owning service so callers never observe a duplicated or
/// guessed lifecycle state.
pub fn load_member(
    context: &RuntimeContext,
    value: &Value,
    property: &str,
) -> Option<Result<Value, RuntimeError>> {
    if let Some(handle) = super::future::execution_value(value) {
        if !std::ptr::eq(handle, value) {
            return load_member(context, handle, property);
        }
    }
    match value {
        Value::Future(handle) => Some(
            context
                .execution()
                .inspect_future(handle)
                .map_err(|error| service_error("future", error))
                .and_then(|snapshot| execution_property(handle.id, &snapshot, property)),
        ),
        Value::Task(handle) => Some(
            context
                .execution()
                .inspect_task(handle)
                .map_err(|error| service_error("future", error))
                .and_then(|snapshot| execution_property(handle.id, &snapshot, property)),
        ),
        Value::Pool(handle) => Some(
            context
                .execution()
                .inspect_pool(&handle.handle)
                .map_err(|error| service_error("pool", error))
                .and_then(|snapshot| pool_property(snapshot, property)),
        ),
        Value::Job(handle) => Some(match property.to_ascii_lowercase().as_str() {
            "state" => context
                .execution()
                .inspect_job(handle)
                .map(|snapshot| Value::string(job_state_name(snapshot.state)))
                .map_err(|error| service_error("job", error)),
            "id" => Ok(Value::string(handle.id.to_string())),
            "runid" => context
                .execution()
                .job_external_run_id(handle)
                .map(|external| {
                    Value::string(external.unwrap_or_else(|| handle.run_id.to_string()))
                })
                .map_err(|error| service_error("job", error)),
            "numoutputarguments" => Ok(Value::Num(f64::from(handle.outputs.requested_outputs))),
            _ => Err(unknown_property("job", property)),
        }),
        _ => None,
    }
}

fn execution_property(
    id: impl std::fmt::Display,
    snapshot: &ExecutionHandleSnapshot,
    property: &str,
) -> Result<Value, RuntimeError> {
    if property.eq_ignore_ascii_case("id") {
        return Ok(Value::string(id.to_string()));
    }
    TaskSnapshotProperty::ALL
        .into_iter()
        .find(|field| field.name().eq_ignore_ascii_case(property))
        .map(|field| field.read(snapshot))
        .ok_or_else(|| unknown_property("future", property))
}

#[derive(Clone, Copy)]
enum TaskSnapshotProperty {
    NumOutputArguments,
    State,
    Read,
}

impl TaskSnapshotProperty {
    const ALL: [Self; 3] = [Self::NumOutputArguments, Self::State, Self::Read];

    fn name(self) -> &'static str {
        match self {
            Self::NumOutputArguments => "NumOutputArguments",
            Self::State => "State",
            Self::Read => "Read",
        }
    }

    fn read(self, snapshot: &ExecutionHandleSnapshot) -> Value {
        match self {
            Self::NumOutputArguments => Value::Num(f64::from(snapshot.outputs.requested_outputs)),
            Self::State => Value::String(state_name(snapshot.state).into()),
            Self::Read => Value::Bool(snapshot.read),
        }
    }
}

/// The implemented public FevalFuture properties from the selected task.
/// Reading the snapshot does not run the future or claim its outputs.
pub(crate) fn selected_feval_future_display_properties(
    context: &RuntimeContext,
    task: &runmat_execution::TaskHandle,
) -> Result<[(&'static str, Value); 3], RuntimeError> {
    let snapshot = context
        .execution()
        .inspect_task(task)
        .map_err(|error| service_error("future", error))?;
    Ok(TaskSnapshotProperty::ALL.map(|field| (field.name(), field.read(&snapshot))))
}

/// The implemented public properties of a bare future or task handle, from
/// one service snapshot (the same fields as a FevalFuture).
pub(crate) fn selected_execution_display_properties(
    context: &RuntimeContext,
    value: &Value,
) -> Result<[(&'static str, Value); 3], RuntimeError> {
    let snapshot = match value {
        Value::Future(handle) => context.execution().inspect_future(handle),
        Value::Task(handle) => context.execution().inspect_task(handle),
        _ => {
            return Err(crate::runtime_error::semantic_error(
                "RunMat:parallel:UnknownProperty",
                "value is not a future or task handle",
            ))
        }
    }
    .map_err(|error| service_error("future", error))?;
    Ok(TaskSnapshotProperty::ALL.map(|field| (field.name(), field.read(&snapshot))))
}

fn pool_property(snapshot: PoolSnapshot, property: &str) -> Result<Value, RuntimeError> {
    PoolProperty::ALL
        .into_iter()
        .find(|field| field.name().eq_ignore_ascii_case(property))
        .map(|field| field.read(&snapshot))
        .ok_or_else(|| unknown_property("pool", property))
}

#[derive(Clone, Copy)]
enum PoolProperty {
    Id,
    NumWorkers,
    Connected,
    State,
    Backend,
}

impl PoolProperty {
    const ALL: [Self; 5] = [
        Self::Id,
        Self::NumWorkers,
        Self::Connected,
        Self::State,
        Self::Backend,
    ];

    fn name(self) -> &'static str {
        match self {
            Self::Id => "Id",
            Self::NumWorkers => "NumWorkers",
            Self::Connected => "Connected",
            Self::State => "State",
            Self::Backend => "Backend",
        }
    }

    fn read(self, snapshot: &PoolSnapshot) -> Value {
        match self {
            Self::Id => Value::string(snapshot.handle.id.to_string()),
            Self::NumWorkers => Value::Num(f64::from(snapshot.workers)),
            Self::Connected => Value::Bool(matches!(
                snapshot.state,
                runmat_execution::PoolState::Ready | runmat_execution::PoolState::Resizing
            )),
            Self::State => Value::string(format!("{:?}", snapshot.state).to_ascii_lowercase()),
            Self::Backend => Value::string(format!("{:?}", snapshot.backend).to_ascii_lowercase()),
        }
    }
}

/// The implemented MATLAB pool fields in one authenticated service snapshot.
/// RunMat-specific diagnostics and execution identifiers stay out of this view.
pub(crate) fn selected_pool_display_properties(
    context: &RuntimeContext,
    handle: &runmat_execution::PoolHandle,
) -> Result<[(&'static str, Value); 2], RuntimeError> {
    let snapshot = context
        .execution()
        .inspect_pool(handle)
        .map_err(|error| service_error("pool", error))?;
    Ok([PoolProperty::Connected, PoolProperty::NumWorkers]
        .map(|field| (field.name(), field.read(&snapshot))))
}

fn job_state_name(state: ExecutionHandleState) -> &'static str {
    match state {
        ExecutionHandleState::Cancelled => "finished",
        state => state_name(state),
    }
}

fn state_name(state: ExecutionHandleState) -> &'static str {
    match state {
        ExecutionHandleState::Deferred | ExecutionHandleState::Queued => "queued",
        ExecutionHandleState::Running => "running",
        ExecutionHandleState::Finished => "finished",
        ExecutionHandleState::Failed => "failed",
        ExecutionHandleState::Cancelled => "cancelled",
    }
}

fn unknown_property(kind: &str, property: &str) -> RuntimeError {
    crate::runtime_error::semantic_error(
        "RunMat:parallel:UnknownProperty",
        format!("parallel {kind} has no property '{property}'"),
    )
}

fn service_error(kind: &str, error: crate::execution::ExecutionServiceError) -> RuntimeError {
    crate::build_runtime_error(format!("parallel {kind}: {error}"))
        .with_identifier("RunMat:parallel:ExecutionService")
        .build()
}
