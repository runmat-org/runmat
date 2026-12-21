//! A session owns the messages. Only opaque queue identifiers and serialized
//! values travel to workers. Creator authority never crosses the wire.
use crate::context::RuntimeServiceFuture;
use std::{
    cell::RefCell,
    collections::{HashMap, VecDeque},
    rc::Rc,
    sync::{Arc, Mutex},
};

#[derive(Clone, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum Operation {
    Send(String),
    Poll,
    Length,
}
#[derive(Clone, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Request {
    pub id: String,
    pub operation: Operation,
}
pub type Reply = Result<Option<String>, String>;

impl std::fmt::Debug for Request {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("QueueRequest(..)")
    }
}

struct Queue {
    any: bool,
    fifo: VecDeque<String>,
}
#[derive(Default)]
struct State {
    queues: HashMap<String, Queue>,
    bytes: usize,
}
#[derive(Default)]
pub struct Hub(Mutex<State>);

impl Hub {
    pub(crate) fn create(&self, any: bool) -> Result<String, String> {
        let mut state = self.0.lock().map_err(|_| "queue service stopped")?;
        if state.queues.len() >= 4096 {
            return Err("session queue limit reached".into());
        }
        let id = uuid::Uuid::new_v4().to_string();
        state.queues.insert(
            id.clone(),
            Queue {
                any,
                fifo: Default::default(),
            },
        );
        Ok(id)
    }
    pub(crate) fn remove(&self, id: &str) {
        if let Ok(mut state) = self.0.lock() {
            if let Some(q) = state.queues.remove(id) {
                for data in q.fifo {
                    state.bytes -= data.len();
                }
            }
        }
    }
    pub fn worker(&self, request: Request) -> Reply {
        self.apply(request, false)
    }
    pub(crate) fn apply(&self, request: Request, creator: bool) -> Reply {
        let mut guard = self.0.lock().map_err(|_| "queue service stopped")?;
        let State { queues, bytes } = &mut *guard;
        let queue = queues
            .get_mut(&request.id)
            .ok_or("unknown or expired queue")?;
        match request.operation {
            Operation::Send(data) => {
                if data.is_empty()
                    || data.len() > 8 * 1024 * 1024
                    || queue.fifo.len() >= 65536
                    || data.len() > 64 * 1024 * 1024 - *bytes
                {
                    return Err("queue capacity exceeded".into());
                }
                *bytes += data.len();
                queue.fifo.push_back(data);
                Ok(None)
            }
            Operation::Poll if creator || queue.any => {
                let data = queue.fifo.pop_front();
                if let Some(value) = &data {
                    *bytes -= value.len();
                }
                Ok(data)
            }
            Operation::Poll => Err("only the creator may poll this queue".into()),
            Operation::Length => Ok(Some(
                if creator || queue.any {
                    queue.fifo.len()
                } else {
                    0
                }
                .to_string(),
            )),
        }
    }
}
pub trait Relay {
    fn exchange(&self, request: Request) -> RuntimeServiceFuture<Reply>;
}
impl Relay for Arc<Hub> {
    fn exchange(&self, request: Request) -> RuntimeServiceFuture<Reply> {
        let result = self.worker(request);
        Box::pin(async move { result })
    }
}
thread_local! {static RELAY:RefCell<Option<Rc<dyn Relay>>>=const{RefCell::new(None)};}
#[must_use]
pub struct WorkerGuard(Option<Rc<dyn Relay>>);
pub fn enter_worker(relay: Rc<dyn Relay>) -> WorkerGuard {
    WorkerGuard(RELAY.with(|slot| slot.replace(Some(relay))))
}
impl Drop for WorkerGuard {
    fn drop(&mut self) {
        RELAY.with(|slot| slot.replace(self.0.take()));
    }
}
pub(crate) async fn exchange(runtime: &crate::context::RuntimeContext, request: Request) -> Reply {
    if let Some(relay) = RELAY.with(|slot| slot.borrow().clone()) {
        return relay.exchange(request).await;
    }
    runtime
        .execution()
        .queue_hub()
        .ok_or("no session queue service")?
        .apply(request, true)
}

#[test]
fn creator_only_and_shared_queues_are_session_scoped() {
    let hub = Arc::new(Hub::default());
    let id = hub.create(false).unwrap();
    let request = |operation| Request {
        id: id.clone(),
        operation,
    };
    hub.worker(request(Operation::Send("first".into())))
        .unwrap();
    assert!(hub.worker(request(Operation::Poll)).is_err());
    assert!(Hub::default().worker(request(Operation::Length)).is_err());
    assert_eq!(
        hub.apply(request(Operation::Poll), true)
            .unwrap()
            .as_deref(),
        Some("first")
    );
    let shared = hub.create(true).unwrap();
    std::thread::scope(|s| {
        for i in 0..4 {
            let h = hub.clone();
            let id = shared.clone();
            s.spawn(move || {
                for j in 0..32 {
                    h.worker(Request {
                        id: id.clone(),
                        operation: Operation::Send(format!("{i}:{j}")),
                    })
                    .unwrap();
                }
            });
        }
    });
    let mut seen = [0; 4];
    while let Some(data) = hub
        .worker(Request {
            id: shared.clone(),
            operation: Operation::Poll,
        })
        .unwrap()
    {
        let (i, n) = data.split_once(':').unwrap();
        let i = i.parse::<usize>().unwrap();
        assert_eq!(n, seen[i].to_string());
        seen[i] += 1;
    }
    assert_eq!(seen, [32; 4]);
    hub.remove(&shared);
    assert_eq!(hub.0.lock().unwrap().bytes, 0);
    assert!(hub
        .worker(Request {
            id: shared,
            operation: Operation::Poll
        })
        .is_err());
}

use crate::{
    context::RuntimeContext,
    execution::{
        value_codec::{decode_inline_value_owned, encode_inline_value_in_context},
        RootedValue,
    },
    BuiltinResult,
};
use runmat_types::standard::{DATA_QUEUE, POLLABLE_QUEUE};
use runmat_value::{ObjectInstance, Value};

fn error(message: impl ToString) -> crate::RuntimeError {
    crate::runtime_error::semantic_error("RunMat:parallel:Queue", message.to_string())
}
fn key(object: &ObjectInstance) -> Option<String> {
    object
        .properties()
        .get("QueueID")
        .and_then(|v| String::try_from(v).ok())
        .filter(|s| uuid::Uuid::parse_str(s).is_ok())
}
pub(crate) fn register() {
    use crate::class_registry::{
        declaration::{immutable_properties, register_value_class},
        ClassRegistration,
    };
    use crate::execution::value_codec::{
        register_immutable_value_class, ImmutableValueClassSchema,
    };
    const FIELDS: &[&str] = &["QueueID"];
    static SCHEMAS: std::sync::Once = std::sync::Once::new();
    SCHEMAS.call_once(|| {
        for (class, identity) in [
            (DATA_QUEUE, "runmat.parallel.queue"),
            (POLLABLE_QUEUE, "runmat.parallel.pollable"),
        ] {
            register_immutable_value_class(ImmutableValueClassSchema {
                class_name: class.display_name(),
                type_identity: identity,
                schema_version: 1,
                allowed_fields: FIELDS,
                required_fields: FIELDS,
                validate: |object| {
                    if object.has_native_payload()
                        || object.properties().len() != 1
                        || key(object).is_none()
                    {
                        return Err("invalid queue identifier".into());
                    }
                    Ok(())
                },
            })
            .expect("unique queue schema");
        }
    });
    static DATA: ClassRegistration = ClassRegistration::new(DATA_QUEUE);
    static POLL: ClassRegistration = ClassRegistration::new(POLLABLE_QUEUE);
    for (registration, class) in [(&DATA, DATA_QUEUE), (&POLL, POLLABLE_QUEUE)] {
        registration.ensure(|| {
            register_value_class(
                class.display_name(),
                immutable_properties(FIELDS),
                Default::default(),
            )
        });
    }
}
fn object(runtime: &RuntimeContext, name: &str, id: &str) -> BuiltinResult<RootedValue> {
    let _scope = runtime.enter();
    register();
    crate::execution::object::construct_object_from_borrowed_fields(
        Some(runtime),
        name,
        std::iter::once(("QueueID", &Value::string(id.to_owned()))),
    )
}
fn id(value: &Value, pollable: Option<bool>) -> BuiltinResult<String> {
    if let Value::Object(o) = value {
        if (o.is_class(DATA_QUEUE) && pollable != Some(true))
            || (o.is_class(POLLABLE_QUEUE) && pollable != Some(false))
        {
            return key(o).ok_or_else(|| error("invalid queue"));
        }
    }
    Err(error("expected a compatible data queue"))
}
fn creator(runtime: &RuntimeContext) -> BuiltinResult<Arc<Hub>> {
    if RELAY.with(|slot| slot.borrow().is_some()) {
        return Err(error("this operation requires the queue creator"));
    }
    runtime
        .execution()
        .queue_hub()
        .ok_or_else(|| error("no session queue service"))
}
pub(crate) fn create(
    runtime: &RuntimeContext,
    pollable: bool,
    any: bool,
) -> BuiltinResult<RootedValue> {
    let hub = creator(runtime)?;
    let id = hub.create(any).map_err(error)?;
    let class = if pollable { POLLABLE_QUEUE } else { DATA_QUEUE };
    let result = object(runtime, class.display_name(), &id);
    runtime.register_session_resource_cleanup(move || {
        hub.remove(&id);
    });
    result
}
pub(crate) async fn property(
    runtime: &RuntimeContext,
    value: &Value,
    field: &str,
) -> Option<BuiltinResult<Value>> {
    let id = id(value, None).ok()?;
    if field == "QueueLength" {
        return Some(
            exchange(
                runtime,
                Request {
                    id,
                    operation: Operation::Length,
                },
            )
            .await
            .map_err(error)
            .and_then(|s| {
                s.and_then(|s| s.parse().ok())
                    .map(Value::Num)
                    .ok_or_else(|| error("invalid queue length"))
            }),
        );
    }
    None
}
fn decode(data: String) -> BuiltinResult<RootedValue> {
    let payload = serde_json::from_str(&data).map_err(error)?;
    decode_inline_value_owned(&payload).map_err(error)
}
pub(crate) async fn send(
    runtime: &RuntimeContext,
    queue: &Value,
    value: &Value,
) -> BuiltinResult<()> {
    let id = id(queue, None)?;
    let payload = encode_inline_value_in_context(value, runtime).map_err(error)?;
    let data = serde_json::to_string(&payload).map_err(error)?;
    exchange(
        runtime,
        Request {
            id,
            operation: Operation::Send(data),
        },
    )
    .await
    .map_err(error)?;
    drain(runtime).await
}
pub(crate) async fn poll(
    runtime: &RuntimeContext,
    queue: &Value,
    timeout: f64,
    pair: bool,
) -> BuiltinResult<RootedValue> {
    let id = id(queue, Some(true))?;
    if timeout.is_nan() || timeout < 0.0 {
        return Err(error("timeout must be nonnegative"));
    }
    let clock = runtime.service_ports().timing()?.clone();
    let start = clock.monotonic_elapsed();
    let result = loop {
        if let Some(data) = exchange(
            runtime,
            Request {
                id: id.clone(),
                operation: Operation::Poll,
            },
        )
        .await
        .map_err(error)?
        {
            break Some(decode(data)?);
        }
        let left = timeout
            - clock
                .monotonic_elapsed()
                .saturating_sub(start)
                .as_secs_f64();
        if left <= 0.0 {
            break None;
        }
        let delay = std::time::Duration::from_secs_f64(left.min(0.005));
        runtime
            .cpu_cooperation()
            .await_cancellable(clock.sleep(delay))
            .await
            .map_err(crate::execution::ExecutionServiceError::into_runtime_error)??;
    };
    let found = result.is_some();
    let value = match result {
        Some(value) => value,
        None => RootedValue::in_optional_context(
            Value::Tensor(runmat_value::Tensor::zeros(vec![0, 0])),
            Some(runtime),
        )?,
    };
    if !pair {
        return Ok(value);
    }
    value.try_map_owned(
        |v| Ok(Value::output_list(vec![v, Value::Bool(found)])),
        crate::execution::ExecutionServiceError::into_runtime_error,
    )
}

pub(crate) async fn listen(
    runtime: &RuntimeContext,
    queue: &Value,
    callback: &Value,
) -> BuiltinResult<RootedValue> {
    let id = id(queue, Some(false))?;
    creator(runtime)?
        .apply(
            Request {
                id: id.clone(),
                operation: Operation::Length,
            },
            true,
        )
        .map_err(error)?;
    if !callback.is_function_handle() {
        return Err(error("afterEach requires a function handle"));
    }
    let listener = {
        let _scope = runtime.enter();
        crate::event_runtime::queue_listener(queue.clone(), id, callback.clone())?
    };
    if let Err(e) = drain(runtime).await {
        let _scope = runtime.enter();
        if let Value::Listener(l) = listener.value() {
            crate::event_runtime::invalidate_listener_registration(l.id);
        }
        return Err(e);
    }
    Ok(listener)
}
thread_local! {static ACTIVE:RefCell<std::collections::HashSet<String>>=RefCell::new(Default::default());}
struct Dispatch(String);
impl Drop for Dispatch {
    fn drop(&mut self) {
        ACTIVE.with(|slot| slot.borrow_mut().remove(&self.0));
    }
}
/// Run callbacks on the creating runtime, outside all broker and registry locks.
pub async fn drain(runtime: &RuntimeContext) -> BuiltinResult<()> {
    let Ok(hub) = creator(runtime) else {
        return Ok(());
    };
    let ids = {
        let _scope = runtime.enter();
        crate::event_runtime::queue_ids()
    };
    for id in ids {
        if !ACTIVE.with(|slot| slot.borrow_mut().insert(id.clone())) {
            continue;
        }
        let _dispatch = Dispatch(id.clone());
        loop {
            let targets = {
                let _scope = runtime.enter();
                crate::event_runtime::queue_targets(&id)
            };
            if targets.is_empty() {
                break;
            }
            let Some(data) = hub
                .apply(
                    Request {
                        id: id.clone(),
                        operation: Operation::Poll,
                    },
                    true,
                )
                .map_err(error)?
            else {
                break;
            };
            let value = decode(data)?;
            for listener in targets {
                let target = {
                    let _scope = runtime.enter();
                    if !crate::event_runtime::listener_is_valid(&listener) {
                        continue;
                    }
                    let callback = runmat_gc::gc_clone_value(&listener.callback).map_err(error)?;
                    RootedValue::new(callback)
                        .map_err(crate::execution::ExecutionServiceError::into_runtime_error)?
                };
                let args = crate::call::BuiltinArguments::from_borrowed(
                    std::slice::from_ref(value.value()),
                    Some(runtime),
                )?;
                crate::call::feval::invoke_rooted_target(Some(runtime), target, args, 0, None)
                    .await?;
            }
        }
    }
    Ok(())
}

pub async fn during_wait<F: std::future::Future>(
    runtime: &RuntimeContext,
    future: F,
) -> BuiltinResult<F::Output> {
    if {
        let _scope = runtime.enter();
        crate::event_runtime::queue_ids().is_empty()
    } {
        return Ok(future.await);
    }
    let clock = runtime.service_ports().timing()?.clone();
    let mut future = std::pin::pin!(future);
    loop {
        let delay = clock.sleep(std::time::Duration::from_millis(10));
        match futures::future::select(future.as_mut(), delay).await {
            futures::future::Either::Left((result, _)) => {
                drain(runtime).await?;
                return Ok(result);
            }
            futures::future::Either::Right((tick, _)) => {
                tick?;
                drain(runtime).await?;
            }
        }
    }
}
