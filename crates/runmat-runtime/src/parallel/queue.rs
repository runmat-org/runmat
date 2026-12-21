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
