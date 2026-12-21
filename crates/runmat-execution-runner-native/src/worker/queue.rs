use super::collective::WorkerControlChannel;
use crate::protocol::{WorkerDriverMessage, WorkerProcessMessage};
use futures::channel::oneshot;
use runmat_runtime::{
    context::RuntimeServiceFuture,
    parallel::queue::{self, Reply, Request},
};
use std::{
    cell::{Cell, RefCell},
    rc::{Rc, Weak},
};

struct Link {
    channel: WorkerControlChannel,
    routed: Cell<bool>,
    pending: RefCell<Option<oneshot::Sender<Reply>>>,
}
thread_local! {static CURRENT:RefCell<Weak<Link>>=const{RefCell::new(Weak::new())};}
pub(super) fn install(channel: WorkerControlChannel) -> queue::WorkerGuard {
    let link = Rc::new(Link {
        channel,
        routed: Cell::new(false),
        pending: RefCell::new(None),
    });
    CURRENT.with(|slot| slot.replace(Rc::downgrade(&link)));
    queue::enter_worker(Rc::new(Relay(link)))
}
pub(super) fn route() {
    CURRENT.with(|slot| {
        if let Some(link) = slot.borrow().upgrade() {
            link.routed.set(true);
        }
    });
}
pub(super) fn deliver(reply: Reply) -> bool {
    CURRENT.with(|slot| {
        slot.borrow()
            .upgrade()
            .and_then(|link| link.pending.borrow_mut().take())
            .is_some_and(|sender| sender.send(reply).is_ok())
    })
}
struct Relay(Rc<Link>);
impl queue::Relay for Relay {
    fn exchange(&self, request: Request) -> RuntimeServiceFuture<Reply> {
        let link = self.0.clone();
        Box::pin(async move {
            let payload = serde_json::to_vec(&WorkerProcessMessage::QueueRequest { request })
                .map_err(|e| e.to_string())?;
            if link.routed.get() {
                let (tx, rx) = oneshot::channel();
                if link.pending.borrow().is_some() {
                    return Err("queue request already in progress".into());
                }
                *link.pending.borrow_mut() = Some(tx);
                if link.channel.write_payload(payload).await.is_err() {
                    link.pending.borrow_mut().take();
                    return Err("queue connection closed".into());
                }
                return rx.await.map_err(|_| "queue connection closed")?;
            }
            let bytes = link
                .channel
                .exchange(payload)
                .await
                .map_err(|_| "queue connection closed")?;
            match serde_json::from_slice(&bytes) {
                Ok(WorkerDriverMessage::QueueReply { reply }) => reply.0,
                _ => Err("unexpected queue response".into()),
            }
        })
    }
}
