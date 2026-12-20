//! Browser adapter: the JS event loop polls jobs, but this owner can drop an
//! abandoned child immediately without waiting for a later browser callback.

use super::*;
use std::collections::BTreeMap;
use std::ops::Bound::{Excluded, Unbounded};
struct BrowserInner {
    token: LocalTaskOwnerToken,
    closed: Cell<bool>,
    tasks: RefCell<BTreeMap<u64, Rc<TaskSlot>>>,
    next_task: Cell<u64>,
}

struct BrowserRecordOnDrop {
    supervisor: Weak<BrowserInner>,
    id: u64,
}

impl Drop for BrowserRecordOnDrop {
    fn drop(&mut self) {
        if let Some(supervisor) = self.supervisor.upgrade() {
            supervisor.tasks.borrow_mut().remove(&self.id);
        }
    }
}

#[derive(Clone)]
pub(super) struct BrowserPort {
    supervisor: Weak<BrowserInner>,
    owner: RuntimeContextLocalId,
    token: LocalTaskOwnerToken,
}

impl RuntimeLocalTaskService for BrowserPort {
    fn owner_token(&self) -> Option<LocalTaskOwnerToken> {
        Some(self.token.clone())
    }

    fn canonical_admission(&self) -> Option<CanonicalLocalTaskAdmission> {
        Some(CanonicalLocalTaskAdmission { port: self.clone() })
    }

    fn spawn_local(
        &self,
        owner_id: RuntimeContextLocalId,
        future: RuntimeLocalTaskFuture,
    ) -> Result<RuntimeLocalTaskLease, RuntimeError> {
        self.submit(owner_id, future, None)
    }
}

impl BrowserPort {
    pub(super) fn is_active_driver(&self) -> bool {
        self.supervisor
            .upgrade()
            .is_some_and(|owner| !owner.closed.get())
    }

    pub(super) fn submit(
        &self,
        owner_id: RuntimeContextLocalId,
        future: RuntimeLocalTaskFuture,
        deferred: Option<CommandDeferredWork>,
    ) -> Result<RuntimeLocalTaskLease, RuntimeError> {
        if owner_id != self.owner {
            return reject_admitted(
                LocalTaskFailure::ForeignSession.runtime_error(),
                future,
                deferred,
            );
        }
        let Some(owner) = self.supervisor.upgrade() else {
            return reject_admitted(LocalTaskFailure::Closed.runtime_error(), future, deferred);
        };
        if owner.closed.get() {
            return reject_admitted(LocalTaskFailure::Closed.runtime_error(), future, deferred);
        }
        let id = owner.next_task.get();
        let Some(next_id) = id.checked_add(1) else {
            return reject_admitted(
                LocalTaskFailure::IdentityExhausted.runtime_error(),
                future,
                deferred,
            );
        };
        let state = Rc::new(TaskState {
            outcome: Cell::new(None),
            retired: Cell::new(false),
            waiters: RefCell::new(HashMap::new()),
            next_waiter: Cell::new(0),
        });
        owner.next_task.set(next_id);
        let completion = CompletionOnDrop(state.clone());
        let child: RuntimeLocalTaskFuture = Box::pin(async move {
            let completion = completion;
            future.await;
            completion.0.finish(RuntimeLocalTaskOutcome::Completed);
        });
        let slot = Rc::new(TaskSlot::new(child, state.clone(), deferred));
        owner.tasks.borrow_mut().insert(id, slot.clone());
        let weak = Rc::downgrade(&owner);
        let abort: Rc<dyn Fn()> = Rc::new(move || {
            let slot = weak
                .upgrade()
                .and_then(|owner| owner.tasks.borrow().get(&id).cloned());
            if let Some(slot) = slot {
                slot.cancel();
            }
        });
        let weak = Rc::downgrade(&owner);
        wasm_bindgen_futures::spawn_local(async move {
            let _record = BrowserRecordOnDrop {
                supervisor: weak,
                id,
            };
            std::future::poll_fn(|context| slot.poll(context)).await;
        });
        Ok(RuntimeLocalTaskLease { state, abort })
    }
}

/// Host-held browser task owner. JavaScript supplies the idle event loop.
pub struct BrowserLocalTaskSupervisor(Rc<BrowserInner>);

impl BrowserLocalTaskSupervisor {
    pub fn new() -> Self {
        Self(Rc::new(BrowserInner {
            token: LocalTaskOwnerToken::new(),
            closed: Cell::new(false),
            tasks: RefCell::new(BTreeMap::new()),
            next_task: Cell::new(0),
        }))
    }

    pub fn submission_port(&self, owner: RuntimeContextLocalId) -> Rc<dyn RuntimeLocalTaskService> {
        Rc::new(BrowserPort {
            supervisor: Rc::downgrade(&self.0),
            owner,
            token: self.0.token.clone(),
        })
    }

    pub fn owner_token(&self) -> LocalTaskOwnerToken {
        self.0.token.clone()
    }

    pub fn shutdown(&self) {
        if self.0.closed.replace(true) {
            return;
        }
        let mut previous = None;
        loop {
            // Keep the existing table authoritative throughout destruction.
            // cancel/drop/wake may synchronously reenter retirement; an empty
            // temporary table would falsely prove that no child remains.
            let next = {
                let tasks = self.0.tasks.borrow();
                let entry = match previous {
                    None => tasks.first_key_value(),
                    Some(id) => tasks.range((Excluded(id), Unbounded)).next(),
                };
                entry.map(|(id, slot)| (*id, slot.clone()))
            };
            let Some((id, slot)) = next else {
                break;
            };
            previous = Some(id);
            slot.cancel();
        }
    }

    /// Close admission, then await the actual drop fence of every admitted
    /// child, including a child already being polled when shutdown began.
    pub async fn shutdown_and_retire(&self) {
        self.shutdown();
        loop {
            let next = self
                .0
                .tasks
                .borrow()
                .first_key_value()
                .map(|(id, slot)| (*id, slot.clone()));
            let Some((id, slot)) = next else {
                break;
            };
            slot.wait_for_retirement().await;
            let mut tasks = self.0.tasks.borrow_mut();
            if tasks
                .get(&id)
                .is_some_and(|current| Rc::ptr_eq(current, &slot) && slot.is_retired())
            {
                tasks.remove(&id);
            }
        }
    }
}

impl Default for BrowserLocalTaskSupervisor {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for BrowserLocalTaskSupervisor {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[cfg(test)]
mod tests;
