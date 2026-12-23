use std::cell::RefCell;
use std::rc::Rc;

use super::super::IsolatedMexClient;

enum SlotState<T> {
    Available(T),
    InFlight,
}

/// The session's transport owner. A command takes the client out of the
/// short-lived RefCell borrow before polling any callback or process I/O.
pub(super) struct OperationSlot<T> {
    state: RefCell<SlotState<T>>,
}

pub(super) type IsolatedClientSlot = OperationSlot<IsolatedMexClient>;

impl<T> OperationSlot<T> {
    pub(super) fn new(client: T) -> Rc<Self> {
        Rc::new(Self {
            state: RefCell::new(SlotState::Available(client)),
        })
    }

    pub(super) fn acquire(self: &Rc<Self>) -> Result<OperationLease<T>, TransportBusy> {
        let client = {
            let mut state = self.state.borrow_mut();
            match std::mem::replace(&mut *state, SlotState::InFlight) {
                SlotState::Available(client) => client,
                SlotState::InFlight => return Err(TransportBusy),
            }
        };
        Ok(OperationLease {
            slot: Rc::clone(self),
            client: Some(client),
        })
    }
}

#[derive(Debug)]
pub(super) struct TransportBusy;

/// Cancellation drops the future's command state before this lease. Restore
/// the still-live client (including its pending protocol record) before the
/// session's path-activity guard permits another operation.
pub(super) struct OperationLease<T> {
    slot: Rc<OperationSlot<T>>,
    client: Option<T>,
}

impl<T> OperationLease<T> {
    pub(super) fn client(&mut self) -> &mut T {
        self.client
            .as_mut()
            .expect("isolated client operation owns its transport")
    }
}

impl<T> Drop for OperationLease<T> {
    fn drop(&mut self) {
        let mut state = self.slot.state.borrow_mut();
        assert!(
            matches!(*state, SlotState::InFlight),
            "isolated MEX transport acquired twice"
        );
        *state = SlotState::Available(
            self.client
                .take()
                .expect("isolated client operation owns its transport"),
        );
    }
}

#[cfg(test)]
mod tests;
