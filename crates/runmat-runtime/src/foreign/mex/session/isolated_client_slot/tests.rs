use super::*;
use futures::FutureExt;
use std::cell::Cell;

struct TransportProbe(Rc<Cell<usize>>);

impl Drop for TransportProbe {
    fn drop(&mut self) {
        self.0.set(self.0.get() + 1);
    }
}

#[test]
fn busy_reentry_and_cancel_restore_the_same_transport() {
    let drops = Rc::new(Cell::new(0));
    let slot = OperationSlot::new(TransportProbe(Rc::clone(&drops)));
    let mut operation = slot.acquire().expect("first admission");
    assert!(slot.acquire().is_err(), "reentry is busy, not absent");
    assert!(Rc::ptr_eq(&operation.client().0, &drops));
    let suspended = async move {
        let _operation = operation;
        futures::future::pending::<()>().await;
    };
    assert!(suspended.now_or_never().is_none()); // cancel while suspended
    assert_eq!(drops.get(), 0);
    let operation = slot.acquire().expect("restored admission");
    drop(operation);
    drop(slot);
    assert_eq!(drops.get(), 1);
}

#[test]
fn removed_session_entry_cannot_republish_an_inflight_transport() {
    let drops = Rc::new(Cell::new(0));
    let session_entry = OperationSlot::new(TransportProbe(Rc::clone(&drops)));
    let operation = session_entry.acquire().expect("first admission");
    drop(session_entry);
    assert_eq!(
        drops.get(),
        0,
        "in-flight operation still owns the transport"
    );
    drop(operation);
    assert_eq!(drops.get(), 1, "orphan slot and transport retire together");
}
