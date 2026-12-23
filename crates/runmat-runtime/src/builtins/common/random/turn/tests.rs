use super::*;
#[test]
fn explicit_original_turn_selection_does_not_borrow_foreign_ambient_stream() {
    let ambient = crate::user_functions::test_support::exact_fixture_runtime();
    let original = crate::user_functions::test_support::exact_fixture_runtime();
    let _entry = ambient.enter();
    futures::executor::block_on(async {
        let strict = acquire_original(None, "rng").await.unwrap();
        assert!(strict.owner().is_none());
        drop(strict);
        let strict = acquire_original(Some(&original), "rng").await.unwrap();
        assert_eq!(
            strict.owner().unwrap().local_identity(),
            original.local_identity()
        );
        drop(strict);
        let legacy = acquire(None, "rng").await.unwrap();
        assert_eq!(
            legacy.owner().unwrap().local_identity(),
            ambient.local_identity()
        );
    });
}

fn waiting_gate() -> (Arc<RandomTurnGate>, Arc<Waiter>) {
    let gate = Arc::new(RandomTurnGate::default());
    let waiter = Waiter::new(None).expect("unbounded waiter");
    {
        let mut queue = gate.queue.lock().expect("queue");
        queue.held = true;
        queue.head = Some(Arc::clone(&waiter));
        queue.tail = Some(Arc::clone(&waiter));
    }
    (gate, waiter)
}

#[test]
fn abandoned_queued_turn_removes_node_without_consuming_grant() {
    let (gate, waiter) = waiting_gate();
    drop(PendingRegistration {
        gate: Arc::clone(&gate),
        waiter,
        completed: false,
    });
    gate.release();
    let queue = gate.queue.lock().expect("queue");
    assert!(!queue.held);
    assert!(queue.head.is_none());
    assert!(queue.tail.is_none());
}

#[test]
fn abandoned_granted_turn_passes_grant_to_next_waiter() {
    let (gate, first) = waiting_gate();
    let second = Waiter::new(None).expect("unbounded waiter");
    *first.next.lock().expect("link") = Some(Arc::clone(&second));
    gate.queue.lock().expect("queue").tail = Some(Arc::clone(&second));
    let abandoned = PendingRegistration {
        gate: Arc::clone(&gate),
        waiter: first,
        completed: false,
    };
    gate.release();
    drop(abandoned);
    assert!(second.notified.load(Ordering::Acquire));
    gate.release();
    assert!(!gate.queue.lock().expect("queue").held);
}
