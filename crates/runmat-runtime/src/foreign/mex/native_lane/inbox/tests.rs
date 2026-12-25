use super::*;
use std::sync::atomic::{AtomicUsize, Ordering};

struct CountWake(AtomicUsize);

impl Wake for CountWake {
    fn wake(self: Arc<Self>) {
        self.wake_by_ref();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        self.0.fetch_add(1, Ordering::SeqCst);
    }
}

#[test]
fn queued_envelope_wakes_both_live_receive_tickets() {
    let (sender, receiver) = mpsc::unbounded();
    let inbox = CallbackInbox::new(receiver);
    let mut first = Box::pin(inbox.next());
    let mut second = Box::pin(inbox.next());
    let first_count = Arc::new(CountWake(AtomicUsize::new(0)));
    let second_count = Arc::new(CountWake(AtomicUsize::new(0)));
    let first_waker = Waker::from(Arc::clone(&first_count));
    let second_waker = Waker::from(Arc::clone(&second_count));
    assert!(matches!(
        first.as_mut().poll(&mut Context::from_waker(&first_waker)),
        Poll::Pending
    ));
    assert!(matches!(
        second
            .as_mut()
            .poll(&mut Context::from_waker(&second_waker)),
        Poll::Pending
    ));
    sender
        .unbounded_send(BoundaryEnvelope::ServiceFinished { service_id: 1 })
        .expect("publish envelope");
    assert!(first_count.0.load(Ordering::SeqCst) > 0);
    assert!(second_count.0.load(Ordering::SeqCst) > 0);
}
