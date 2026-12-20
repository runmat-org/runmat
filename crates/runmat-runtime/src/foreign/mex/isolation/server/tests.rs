use super::super::MEX_HOST_MAX_CALLBACK_DEPTH;
use super::*;
use runmat_execution::cancellation::CancellationSource;
use runmat_execution::CancellationReason;
use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll};

#[test]
fn suspended_callback_waiter_retires_exactly_on_cancel_or_reply() {
    let waiters = Arc::new(Mutex::new(HashMap::new()));
    let host = IsolatedMexHostServices::new(
        7,
        MexCallbackAncestry::ROOT,
        Rc::new(RefCell::new(HostWriter {
            writer: Vec::<u8>::new(),
            limits: FrameLimits {
                max_message_bytes: MEX_HOST_MAX_MESSAGE_BYTES,
            },
        })),
        Arc::clone(&waiters),
        Rc::new(SharedSnapshotStore::create().expect("snapshot store")),
    );
    let waker = futures::task::noop_waker();
    let mut cx = Context::from_waker(&waker);
    let cancellation = runmat_execution::cancellation::CancellationSource::new().token();
    let mut cancelled = Box::pin(host.callback(
        MexCallbackOperation::Eval {
            command: "cancelled".into(),
        },
        &cancellation,
    ));
    assert!(matches!(cancelled.as_mut().poll(&mut cx), Poll::Pending));
    assert_eq!(waiters.lock().unwrap().len(), 1);
    let cancelled_id = host.next_callback_id.get() - 1;
    drop(cancelled);
    assert!(matches!(
        waiters.lock().unwrap().remove(&(7, cancelled_id)),
        Some(CallbackWaiter::Abandoned)
    ));
    assert_eq!(host.depth.get(), MexCallbackAncestry::ROOT);

    let mut completed = Box::pin(host.callback(
        MexCallbackOperation::Eval {
            command: "completed".into(),
        },
        &cancellation,
    ));
    assert!(matches!(completed.as_mut().poll(&mut cx), Poll::Pending));
    let callback_id = host.next_callback_id.get() - 1;
    let sender = waiters
        .lock()
        .unwrap()
        .remove(&(7, callback_id))
        .expect("exact waiter");
    let CallbackWaiter::Pending(sender) = sender else {
        panic!("live callback must retain its reply sender");
    };
    sender
        .send(Ok(MexCallbackResult {
            request_id: 7,
            callback_id,
            outcome: Ok(MexCallbackOutput::Unit),
        }))
        .expect("publish callback result");
    assert!(matches!(
        Pin::as_mut(&mut completed).poll(&mut cx),
        Poll::Ready(Ok(MexCallbackOutput::Unit))
    ));
    drop(completed);
    assert!(waiters.lock().unwrap().is_empty());
    assert_eq!(host.depth.get(), MexCallbackAncestry::ROOT);
}

#[test]
fn running_cancellation_is_published_before_exact_terminal_reply() {
    let waiters = Arc::new(Mutex::new(HashMap::new()));
    let writer = Rc::new(RefCell::new(HostWriter {
        writer: Vec::<u8>::new(),
        limits: FrameLimits {
            max_message_bytes: MEX_HOST_MAX_MESSAGE_BYTES,
        },
    }));
    let host = IsolatedMexHostServices::new(
        9,
        MexCallbackAncestry::ROOT,
        Rc::clone(&writer),
        Arc::clone(&waiters),
        Rc::new(SharedSnapshotStore::create().expect("snapshot store")),
    );
    let cancellation = CancellationSource::new();
    let cancellation_token = cancellation.token();
    let mut callback = Box::pin(host.callback(
        MexCallbackOperation::Eval {
            command: "suspended".into(),
        },
        &cancellation_token,
    ));
    let waker = futures::task::noop_waker();
    let mut cx = Context::from_waker(&waker);
    assert!(matches!(callback.as_mut().poll(&mut cx), Poll::Pending));
    let callback_id = host.next_callback_id.get() - 1;
    cancellation.cancel(CancellationReason::User);
    assert!(matches!(callback.as_mut().poll(&mut cx), Poll::Pending));
    assert!(matches!(
        waiters.lock().unwrap().get(&(9, callback_id)),
        Some(CallbackWaiter::Pending(_))
    ));

    let bytes = writer.borrow().writer.clone();
    let mut reader = std::io::Cursor::new(bytes);
    let limits = FrameLimits {
        max_message_bytes: MEX_HOST_MAX_MESSAGE_BYTES,
    };
    let first: HostMessage =
        serde_json::from_slice(&read_payload_blocking(&mut reader, limits).unwrap()).unwrap();
    assert!(matches!(
        first,
        HostMessage::Callback(MexCallbackRequest {
            request_id: 9,
            callback_id: id,
            ..
        }) if id == callback_id
    ));
    let second: HostMessage =
        serde_json::from_slice(&read_payload_blocking(&mut reader, limits).unwrap()).unwrap();
    assert_eq!(
        second,
        HostMessage::CallbackCancelled(MexCallbackCancellation {
            request_id: 9,
            callback_id,
        })
    );

    let sender = waiters.lock().unwrap().remove(&(9, callback_id)).unwrap();
    let CallbackWaiter::Pending(sender) = sender else {
        panic!("cancelled running callback must retain its exact reply waiter");
    };
    sender
        .send(Ok(MexCallbackResult {
            request_id: 9,
            callback_id,
            outcome: Ok(MexCallbackOutput::Unit),
        }))
        .expect("terminal callback reply");
    assert!(matches!(
        callback.as_mut().poll(&mut cx),
        Poll::Ready(Ok(MexCallbackOutput::Unit))
    ));
    drop(callback);
    assert!(waiters.lock().unwrap().is_empty());
}

#[test]
fn suspended_siblings_do_not_consume_logical_callback_depth() {
    let waiters = Arc::new(Mutex::new(HashMap::new()));
    let host = IsolatedMexHostServices::new(
        11,
        MexCallbackAncestry::ROOT,
        Rc::new(RefCell::new(HostWriter {
            writer: Vec::<u8>::new(),
            limits: FrameLimits {
                max_message_bytes: MEX_HOST_MAX_MESSAGE_BYTES,
            },
        })),
        Arc::clone(&waiters),
        Rc::new(SharedSnapshotStore::create().expect("snapshot store")),
    );
    let cancellation = CancellationSource::new().token();
    let waker = futures::task::noop_waker();
    let mut cx = Context::from_waker(&waker);
    let mut callbacks = Vec::new();
    for _ in 0..=usize::from(MEX_HOST_MAX_CALLBACK_DEPTH) {
        let mut callback = Box::pin(host.callback(
            MexCallbackOperation::Eval {
                command: "independent".into(),
            },
            &cancellation,
        ));
        assert!(matches!(callback.as_mut().poll(&mut cx), Poll::Pending));
        callbacks.push(callback);
    }
    assert_eq!(waiters.lock().unwrap().len(), callbacks.len());
    assert_eq!(host.depth.get(), MexCallbackAncestry::ROOT);
    drop(callbacks);
    assert_eq!(host.depth.get(), MexCallbackAncestry::ROOT);
}

#[test]
fn inherited_sixty_third_ancestor_emits_sixty_four_then_rejects_sixty_five() {
    let waiters = Arc::new(Mutex::new(HashMap::new()));
    let writer = Rc::new(RefCell::new(HostWriter {
        writer: Vec::<u8>::new(),
        limits: FrameLimits {
            max_message_bytes: MEX_HOST_MAX_MESSAGE_BYTES,
        },
    }));
    let parent = MexCallbackAncestry::from_wire(63).unwrap();
    let host = IsolatedMexHostServices::new(
        21,
        parent,
        Rc::clone(&writer),
        Arc::clone(&waiters),
        Rc::new(SharedSnapshotStore::create().expect("snapshot store")),
    );
    let cancellation = CancellationSource::new().token();
    let waker = futures::task::noop_waker();
    let mut cx = Context::from_waker(&waker);
    let mut callback = Box::pin(host.callback(
        MexCallbackOperation::Eval {
            command: "nested".into(),
        },
        &cancellation,
    ));
    assert!(matches!(callback.as_mut().poll(&mut cx), Poll::Pending));
    assert_eq!(host.depth.get(), parent);
    let bytes = writer.borrow().writer.clone();
    let mut reader = std::io::Cursor::new(bytes);
    let first: HostMessage = serde_json::from_slice(
        &read_payload_blocking(
            &mut reader,
            FrameLimits {
                max_message_bytes: MEX_HOST_MAX_MESSAGE_BYTES,
            },
        )
        .unwrap(),
    )
    .unwrap();
    assert!(matches!(first, HostMessage::Callback(request) if request.depth == 64));
    drop(callback);
    assert_eq!(host.depth.get(), parent);

    host.depth.set(MexCallbackAncestry::from_wire(64).unwrap());
    let published = writer.borrow().writer.len();
    let rejected = futures::executor::block_on(host.callback(
        MexCallbackOperation::Eval {
            command: "never run".into(),
        },
        &cancellation,
    ))
    .expect_err("a 65th callback cannot publish a request");
    assert_eq!(
        rejected.identifier.as_deref(),
        Some("RunMat:MEX:CallbackDepth")
    );
    assert_eq!(writer.borrow().writer.len(), published);
    assert_eq!(host.depth.get().wire(), 64);
    assert!(waiters
        .lock()
        .unwrap()
        .values()
        .all(|waiter| matches!(waiter, CallbackWaiter::Abandoned)));
}
