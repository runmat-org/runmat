use super::*;
use std::future::Future;
use std::pin::Pin;
use std::rc::Rc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::task::{Context, Poll, Wake, Waker};

#[derive(Default)]
struct Wakes(AtomicUsize);

impl Wake for Wakes {
    fn wake(self: Arc<Self>) {
        self.0.fetch_add(1, Ordering::Relaxed);
    }
}

#[test]
fn ordinary_wait_tracks_the_original_gc_target_through_delete() {
    runmat_gc::gc_test_context(|| {
        let source = runmat_execution::cancellation::CancellationSource::new();
        let runtime = RuntimeContext::with_cancellation(
            Rc::new(crate::execution::RuntimeExecutionService::new()),
            source.token(),
        );
        let _scope = runtime.enter();
        let new_handle = || {
            let value =
                futures::executor::block_on(crate::new_handle_object_builtin("handle".into()))
                    .unwrap();
            RootedValue::new(value).unwrap()
        };
        let object = new_handle();
        let other = new_handle();
        let Value::HandleObject(handle) = object.value() else {
            panic!("base handle constructor must return a managed handle");
        };
        let Value::HandleObject(other_handle) = other.value() else {
            panic!("base handle constructor must return a managed handle");
        };
        let wait = |value: &Value| {
            Box::pin(
                runtime.wait_for_selected_ordinary_handle(
                    BuiltinArguments::from_borrowed(std::slice::from_ref(value), Some(&runtime))
                        .unwrap(),
                ),
            )
        };
        let wakes = Arc::new(Wakes::default());
        let waker = Waker::from(wakes.clone());
        let poll_wait = |wait: Pin<&mut dyn Future<Output = Result<(), RuntimeError>>>| {
            wait.poll(&mut Context::from_waker(&waker))
        };
        let wrong_class = Value::HandleObject(HandleRef {
            class_name: "WrongClass".into(),
            ..handle.clone()
        });
        let invalid_alias = Value::HandleObject(HandleRef {
            valid: false,
            ..handle.clone()
        });
        let error =
            futures::executor::block_on(crate::object::resolve::store_member_traced_in_context(
                &runtime,
                object.value().clone(),
                HANDLE_VALID_FLAG_PROPERTY.into(),
                Value::Bool(false),
                None,
            ))
            .expect_err("language assignment cannot publish lifecycle state");
        assert_eq!(error.identifier(), Some("RunMat:ReservedHandleProperty"));
        let unproven = new_handle();
        let Value::HandleObject(unproven_handle) = unproven.value() else {
            unreachable!()
        };
        // A malformed imported payload cannot synthesize the separate
        // allocation-owned retirement proof.
        runmat_gc::gc_with_value_mut(&unproven_handle.target, |target| {
            let Value::Object(target) = target else {
                unreachable!()
            };
            target
                .replace_property_unbounded(HANDLE_VALID_FLAG_PROPERTY.into(), Value::Bool(false));
        })
        .unwrap();
        assert!(matches!(
            poll_wait(wait(unproven.value()).as_mut()),
            Poll::Ready(Err(_))
        ));
        assert!(matches!(
            poll_wait(wait(&wrong_class).as_mut()),
            Poll::Ready(Err(_))
        ));
        assert!(matches!(
            poll_wait(wait(&invalid_alias).as_mut()),
            Poll::Ready(Err(_))
        ));
        let mut waiting = wait(object.value());
        let mut sibling = wait(object.value());
        let mut dropped = wait(object.value());
        for waiter in [&mut waiting, &mut sibling, &mut dropped] {
            assert!(poll_wait(waiter.as_mut()).is_pending());
        }
        drop(dropped);
        assert!(set(Some(&runtime), other_handle, false).unwrap());
        assert!(set(Some(&runtime), handle, true).unwrap());
        assert_eq!(wakes.0.load(Ordering::Relaxed), 0);
        assert!(poll_wait(waiting.as_mut()).is_pending());

        futures::executor::block_on(crate::call_builtin_async_with_outputs_in_context(
            &runtime,
            "delete",
            std::slice::from_ref(object.value()),
            0,
        ))
        .unwrap();
        assert_eq!(wakes.0.load(Ordering::Relaxed), 2);
        assert!(matches!(poll_wait(waiting.as_mut()), Poll::Ready(Ok(()))));
        assert!(matches!(poll_wait(sibling.as_mut()), Poll::Ready(Ok(()))));
        assert!(!set(Some(&runtime), handle, true).unwrap());
        assert!(matches!(
            poll_wait(wait(&invalid_alias).as_mut()),
            Poll::Ready(Ok(()))
        ));
        assert!(matches!(
            poll_wait(wait(&wrong_class).as_mut()),
            Poll::Ready(Err(_))
        ));

        let live = new_handle();
        let mut cancelled = wait(live.value());
        assert!(poll_wait(cancelled.as_mut()).is_pending());
        source.cancel(runmat_execution::CancellationReason::User);
        assert!(matches!(poll_wait(cancelled.as_mut()), Poll::Ready(Err(_))));
        let Value::HandleObject(live_handle) = live.value() else {
            unreachable!()
        };
        assert!(crate::is_handle_valid(live_handle));
    });
}
