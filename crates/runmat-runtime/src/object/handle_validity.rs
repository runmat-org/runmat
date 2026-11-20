//! Atomic publication and observation of ordinary handle retirement.
use crate::call::BuiltinArguments;
use crate::context::RuntimeContext;
use crate::execution::{await_cancellable_with_token, RootedValue};
use crate::{RuntimeError, Value, HANDLE_VALID_FLAG_PROPERTY};
use runmat_types::standard::HTML_VIEWER;
use runmat_value::HandleRef;

pub(crate) fn set(
    runtime: Option<&RuntimeContext>,
    handle: &HandleRef,
    valid: bool,
) -> Result<bool, RuntimeError> {
    if handle.class_name == HTML_VIEWER {
        // A Viewer retires only when its selected tab retires. Generic object
        // invalidation would leave the real tab open without a working handle.
        return Ok(false);
    }
    let _receiver = RootedValue::in_optional_context(Value::HandleObject(handle.clone()), runtime)?;
    let snapshot = runmat_gc::gc_with_value(&handle.target, |value| match value {
        Value::Object(object) if object.class_name() == handle.class_name.as_identity() => {
            // Native app components retire through their exact scene owners.
            (!object.graphics_receiver().is_some_and(|receiver| {
                matches!(
                    receiver.kind(),
                    runmat_value::GraphicsReceiverKind::UiTable { .. }
                        | runmat_value::GraphicsReceiverKind::AppControl { .. }
                        | runmat_value::GraphicsReceiverKind::GridLayoutOptions { .. }
                )
            }))
            .then(|| object.clone())
        }
        _ => None,
    })
    .map_err(|source| {
        crate::runtime_error::semantic_error_with_source(
            "HandleValidity",
            "cannot inspect the handle target",
            source,
        )
    })?;
    let Some(snapshot) = snapshot else {
        return Ok(false);
    };
    let mut replacement = snapshot.clone();
    crate::execution::object::replacement::replace_property(
        runtime,
        &mut replacement,
        HANDLE_VALID_FLAG_PROPERTY,
        Value::Bool(valid),
        |message, source| {
            crate::context::host_allocation::host_allocation_runtime_error(
                runtime,
                "RunMat:HandleValidityAllocation",
                message,
                source,
            )
        },
        |message| crate::runtime_error::semantic_error("HandleValidity", message),
    )?;
    let replacement = RootedValue::in_optional_context(Value::Object(replacement), runtime)?;
    // Allocation/root admission can reenter the host. Only the exact inspected
    // generation may be replaced, and no allocation runs under the GC borrow.
    let mut target = runmat_gc::gc_write_value(&handle.target).map_err(|source| {
        crate::runtime_error::semantic_error_with_source(
            "HandleValidity",
            "cannot publish the handle validity flag",
            source,
        )
    })?;
    let Value::Object(current) = &*target else {
        return Ok(false);
    };
    if !current.shares_generation_with(&snapshot) {
        return Ok(false);
    }
    runmat_gc::gc_record_handle_write(&handle.target, replacement.value());
    let retired = std::mem::replace(&mut *target, replacement.value().clone());
    if valid {
        drop(target);
    } else {
        target.publish_retirement();
    }
    drop(retired);
    Ok(true)
}

const WAITFOR: &str = "waitfor";

fn ordinary_wait_error(detail: &'static str) -> RuntimeError {
    crate::build_runtime_error(detail)
        .with_builtin(WAITFOR)
        .with_identifier("RunMat:waitfor:OrdinaryHandleRequired")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}

fn observe(handle: &HandleRef) -> Result<Option<runmat_gc::GcValueRetirement>, RuntimeError> {
    let target = runmat_gc::gc_read_value(&handle.target).map_err(|_| {
        ordinary_wait_error("waitfor: the original handle allocation is no longer available")
    })?;
    let Value::Object(object) = &*target else {
        return Err(ordinary_wait_error("waitfor: expected an ordinary handle"));
    };
    if object.class_name() != handle.class_name.as_identity()
        || object.has_native_payload()
        || handle.class_name == HTML_VIEWER
    {
        return Err(ordinary_wait_error(
            "waitfor: expected an exact ordinary handle",
        ));
    }
    // User classes must still belong to the session that issued their
    // selected constructor. An ordinary builtin base handle has no separate
    // host service or selected class product.
    if !object.class_name().is(runmat_types::standard::HANDLE)
        && !object
            .selected_class()
            .is_some_and(|facts| facts.is_handle_class())
    {
        return Err(ordinary_wait_error(
            "waitfor: expected a selected handle class",
        ));
    }
    crate::class_registry::checked_receiver_projection(object)?;
    if !crate::object_handle_flag_valid(object) {
        return Ok(None);
    }
    if !handle.valid {
        return Err(ordinary_wait_error(
            "waitfor: handle validity differs from its target",
        ));
    }
    target.observe_retirement().map(Some).map_err(|_| {
        ordinary_wait_error("waitfor: the original handle allocation is no longer available")
    })
}

impl RuntimeContext {
    /// Observe semantic deletion of an ordinary handle on the existing
    /// Runtime lane. This does not register a language builtin or acquire
    /// native callback dispatch authority.
    #[doc(hidden)]
    pub async fn wait_for_selected_ordinary_handle(
        &self,
        arguments: BuiltinArguments,
    ) -> Result<(), RuntimeError> {
        let (1, Some(Value::HandleObject(handle))) = (arguments.len(), arguments.first()) else {
            return Err(ordinary_wait_error("waitfor: expected one ordinary handle"));
        };
        crate::context::host_allocation::require_unbounded_workspace(
            Some(self),
            WAITFOR,
            "waiting for an ordinary handle needs an unbounded workspace",
        )?;
        if self.execution_assignment().is_some() {
            return Err(ordinary_wait_error(
                "waitfor: ordinary handle has no remote wait owner",
            ));
        }
        #[cfg(feature = "plot-core")]
        if self.graphics_callback_mutation().is_some() {
            return Err(ordinary_wait_error(
                "waitfor: ordinary handle has no nested graphics wait owner",
            ));
        }
        let cancellation = self.cancellation();
        self.scope(async {
            let cancelled = |error: crate::execution::ExecutionServiceError| {
                error.into_runtime_error_in_context(Some(self))
            };
            if cancellation.is_cancelled() {
                return Err(cancelled(
                    crate::execution::ExecutionServiceError::Cancelled,
                ));
            }
            if let Some(retirement) = observe(handle)? {
                await_cancellable_with_token(&cancellation, retirement.retired())
                    .await
                    .map_err(cancelled)?;
            }
            Ok(())
        })
        .await?;
        drop(arguments);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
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
                        BuiltinArguments::from_borrowed(
                            std::slice::from_ref(value),
                            Some(&runtime),
                        )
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
}
