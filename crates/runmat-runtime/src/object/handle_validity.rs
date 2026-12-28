//! Atomic publication and observation of ordinary handle retirement.
use crate::call::BuiltinArguments;
use crate::context::RuntimeContext;
use crate::execution::{await_cancellable_with_token, RootedValue};
use crate::{RuntimeError, Value, HANDLE_VALID_FLAG_PROPERTY};
use futures::future::{select, Either};
use runmat_execution::cancellation::CancellationToken;
use runmat_types::standard::{HTML_VIEWER, MATLAB_PROJECT};
use runmat_value::HandleRef;

use super::stored_property_wait::{ObjectCommits, PropertyCondition, PropertyWait};

/// Read an issued graphics handle's identity without granting property access.
pub(crate) fn graphics_handle_lease(
    handle: &HandleRef,
) -> Option<runmat_value::GraphicsReceiverRef> {
    runmat_gc::gc_with_value(&handle.target, |target| match target {
        Value::Object(object) => object.graphics_receiver().cloned(),
        _ => None,
    })
    .ok()
    .flatten()
}

pub(crate) fn set(
    runtime: Option<&RuntimeContext>,
    handle: &HandleRef,
    valid: bool,
) -> Result<bool, RuntimeError> {
    publish(runtime, handle, valid, |_| Ok(()))
}

/// Release class-owned references in the same generation that invalidates
/// every alias. Failed preparation leaves the original object intact.
pub(crate) fn retire_with(
    runtime: &RuntimeContext,
    handle: &HandleRef,
    prepare: impl FnOnce(&mut runmat_value::ObjectInstance) -> Result<(), RuntimeError>,
) -> Result<bool, RuntimeError> {
    publish(Some(runtime), handle, false, prepare)
}

fn publish(
    runtime: Option<&RuntimeContext>,
    handle: &HandleRef,
    valid: bool,
    prepare: impl FnOnce(&mut runmat_value::ObjectInstance) -> Result<(), RuntimeError>,
) -> Result<bool, RuntimeError> {
    if handle.class_name == HTML_VIEWER || handle.class_name == MATLAB_PROJECT {
        // These receivers retire through their selected host owner. The
        // ordinary object flag cannot close or revive that authority.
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
                        | runmat_value::GraphicsReceiverKind::Menu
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
    prepare(&mut replacement)?;
    crate::execution::object::replacement::replace_handle_validity(
        runtime,
        &mut replacement,
        valid,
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
    if !current.shares_generation_with(&snapshot) || valid && target.is_retired() {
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

pub(crate) fn require_language_property(name: &str) -> Result<(), RuntimeError> {
    if name == HANDLE_VALID_FLAG_PROPERTY {
        return Err(reserved_property_error());
    }
    Ok(())
}

fn reserved_property_error() -> RuntimeError {
    crate::build_runtime_error("handle validity is reserved for Runtime lifecycle operations")
        .with_identifier("RunMat:ReservedHandleProperty")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}

fn ordinary_wait_error(detail: &'static str) -> RuntimeError {
    crate::build_runtime_error(detail)
        .with_builtin(WAITFOR)
        .with_identifier("RunMat:waitfor:OrdinaryHandleRequired")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}

struct PendingObservation {
    retirement: runmat_gc::GcValueRetirement,
    property: Option<(PropertyCondition, PropertyWait)>,
}

fn observe(
    handle: &HandleRef,
    condition: Option<&PropertyCondition>,
) -> Result<Option<PendingObservation>, RuntimeError> {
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
    let selected = crate::class_registry::checked_receiver_projection(object)?;
    if selected.as_ref().is_some_and(|selected| {
        selected
            .receiver_property(object.class_name(), &HANDLE_VALID_FLAG_PROPERTY.into())
            .is_some()
    }) || object.has_dynamic_property(HANDLE_VALID_FLAG_PROPERTY)
    {
        return Err(reserved_property_error());
    }
    let live = crate::object_handle_flag_valid(object);
    if live && !handle.valid {
        return Err(ordinary_wait_error(
            "waitfor: handle validity differs from its target",
        ));
    }
    let observation = target.observe_retirement().map_err(|_| {
        ordinary_wait_error("waitfor: the original handle allocation is no longer available")
    })?;
    if live != observation.is_some() {
        return Err(ordinary_wait_error(
            "waitfor: the stored flag does not prove exact handle retirement",
        ));
    }
    let Some(retirement) = observation else {
        return Ok(None);
    };
    let property = if let Some(condition) = condition {
        let Some(property) = condition.register(&target, object, selected.as_ref())? else {
            return Ok(None);
        };
        Some((condition.clone(), property))
    } else {
        None
    };
    Ok(Some(PendingObservation {
        retirement,
        property,
    }))
}

/// The original rooted handle, exact observation, and invocation. Obtaining
/// this request does not confer any authority over a graphics callback.
#[doc(hidden)]
pub struct OrdinaryHandleWaitRequest {
    arguments: BuiltinArguments,
    observation: PendingObservation,
    runtime: crate::context::RuntimeContextLocalId,
    generation: CancellationToken,
}

impl OrdinaryHandleWaitRequest {
    #[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
    pub(crate) fn generation(&self) -> &CancellationToken {
        &self.generation
    }

    pub(crate) async fn wait(self, runtime: &RuntimeContext) -> Result<(), RuntimeError> {
        if self.runtime != runtime.local_identity()
            || !self.generation.same_generation(&runtime.cancellation())
        {
            return Err(ordinary_wait_error(
                "waitfor: the selected ordinary handle invocation changed",
            ));
        }
        let receiver = self.arguments[0].clone();
        let pending = async {
            let retirement = self.observation.retirement.retired();
            let property = async {
                match &self.observation.property {
                    // A property match before retirement stays visible even if
                    // both events occurred before this invocation next polled.
                    Some((_, PropertyWait::Stored(watch))) => watch.result().await,
                    Some((condition, PropertyWait::Dependent(commits))) => {
                        dependent_property(runtime, receiver, condition, commits).await
                    }
                    Some((_, PropertyWait::Blocked)) | None => std::future::pending().await,
                }
            };
            let property = std::pin::pin!(property);
            let retirement = std::pin::pin!(retirement);
            match select(property, retirement).await {
                Either::Left((result, _)) => result,
                Either::Right(((), _)) => Ok(()),
            }
        };
        let result = await_cancellable_with_token(&self.generation, pending)
            .await
            .map_err(|error| error.into_runtime_error_in_context(Some(runtime)))?;
        drop(self.arguments);
        result
    }
}

/// Re-run a dependent property's getter after each commit to the original
/// object. A getter that stores into its own object does not schedule
/// another evaluation: the commit count is read after each getter returns.
async fn dependent_property(
    runtime: &RuntimeContext,
    receiver: Value,
    condition: &PropertyCondition,
    commits: &ObjectCommits,
) -> Result<(), RuntimeError> {
    let read = |receiver: Value| {
        crate::builtins::structs::core::getfield::get_member_value_in_context(
            Some(runtime),
            receiver,
            condition.name(),
            None,
        )
    };
    let initial = read(receiver.clone()).await?;
    if condition.expected_matches(initial.value()) {
        return Ok(());
    }
    let mut seen = commits.count();
    loop {
        commits.after(seen).await;
        let current = match read(receiver.clone()).await {
            Ok(current) => current,
            // Deletion ends the wait; a getter on the deleted object fails.
            Err(_)
                if matches!(&receiver, Value::HandleObject(handle)
                if !crate::is_handle_valid(handle)) =>
            {
                return Ok(());
            }
            Err(error) => return Err(error),
        };
        seen = commits.count();
        let matched = if condition.has_expected() {
            condition.expected_matches(current.value())
        } else {
            !crate::builtins::logical::rel::isequal::values_equal(
                initial.value(),
                current.value(),
                true,
            )
        };
        if matched {
            return Ok(());
        }
    }
}

impl RuntimeContext {
    /// Observe semantic deletion or a selected stored-property commit on the
    /// existing Runtime lane. This does not register a builtin or acquire
    /// native callback dispatch authority from the handle. A nested call
    /// borrows only its already-selected callback's native authority.
    #[doc(hidden)]
    pub async fn wait_for_selected_ordinary_handle(
        &self,
        arguments: BuiltinArguments,
    ) -> Result<(), RuntimeError> {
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
        let cancellation = self.cancellation();
        self.scope(async move {
            if cancellation.is_cancelled() {
                return Err(crate::execution::ExecutionServiceError::Cancelled
                    .into_runtime_error_in_context(Some(self)));
            }
            let (1..=3, Some(Value::HandleObject(handle))) = (arguments.len(), arguments.first())
            else {
                return Err(ordinary_wait_error(
                    "waitfor: expected an ordinary handle and optional property and value",
                ));
            };
            let condition = PropertyCondition::prepare(&arguments)?;
            let Some(observation) = observe(handle, condition.as_ref())? else {
                return Ok(());
            };
            let request = OrdinaryHandleWaitRequest {
                arguments,
                observation,
                runtime: self.local_identity(),
                generation: cancellation,
            };
            #[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
            {
                let selected_callback = self.graphics_callback_mutation().is_some();
                #[cfg(feature = "app-ui")]
                let selected_callback =
                    selected_callback || self.foreground_graphics_lifecycle().is_some();
                if selected_callback {
                    let host = self
                        .service_ports()
                        .require_graphics_presentation(WAITFOR)
                        .map_err(crate::context::RuntimeCapabilityError::into_runtime_error)?;
                    return host.prepare_native_nested_handle_wait(self, request)?.await;
                }
            }
            // In the Browser, a wait inside a callback blocks on that
            // callback's stack and runs the callbacks of later page input.
            #[cfg(runmat_surface_host)]
            if let Some(queue) = self
                .service_ports()
                .graphics_callback_queue()
                .and_then(|queue| queue.upgrade())
                .filter(|queue| queue.has_active_callback())
            {
                return queue
                    .drive_selected_graphics_wait(self, request.wait(self))
                    .await;
            }
            if self
                .service_ports()
                .graphics_callback_queue()
                .and_then(|queue| queue.upgrade())
                .is_some_and(|queue| queue.has_active_callback())
            {
                return Err(ordinary_wait_error(
                    "waitfor: this callback does not have a selected native wait owner",
                ));
            }
            request.wait(self).await
        })
        .await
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
            let error = futures::executor::block_on(
                crate::object::resolve::store_member_traced_in_context(
                    &runtime,
                    object.value().clone(),
                    HANDLE_VALID_FLAG_PROPERTY.into(),
                    Value::Bool(false),
                    None,
                ),
            )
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
                target.replace_property_unbounded(
                    HANDLE_VALID_FLAG_PROPERTY.into(),
                    Value::Bool(false),
                );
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
}
