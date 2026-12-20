use super::*;
use crate::execution::RootedValueSequence;
use runmat_types::{ForeignAffinity, ForeignLifetime, ForeignOwnership, ForeignTypeIdentity};
use runmat_value::{ForeignRef, ForeignResourceKey, ForeignResourceRelease};
use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::sync::Arc;

#[test]
fn serial_pool_ranges_reject_before_changing_pool_state() {
    let service = RuntimeExecutionService::new();
    for (minimum, maximum) in [(2, 4), (0, 1), (4, 1)] {
        assert!(service
            .ensure_pool_range(None, minimum, maximum, None)
            .is_err());
        assert!(service.current_pool().unwrap().is_none());
    }
    let first = service.ensure_pool_range(None, 1, 4, None).unwrap();
    assert_eq!(first.workers, 1);
    assert!(service.ensure_pool_range(None, 2, 4, None).is_err());
    assert_eq!(service.current_pool().unwrap().unwrap(), first);
    assert!(service
        .ensure_pool_range(Some(PoolBackend::LocalProcesses), 1, 4, None)
        .is_err());
    assert_eq!(service.current_pool().unwrap().unwrap(), first);
}

thread_local! {
    static REENTRANT_DEFERRED_SERVICE: RefCell<Option<Rc<RuntimeExecutionService>>> =
        const { RefCell::new(None) };
    static REENTRANT_DEFERRED_RELEASES: Cell<usize> = const { Cell::new(0) };
    static REENTRANT_DEFERRED_OBSERVED_UNLOCKED: Cell<bool> = const { Cell::new(false) };
}

impl RuntimeExecutionService {
    fn retained_values(&self) -> Option<Vec<Value>> {
        let mut values = Vec::new();
        self.visit_retained_values(&mut |value| {
            values.push(value.clone());
            Some(())
        })?;
        Some(values)
    }
}

impl DeferredInvocation {
    fn retained_values(&self) -> Vec<Value> {
        let mut values = Vec::new();
        self.visit_retained_values(&mut |value| {
            values.push(value.clone());
            Some(())
        })
        .unwrap();
        values
    }
}

fn deferred_call(function: usize, arguments: Vec<Value>) -> DeferredCall {
    DeferredCall {
        spawn_safety: runmat_types::SpawnSafetyFact::RequiresIsolation,
        invocation: DeferredInvocation::callable(
            crate::call::descriptor::CallableDescriptor::resolved(
                runmat_types::CallableIdentity::BoundFunction(runmat_types::FunctionId(function)),
                arguments,
                1,
                runmat_types::CallableFallbackPolicy::None,
                crate::call::descriptor::CallableCallKind::Direct,
            ),
        ),
        retry: runmat_execution::RetryPolicy::Never,
        program_revision: None,
        environment: runmat_execution::EnvironmentSnapshot::default(),
        console: None,
        capabilities: Default::default(),
        program: DeferredProgram::Local,
    }
}

#[derive(Debug)]
struct ReentrantDeferredRelease;

impl ForeignResourceRelease for ReentrantDeferredRelease {
    fn release(&self, _key: &ForeignResourceKey) {
        REENTRANT_DEFERRED_RELEASES.set(REENTRANT_DEFERRED_RELEASES.get() + 1);
        let service = REENTRANT_DEFERRED_SERVICE.with(|current| current.borrow().clone());
        let unlocked = service.is_some_and(|service| service.state.try_lock().is_ok());
        REENTRANT_DEFERRED_OBSERVED_UNLOCKED.set(unlocked);
    }
}

fn reentrant_foreign(release: Arc<ReentrantDeferredRelease>) -> Value {
    Value::Foreign(ForeignRef::managed(
        ForeignResourceKey {
            host_identity: "deferred-release-probe".into(),
            handle: 7,
            generation: 1,
        },
        ForeignTypeIdentity {
            family: "native-ffi".into(),
            name: "test.deferred".into(),
            version: 1,
        },
        ForeignOwnership::Shared,
        ForeignAffinity::AnyThread,
        ForeignLifetime::Session,
        release,
    ))
}

#[test]
fn draining_scope_retires_deferred_values_after_unlocking_service_state() {
    let service = Rc::new(RuntimeExecutionService::new());
    REENTRANT_DEFERRED_SERVICE.with(|current| {
        *current.borrow_mut() = Some(Rc::clone(&service));
    });
    REENTRANT_DEFERRED_RELEASES.set(0);
    REENTRANT_DEFERRED_OBSERVED_UNLOCKED.set(false);
    service
        .create_future(deferred_call(
            1,
            vec![reentrant_foreign(Arc::new(ReentrantDeferredRelease))],
        ))
        .unwrap();

    service.drain_scope(CancellationReason::Shutdown);

    assert_eq!(REENTRANT_DEFERRED_RELEASES.get(), 1);
    assert!(REENTRANT_DEFERRED_OBSERVED_UNLOCKED.get());
    REENTRANT_DEFERRED_SERVICE.with(|current| {
        current.borrow_mut().take();
    });
}

#[test]
fn retained_values_cover_deferred_callable_and_completed_outputs() {
    let service = RuntimeExecutionService::new();
    let mut call = deferred_call(1, vec![Value::String("argument".into())]);
    let DeferredInvocation::Callable(descriptor) = &mut call.invocation else {
        unreachable!()
    };
    descriptor.target =
        crate::call::descriptor::CallableTarget::FevalForward(Value::String("callable".into()));
    let future = service.create_future(call).unwrap();
    assert_eq!(
        service.retained_values(),
        Some(vec![
            Value::String("argument".into()),
            Value::String("callable".into())
        ])
    );
    let action = service
        .begin_await(Value::Future(future.clone().into()))
        .unwrap();
    let AwaitAction::ExecuteFuture { call, .. } = action else {
        panic!("execute deferred call")
    };
    assert_eq!(call.invocation.retained_values().len(), 2);
    service
        .complete_future(
            (&future).into(),
            Ok(RootedValueSequence::new(
                runmat_value::ValueSequence::single(Value::String("output".into())).unwrap(),
            )
            .unwrap()),
        )
        .unwrap();
    assert_eq!(
        service.retained_values(),
        Some(vec![Value::String("output".into())])
    );
    service
        .cancel(&Value::Future(future.into()), CancellationReason::User)
        .unwrap();
    // A late cancellation cannot discard a published, refetchable result.
    assert_eq!(
        service.retained_values(),
        Some(vec![Value::String("output".into())])
    );
}

#[test]
fn retained_values_fail_closed_during_service_mutation() {
    let service = RuntimeExecutionService::new();
    let _state = service.state.lock().unwrap();
    assert!(service.retained_values().is_none());
}

#[test]
fn services_reject_handles_from_another_scope() {
    let first = RuntimeExecutionService::new();
    let second = RuntimeExecutionService::new();
    let future = first.create_future(deferred_call(1, vec![])).unwrap();
    assert_eq!(
        second.spawn(&future),
        Err(ExecutionServiceError::ForeignScope)
    );
}

#[test]
fn future_task_lifecycle_is_backed_by_service_state() {
    let service = RuntimeExecutionService::new();
    let mut rejected_call = deferred_call(7, vec![Value::Num(3.0)]);
    rejected_call.spawn_safety = runmat_types::SpawnSafetyFact::NotSpawnSafe {
        reason: runmat_types::SpawnSafetyReason::MutableLexicalCapture,
    };
    let rejected = service.create_future(rejected_call).unwrap();
    assert_eq!(
        service.spawn(&rejected),
        Err(ExecutionServiceError::SpawnUnsafe(
            runmat_types::SpawnSafetyReason::MutableLexicalCapture,
        ))
    );
    assert!(service.state.lock().unwrap().tasks.is_empty());
    assert_eq!(
        service.inspect_future(&rejected).unwrap().state,
        ExecutionHandleState::Deferred
    );
    // Local awaiting does not request isolated scheduling or discard the
    // original lexical owner. Refusing spawn must leave that path intact.
    assert!(matches!(
        service.begin_await(Value::Future(rejected.into())),
        Ok(AwaitAction::ExecuteFuture { .. })
    ));
    let future = service
        .create_future(deferred_call(7, vec![Value::Num(3.0)]))
        .unwrap();
    let mut altered = future.clone();
    altered.outputs.requested_outputs += 1;
    assert_eq!(
        service.spawn(&altered),
        Err(ExecutionServiceError::InvalidOutputContract)
    );
    assert!(service.state.lock().unwrap().tasks.is_empty());
    let task = service.spawn(&future).unwrap();
    let action = service
        .begin_await(Value::Task(task.clone().into()))
        .unwrap();
    let AwaitAction::ExecuteFuture { handle, call } = action else {
        panic!("expected deferred execution");
    };
    assert_eq!(handle.completion_ref(), (&future).into());
    let DeferredInvocation::Callable(descriptor) = call.invocation else {
        panic!("expected callable deferred invocation")
    };
    assert!(
        matches!(&descriptor.target, crate::call::descriptor::CallableTarget::Resolved { identity, .. }
            if matches!(identity.as_identity(), runmat_types::CallableIdentity::BoundFunction(runmat_types::FunctionId(7))))
    );
    service
        .complete_future(
            (&future).into(),
            Ok(RootedValueSequence::new(
                runmat_value::ValueSequence::single(Value::Num(9.0)).unwrap(),
            )
            .unwrap()),
        )
        .unwrap();
    let completed = service
        .begin_await(Value::Future(future.clone().into()))
        .unwrap();
    for alias in [
        Value::Future(future.clone().into()),
        Value::Task(task.clone().into()),
    ] {
        service.cancel(&alias, CancellationReason::User).unwrap();
        assert_eq!(service.begin_await(alias), Ok(completed.clone()));
    }
    service.drain_scope(CancellationReason::Shutdown);
    assert_eq!(
        service.inspect_future(&future).unwrap().state,
        ExecutionHandleState::Finished
    );
    assert_eq!(
        service.inspect_task(&task).unwrap().state,
        ExecutionHandleState::Finished
    );
    assert_eq!(
        service.begin_await(Value::Task(task.into())),
        Ok(AwaitAction::Completed(
            RootedValueSequence::new(runmat_value::ValueSequence::single(Value::Num(9.0)).unwrap())
                .unwrap()
        ))
    );
    let failed = service.create_future(deferred_call(7, vec![])).unwrap();
    let failed_task = service.spawn(&failed).unwrap();
    assert!(matches!(
        service
            .begin_await(Value::Task(failed_task.clone().into()))
            .unwrap(),
        AwaitAction::ExecuteFuture { .. }
    ));
    let failure = ExecutionServiceError::Failed("original task failure".into());
    service
        .complete_future((&failed).into(), Err(failure.clone()))
        .unwrap();
    for alias in [
        Value::Future(failed.clone().into()),
        Value::Task(failed_task.clone().into()),
    ] {
        service.cancel(&alias, CancellationReason::User).unwrap();
        service.drain_scope(CancellationReason::Shutdown);
        assert_eq!(service.begin_await(alias), Err(failure.clone()));
    }
    assert_eq!(
        service.inspect_task(&failed_task).unwrap().state,
        ExecutionHandleState::Failed
    );

    // A genuinely active cancellation remains terminal through both aliases,
    // and late execution completion cannot resurrect it.
    let active = service.create_future(deferred_call(7, vec![])).unwrap();
    let active_task = service.spawn(&active).unwrap();
    assert!(matches!(
        service
            .begin_await(Value::Task(active_task.clone().into()))
            .unwrap(),
        AwaitAction::ExecuteFuture { .. }
    ));
    service
        .cancel(
            &Value::Task(active_task.clone().into()),
            CancellationReason::User,
        )
        .unwrap();
    assert!(service
        .complete_future((&active).into(), Err(failure))
        .is_err());
    for alias in [
        Value::Future(active.into()),
        Value::Task(active_task.clone().into()),
    ] {
        service
            .cancel(&alias, CancellationReason::Shutdown)
            .unwrap();
        assert_eq!(
            service.begin_await(alias),
            Err(ExecutionServiceError::Cancelled)
        );
    }
    assert_eq!(
        service.inspect_task(&active_task).unwrap().state,
        ExecutionHandleState::Cancelled
    );
}

#[test]
fn await_handoff_moves_the_original_environment_without_cloning() {
    let environment =
        runmat_execution::EnvironmentSnapshot::new(vec![("NAME".into(), "original".into())])
            .unwrap();
    let environment_pointer = environment.entries()[0].1.as_ptr();
    let service = RuntimeExecutionService::new();
    let mut call = deferred_call(7, vec![Value::Num(3.0)]);
    call.environment = environment;
    let future = service.create_future(call).unwrap();
    let AwaitAction::ExecuteFuture { handle, call } = service
        .begin_await(Value::Future(future.clone().into()))
        .unwrap()
    else {
        panic!("original future did not enter execution")
    };
    assert_eq!(
        handle.completion_ref(),
        crate::execution::FutureCompletionRef::from(&future)
    );
    assert_eq!(
        call.environment.entries()[0].1.as_ptr(),
        environment_pointer
    );
    assert!(service.begin_await(Value::Future(future.into())).is_err());
}

#[test]
fn completed_future_preserves_zero_one_and_many_output_cardinalities() {
    for values in [
        Vec::new(),
        vec![Value::Num(1.0)],
        vec![Value::Num(1.0), Value::Num(2.0), Value::Num(3.0)],
    ] {
        let service = RuntimeExecutionService::new();
        let future = service
            .create_future(deferred_call(1, Vec::new()))
            .expect("create future");
        let action = service
            .begin_await(Value::Future(future.clone().into()))
            .expect("start future");
        assert!(matches!(action, AwaitAction::ExecuteFuture { .. }));
        service
            .complete_future(
                (&future).into(),
                Ok(RootedValueSequence::new(
                    runmat_value::ValueSequence::comma_separated(values.clone()).unwrap(),
                )
                .unwrap()),
            )
            .expect("complete future");
        let AwaitAction::Completed(sequence) = service
            .begin_await(Value::Future(future.into()))
            .expect("consume completion")
        else {
            panic!("expected completed future");
        };
        assert_eq!(sequence.value().as_slice(), values.as_slice());
    }
}

#[test]
fn completed_future_state_roots_handle_outputs_until_service_discard() {
    runmat_gc::gc_test_context(|| {
        let service = RuntimeExecutionService::new();
        let future = service
            .create_future(deferred_call(1, Vec::new()))
            .expect("create future");
        assert!(matches!(
            service
                .begin_await(Value::Future(future.clone().into()))
                .expect("start future"),
            AwaitAction::ExecuteFuture { .. }
        ));

        let initial = runmat_gc::gc_allocate_rooted(Value::String("retained".into()))
            .expect("allocate rooted payload");
        let handle = initial.handle();
        let output = Value::HandleObject(runmat_value::HandleRef {
            class_name: "CompletionHandle".into(),
            target: handle,
            valid: true,
        });
        service
            .complete_future(
                (&future).into(),
                Ok(RootedValueSequence::new(
                    runmat_value::ValueSequence::single(output).expect("valid output"),
                )
                .expect("root output")),
            )
            .expect("complete future");
        initial.unroot().expect("transfer root to service state");

        runmat_gc::gc_collect_major().expect("collect with stored completion");
        assert_eq!(
            runmat_gc::gc_clone_value(&handle).expect("service retains completion root"),
            Value::String("retained".into())
        );

        drop(service);
        runmat_gc::gc_collect_major().expect("collect after service discard");
        assert!(runmat_gc::gc_clone_value(&handle).is_err());
    });
}

#[test]
fn completed_await_owns_output_after_state_cancel_and_observer_collection() {
    thread_local! {
        static CLAIMED_RESULT_HANDLE: std::cell::Cell<Option<runmat_gc::GcHandle>> = const {
            std::cell::Cell::new(None)
        };
    }
    runmat_gc::gc_test_context(|| {
        let service = RuntimeExecutionService::new();
        let future = service
            .create_future(deferred_call(1, Vec::new()))
            .expect("create future");
        assert!(matches!(
            service.begin_await(Value::Future(future.clone().into())),
            Ok(AwaitAction::ExecuteFuture { .. })
        ));
        let initial = runmat_gc::gc_allocate_rooted(Value::String("awaited".into()))
            .expect("allocate managed result");
        let handle = initial.handle();
        let result = RootedValueSequence::new(
            runmat_value::ValueSequence::single(Value::HandleObject(runmat_value::HandleRef {
                class_name: "AwaitedHandle".into(),
                target: handle,
                valid: true,
            }))
            .expect("single result"),
        )
        .expect("root result");
        service
            .complete_future((&future).into(), Ok(result))
            .expect("publish completion");
        initial.unroot().expect("transfer initial root");

        let AwaitAction::Completed(claimed) = service
            .begin_await(Value::Future(future.clone().into()))
            .expect("claim completed result")
        else {
            panic!("expected completed result")
        };
        let control =
            runmat_gc::gc_allocate_rooted(Value::Num(1.0)).expect("allocate observer trigger");
        let control_handle = control.handle();
        let control_identity = (control_handle.addr(), control_handle.epoch());
        CLAIMED_RESULT_HANDLE.with(|slot| slot.set(Some(handle)));
        let observed = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let observed_callback = std::sync::Arc::clone(&observed);
        let _observer =
            runmat_gc::RootRetirementObserver::register(std::sync::Arc::new(move |event| {
                let runmat_gc::RootRetirement::Explicit(trigger) = event else {
                    return;
                };
                let Some(handle) = CLAIMED_RESULT_HANDLE.with(std::cell::Cell::get) else {
                    return;
                };
                if (trigger.addr(), trigger.epoch()) != control_identity
                    || observed_callback.swap(true, std::sync::atomic::Ordering::SeqCst)
                {
                    return;
                }
                runmat_gc::gc_collect_major().expect("collect during state cancellation");
                assert_eq!(
                    runmat_gc::gc_clone_value(&handle)
                        .expect("claimed result is rooted during cancellation"),
                    Value::String("awaited".into())
                );
            }))
            .expect("register collecting observer");
        service
            .cancel(&Value::Future(future.into()), CancellationReason::User)
            .expect("completed cancellation preserves the terminal result");
        // Completed aliases retain their original result. Retire the
        // service owner, not that immutable outcome, while the claimant
        // independently keeps its managed result rooted.
        drop(service);
        control.unroot().expect("trigger collecting observer");
        assert!(observed.load(std::sync::atomic::Ordering::SeqCst));
        runmat_gc::gc_collect_major().expect("collect while claimant owns result");
        assert_eq!(
            runmat_gc::gc_clone_value(&handle).expect("claimed result remains live"),
            Value::String("awaited".into())
        );
        drop(claimed);
        runmat_gc::gc_collect_major().expect("collect after claimant release");
        assert!(runmat_gc::gc_clone_value(&handle).is_err());
        CLAIMED_RESULT_HANDLE.with(|slot| slot.set(None));
    });
}

#[test]
fn cloned_invocation_context_inherits_exact_service() {
    let service: std::rc::Rc<dyn RuntimeExecutionServices> =
        std::rc::Rc::new(RuntimeExecutionService::new());
    let parent = crate::context::RuntimeContext::new(service);
    let nested = parent.clone();
    assert_eq!(parent.execution().scope_id(), nested.execution().scope_id());
}

#[test]
fn independently_created_thread_sessions_have_distinct_scopes() {
    let first = std::thread::spawn(|| RuntimeExecutionService::new().scope_id())
        .join()
        .unwrap();
    let second = std::thread::spawn(|| RuntimeExecutionService::new().scope_id())
        .join()
        .unwrap();
    assert_ne!(first, second);
}

#[test]
fn scope_drain_cancels_unfinished_children() {
    let service = RuntimeExecutionService::new();
    let future = service.create_future(deferred_call(1, vec![])).unwrap();
    service.drain_scope(CancellationReason::Shutdown);
    assert_eq!(
        service.begin_await(Value::Future(future.into())),
        Err(ExecutionServiceError::Cancelled)
    );
}

#[test]
fn serial_pool_lifecycle_fences_stale_handles() {
    let service = RuntimeExecutionService::new();
    assert!(service.current_pool().unwrap().is_none());
    let first = service.ensure_pool(PoolRequest::automatic()).unwrap();
    assert_eq!(first.backend, PoolBackend::Serial);
    assert_eq!(first.workers, 1);
    service.close_pool(&first.handle).unwrap();
    assert!(service.current_pool().unwrap().is_none());
    assert_eq!(
        service.close_pool(&first.handle),
        Err(ExecutionServiceError::UnknownHandle)
    );
    let reopened = service.ensure_pool(PoolRequest::automatic()).unwrap();
    assert_ne!(first.handle.generation, reopened.handle.generation);
}
