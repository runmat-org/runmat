use super::*;
use crate::context::RuntimeExecutionStack;
use crate::execution::RuntimeExecutionService;
use runmat_execution::profiling::{
    current_command_profiling, CommandProfilingRoot, ProviderObservationTerminal,
};
use runmat_types::SourceId;
use std::rc::Rc;
use std::sync::Arc;
use std::task::Wake;

struct NoopWake;

struct ExecutionProvider {
    id: &'static str,
    device_id: u32,
}

impl runmat_accelerate_api::AccelProvider for ExecutionProvider {
    fn upload(
        &self,
        _host: &runmat_accelerate_api::HostTensorView,
    ) -> anyhow::Result<runmat_accelerate_api::GpuTensorHandle> {
        anyhow::bail!("not used")
    }

    fn download<'a>(
        &'a self,
        _handle: &'a runmat_accelerate_api::GpuTensorHandle,
    ) -> runmat_accelerate_api::AccelDownloadFuture<'a> {
        Box::pin(async { anyhow::bail!("not used") })
    }

    fn device_info(&self) -> String {
        self.id.into()
    }

    fn device_id(&self) -> u32 {
        self.device_id
    }

    fn device_info_struct(&self) -> runmat_accelerate_api::ApiDeviceInfo {
        runmat_accelerate_api::ApiDeviceInfo {
            device_id: self.device_id,
            name: self.id.into(),
            vendor: "RunMat".into(),
            memory_bytes: Some(4096),
            backend: Some("test".into()),
        }
    }

    fn execution_accelerator_device(
        &self,
        inventory_epoch: u64,
    ) -> anyhow::Result<Option<runmat_execution::resource::AcceleratorDevice>> {
        runmat_accelerate_api::execution_accelerator_device(
            self,
            self.id,
            "1.0.0",
            runmat_accelerate_api::ExecutionProviderContract::GenericComputeV1,
            &format!("test-device-{}", self.device_id),
            &format!("test-device-{}", self.device_id),
            inventory_epoch,
        )
    }
}

static LEASED_PROVIDER: ExecutionProvider = ExecutionProvider {
    id: "runmat.test.leased",
    device_id: 901,
};
static OTHER_PROVIDER: ExecutionProvider = ExecutionProvider {
    id: "runmat.test.other",
    device_id: 902,
};

impl Wake for NoopWake {
    fn wake(self: Arc<Self>) {}
}

#[test]
fn nested_runtime_guards_restore_exact_command_profiling_owner() {
    let first_receipt = CommandProfilingRoot::new();
    let second_receipt = CommandProfilingRoot::new();
    let first = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()))
        .with_command_profiling(first_receipt.receipt());
    let second = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()))
        .with_command_profiling(second_receipt.receipt());
    let _first = first.enter();
    let second_guard = second.enter();
    current_command_profiling()
        .expect("second selected")
        .begin_provider_operation()
        .expect("second contribution")
        .complete(ProviderObservationTerminal::Failed);
    drop(second_guard);
    current_command_profiling()
        .expect("first restored")
        .begin_provider_operation()
        .expect("first contribution")
        .complete(ProviderObservationTerminal::Missing);
    assert_eq!(
        first_receipt
            .seal()
            .observations
            .expect("first valid")
            .missing,
        1
    );
    assert_eq!(
        second_receipt
            .seal()
            .observations
            .expect("second valid")
            .failed,
        1
    );
}

#[test]
fn scheduled_context_authorizes_only_its_exact_accelerator_lease() {
    use runmat_accelerate_api::AccelProvider as _;
    use runmat_execution::identity::{AttemptId, ExecutionScopeId, PoolId, TaskId, WorkerId};
    use runmat_execution::resource::{AcceleratorDeviceLease, ResourceAssignment};

    let runtime = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    let attempt_id = AttemptId::derive(&[b"provider-authorization"]);
    let device = LEASED_PROVIDER
        .execution_accelerator_device(7)
        .unwrap()
        .unwrap();
    let lease = AcceleratorDeviceLease::for_attempt(attempt_id, 11, &device).unwrap();
    let assignment = runmat_execution::ProgramExecutionAssignment {
        scope_id: ExecutionScopeId::derive(&[b"scope"]),
        pool_id: PoolId::derive(&[b"pool"]),
        task_id: TaskId::derive(&[b"task"]),
        attempt_id,
        worker_id: WorkerId::derive(&[b"worker"]),
        backend: runmat_execution::PoolBackend::LocalProcesses,
        resources: ResourceAssignment {
            accelerator_leases: vec![lease],
        },
    };

    let _context = runtime.enter();
    assert_eq!(
        execution_provider_authorization(
            runmat_accelerate_api::ExecutionProviderAdmission::Provider(&LEASED_PROVIDER)
        ),
        runmat_accelerate_api::ExecutionProviderAuthorization::Unrestricted
    );
    let _assignment = runtime.enter_execution_assignment(Some(assignment));
    assert_eq!(
        execution_provider_authorization(
            runmat_accelerate_api::ExecutionProviderAdmission::Provider(&LEASED_PROVIDER)
        ),
        runmat_accelerate_api::ExecutionProviderAuthorization::Allowed
    );
    assert_eq!(
        execution_provider_authorization(
            runmat_accelerate_api::ExecutionProviderAdmission::Provider(&OTHER_PROVIDER)
        ),
        runmat_accelerate_api::ExecutionProviderAuthorization::Denied
    );
}

#[test]
fn synchronous_context_guard_restores_the_previous_context() {
    let first = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    let second = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    let first_scope = first.execution().scope_id();
    let second_scope = second.execution().scope_id();
    let owner = super::super::legacy::active_local_identity;
    assert_eq!(owner(), None);
    {
        let _first = first.enter();
        assert_eq!(owner(), Some(first.local_identity()));
        assert_eq!(
            active_runtime_context().unwrap().execution().scope_id(),
            first_scope
        );
        {
            let _second = second.enter();
            assert_eq!(owner(), Some(second.local_identity()));
            assert_eq!(
                active_runtime_context().unwrap().execution().scope_id(),
                second_scope
            );
        }
        assert_eq!(owner(), Some(first.local_identity()));
        assert_eq!(
            active_runtime_context().unwrap().execution().scope_id(),
            first_scope
        );
    }
    assert!(active_runtime_context().is_none());
    assert_eq!(owner(), None);
}

#[test]
fn execution_stack_guard_restores_nested_stack_state() {
    let runtime = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    assert_eq!(runtime.execution_stack(), RuntimeExecutionStack::Process);
    {
        let _segmented = runtime.enter_execution_stack(RuntimeExecutionStack::Segmented);
        assert_eq!(runtime.execution_stack(), RuntimeExecutionStack::Segmented);
        {
            let _process = runtime.enter_execution_stack(RuntimeExecutionStack::Process);
            assert_eq!(runtime.execution_stack(), RuntimeExecutionStack::Process);
        }
        assert_eq!(runtime.execution_stack(), RuntimeExecutionStack::Segmented);
    }
    assert_eq!(runtime.execution_stack(), RuntimeExecutionStack::Process);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn interleaved_context_futures_restore_the_active_session() {
    let first = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    let second = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    let first_scope = first.execution().scope_id();
    let second_scope = second.execution().scope_id();
    let first_owner = first.local_identity();
    let second_owner = second.local_identity();
    let owner = super::super::legacy::active_local_identity;

    let mut first_future = Box::pin(first.scope(std::future::poll_fn(move |_| {
        assert_eq!(owner(), Some(first_owner));
        assert_eq!(
            active_runtime_context()
                .expect("first context active")
                .execution()
                .scope_id(),
            first_scope
        );
        Poll::<()>::Pending
    })));
    let mut second_future = Box::pin(second.scope(std::future::poll_fn(move |_| {
        assert_eq!(owner(), Some(second_owner));
        assert_eq!(
            active_runtime_context()
                .expect("second context active")
                .execution()
                .scope_id(),
            second_scope
        );
        Poll::<()>::Pending
    })));
    let waker = std::task::Waker::from(Arc::new(NoopWake));
    let mut cx = Context::from_waker(&waker);

    assert!(first_future.as_mut().poll(&mut cx).is_pending());
    assert!(active_runtime_context().is_none());
    assert_eq!(owner(), None);
    assert!(second_future.as_mut().poll(&mut cx).is_pending());
    assert!(active_runtime_context().is_none());
    assert_eq!(owner(), None);
}

#[test]
fn interleaved_futures_isolate_source_output_and_cancellation_state() {
    async fn session_future(
        source_id: SourceId,
        source: &'static str,
        outputs: usize,
        cancelled: bool,
    ) {
        let _catalog = crate::source_context::replace_source_catalog(vec![(
            source_id,
            format!("session-{}.m", source_id.0),
            source.to_string(),
        )])
        .expect("session source catalog admission");
        let _source = crate::source_context::replace_current_source_id(Some(source_id));
        let _outputs = crate::output_count::push_output_count(Some(outputs))
            .expect("session output-count projection");
        let mut yielded = false;
        std::future::poll_fn(move |_| {
            if yielded {
                Poll::Ready(())
            } else {
                yielded = true;
                Poll::Pending
            }
        })
        .await;
        assert_eq!(
            crate::source_context::current_source().as_deref(),
            Some(source)
        );
        assert_eq!(crate::output_count::current_output_count(), Some(outputs));
        assert_eq!(crate::interrupt::is_cancelled(), cancelled);
    }

    let cancellation = runmat_execution::cancellation::CancellationSource::new();
    let first = RuntimeContext::with_cancellation(
        Rc::new(RuntimeExecutionService::new()),
        cancellation.token(),
    );
    let second = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    let mut first_future = Box::pin(first.scope(session_future(SourceId(1), "first", 1, true)));
    let mut second_future = Box::pin(second.scope(session_future(SourceId(2), "second", 2, false)));
    let waker = std::task::Waker::from(Arc::new(NoopWake));
    let mut cx = Context::from_waker(&waker);

    assert!(first_future.as_mut().poll(&mut cx).is_pending());
    assert!(second_future.as_mut().poll(&mut cx).is_pending());
    cancellation.cancel(runmat_execution::CancellationReason::User);
    assert!(first_future.as_mut().poll(&mut cx).is_ready());
    assert!(second_future.as_mut().poll(&mut cx).is_ready());
    assert!(crate::source_context::current_source().is_none());
    assert_eq!(crate::output_count::current_output_count(), None);
}

#[test]
fn interleaved_futures_isolate_host_interaction_handlers() {
    async fn session_future(label: &'static str) {
        let handler: Arc<crate::interaction::AsyncInteractionHandler> = Arc::new(move |_| {
            Box::pin(async move {
                Ok(crate::interaction::InteractionResponse::Line(
                    label.to_string(),
                ))
            })
        });
        let _handler = crate::interaction::replace_async_handler(Some(handler));
        let mut yielded = false;
        std::future::poll_fn(move |_| {
            if yielded {
                Poll::Ready(())
            } else {
                yielded = true;
                Poll::Pending
            }
        })
        .await;
        assert_eq!(
            crate::interaction::request_line_async("", false)
                .await
                .unwrap(),
            label
        );
    }

    let first = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    let second = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    let mut first_future = Box::pin(first.scope(session_future("first")));
    let mut second_future = Box::pin(second.scope(session_future("second")));
    let waker = std::task::Waker::from(Arc::new(NoopWake));
    let mut cx = Context::from_waker(&waker);
    assert!(first_future.as_mut().poll(&mut cx).is_pending());
    assert!(second_future.as_mut().poll(&mut cx).is_pending());
    assert!(first_future.as_mut().poll(&mut cx).is_ready());
    assert!(second_future.as_mut().poll(&mut cx).is_ready());
}

#[test]
fn dropping_scoped_future_activates_its_context_for_guard_cleanup() {
    struct DropProbe(runmat_execution::ExecutionScopeId);

    impl Drop for DropProbe {
        fn drop(&mut self) {
            assert_eq!(
                active_runtime_context()
                    .expect("context active while inner future drops")
                    .execution()
                    .scope_id(),
                self.0
            );
        }
    }

    let runtime = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    let scope_id = runtime.execution().scope_id();
    let future = async move {
        let _probe = DropProbe(scope_id);
        std::future::pending::<()>().await;
    };
    let mut future = Box::pin(runtime.scope(future));
    let waker = std::task::Waker::from(Arc::new(NoopWake));
    let mut cx = Context::from_waker(&waker);
    assert!(future.as_mut().poll(&mut cx).is_pending());
    drop(future);
    assert!(active_runtime_context().is_none());

    // The admitted inline owner has the same construction, poll, and
    // destruction semantics without a second future allocation. Explicit
    // absence masks foreign runtime and profiling owners, including before
    // the future has ever been polled.
    struct InlineProbe {
        expected: Option<runmat_execution::ExecutionScopeId>,
        dropped: Rc<std::cell::Cell<usize>>,
    }
    impl InlineProbe {
        fn check(&self) {
            assert_eq!(
                active_runtime_context().map(|r| r.execution().scope_id()),
                self.expected
            );
            assert!(current_command_profiling().is_none());
        }
    }
    impl Drop for InlineProbe {
        fn drop(&mut self) {
            self.check();
            self.dropped.set(self.dropped.get() + 1);
        }
    }
    let foreign_receipt = CommandProfilingRoot::new();
    let foreign = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()))
        .with_command_profiling(foreign_receipt.receipt());
    let _foreign = foreign.enter();
    for selected in [Some(runtime.clone()), None] {
        for poll in [false, true] {
            let dropped = Rc::new(std::cell::Cell::new(0));
            let probe = InlineProbe {
                expected: selected.as_ref().map(|r| r.execution().scope_id()),
                dropped: dropped.clone(),
            };
            let factory = RuntimeScopeFactory::new(selected.clone(), move || {
                probe.check();
                async move {
                    probe.check();
                    std::future::pending::<()>().await;
                    drop(probe);
                    Ok::<(), crate::RuntimeError>(())
                }
            });
            let mut future = Box::pin(factory.construct());
            if poll {
                assert!(future.as_mut().poll(&mut cx).is_pending());
            }
            drop(future);
            assert_eq!(dropped.get(), 1);
            assert_eq!(
                active_runtime_context().unwrap().execution().scope_id(),
                foreign.execution().scope_id()
            );
            assert!(current_command_profiling().is_some());

            let lazy_dropped = Rc::new(std::cell::Cell::new(0));
            let lazy_probe = InlineProbe {
                expected: selected.as_ref().map(|r| r.execution().scope_id()),
                dropped: lazy_dropped.clone(),
            };
            let mut lazy = Box::pin(LazyRuntimeScope::new(selected.clone(), async move {
                lazy_probe.check();
                std::future::pending::<()>().await;
                drop(lazy_probe);
                Ok::<(), crate::RuntimeError>(())
            }));
            if poll {
                assert!(lazy.as_mut().poll(&mut cx).is_pending());
            }
            drop(lazy);
            assert_eq!(lazy_dropped.get(), 1);
            assert_eq!(
                active_runtime_context().unwrap().execution().scope_id(),
                foreign.execution().scope_id()
            );
            assert!(current_command_profiling().is_some());
        }
    }

    // A synchronously captured projection uses the same inline drop owner,
    // including an unpolled child and a genuinely pending child.
    for poll in [false, true] {
        let dropped = Rc::new(std::cell::Cell::new(0));
        let probe = InlineProbe {
            expected: Some(runtime.execution().scope_id()),
            dropped: dropped.clone(),
        };
        let scope = runtime.prepare_poll_scope().unwrap();
        let mut future = Box::pin(scope.construct_result_unboxed(move |captured| {
            assert_eq!(Some(captured.execution().scope_id()), probe.expected);
            probe.check();
            async move {
                probe.check();
                std::future::pending::<()>().await;
                drop(probe);
                Ok::<(), crate::RuntimeError>(())
            }
        }));
        if poll {
            assert!(future.as_mut().poll(&mut cx).is_pending());
        }
        drop(future);
        assert_eq!(dropped.get(), 1);
        assert_eq!(
            active_runtime_context().unwrap().execution().scope_id(),
            foreign.execution().scope_id()
        );
        assert!(current_command_profiling().is_some());
    }

    // Construction does not snapshot the ambient request. The selected
    // first-poll request survives its caller guard retiring between polls.
    let factory = RuntimeScopeFactory::new(Some(runtime.clone()), || async {
        assert_eq!(crate::output_count::current_output_count(), Some(3));
        let mut yielded = false;
        std::future::poll_fn(move |_| {
            if yielded {
                Poll::Ready(())
            } else {
                yielded = true;
                Poll::Pending
            }
        })
        .await;
        assert_eq!(crate::output_count::current_output_count(), Some(3));
        Ok::<(), crate::RuntimeError>(())
    });
    let mut future = Box::pin(factory.construct());
    {
        let _selected = runtime.enter();
        let _count = crate::output_count::push_output_count(Some(3)).unwrap();
        assert!(future.as_mut().poll(&mut cx).is_pending());
    }
    assert!(matches!(future.as_mut().poll(&mut cx), Poll::Ready(Ok(()))));

    // Pending cleanup pins its creation token without replacing routes or
    // first-poll instruction projections. The caller's rebound slot is
    // restored after each synchronous construction/destruction boundary.
    struct TokenProbe {
        token: runmat_execution::CancellationToken,
        runtime: super::super::RuntimeContextLocalId,
        dropped: Rc<std::cell::Cell<usize>>,
    }
    impl Drop for TokenProbe {
        fn drop(&mut self) {
            let active = active_runtime_context().expect("original cleanup runtime");
            assert_eq!(active.local_identity(), self.runtime);
            assert!(active.cancellation().same_generation(&self.token));
            self.dropped.set(self.dropped.get() + 1);
        }
    }
    let original_token = runtime.cancellation();
    let successor = runmat_execution::cancellation::CancellationSource::new();
    for construct in [false, true] {
        let dropped = Rc::new(std::cell::Cell::new(0));
        let probe = TokenProbe {
            token: original_token.clone(),
            runtime: runtime.local_identity(),
            dropped: dropped.clone(),
        };
        let factory = RuntimeScopeFactory::new(Some(runtime.clone()), move || async move {
            let _probe = probe;
            std::future::pending::<Result<(), crate::RuntimeError>>().await
        });
        if construct {
            let future = factory.construct();
            let _rebound = runtime.scoped_cancellation_token(successor.token());
            drop(future);
            assert!(runtime.cancellation().same_generation(&successor.token()));
        } else {
            let _rebound = runtime.scoped_cancellation_token(successor.token());
            drop(factory);
            assert!(runtime.cancellation().same_generation(&successor.token()));
        }
        assert_eq!(dropped.get(), 1);
    }
    for poll in [false, true] {
        let dropped = Rc::new(std::cell::Cell::new(0));
        let entered = Rc::new(std::cell::Cell::new(false));
        let probe = TokenProbe {
            token: original_token.clone(),
            runtime: runtime.local_identity(),
            dropped: dropped.clone(),
        };
        let child_entered = entered.clone();
        let mut lazy = Box::pin(LazyRuntimeScope::new(Some(runtime.clone()), async move {
            let _probe = probe;
            child_entered.set(true);
            std::future::pending::<Result<(), crate::RuntimeError>>().await
        }));
        let _rebound = runtime.scoped_cancellation_token(successor.token());
        if poll {
            assert!(matches!(lazy.as_mut().poll(&mut cx), Poll::Ready(Err(_))));
        }
        drop(lazy);
        assert!(!entered.get());
        assert_eq!(dropped.get(), 1);
        assert!(runtime.cancellation().same_generation(&successor.token()));
    }
    // First-poll preparation must retain the same token as Pending.
    // Rebinding a suspended child's original slot must neither poll the
    // child again nor make its destruction inherit the successor token.
    // Exercise both inline entry paths without replacing the context or
    // stripping its invocation/profiling/VM projections.
    for prepared in [false, true] {
        for reject_on_poll in [false, true] {
            let dropped = Rc::new(std::cell::Cell::new(0));
            let polls = Rc::new(std::cell::Cell::new(0));
            let probe = TokenProbe {
                token: original_token.clone(),
                runtime: runtime.local_identity(),
                dropped: dropped.clone(),
            };
            let child_polls = polls.clone();
            let work = async move {
                let _probe = probe;
                std::future::poll_fn(move |_| {
                    child_polls.set(child_polls.get() + 1);
                    Poll::<Result<(), crate::RuntimeError>>::Pending
                })
                .await
            };
            let mut future: Pin<Box<dyn Future<Output = Result<(), crate::RuntimeError>>>> =
                if prepared {
                    Box::pin(
                        runtime
                            .prepare_poll_scope()
                            .unwrap()
                            .construct_result_unboxed(move |_| work),
                    )
                } else {
                    Box::pin(
                        RuntimeScopeFactory::new(Some(runtime.clone()), move || work).construct(),
                    )
                };
            assert!(future.as_mut().poll(&mut cx).is_pending());
            assert_eq!(polls.get(), 1);
            let _rebound = runtime.scoped_cancellation_token(successor.token());
            if reject_on_poll {
                let Poll::Ready(Err(error)) = future.as_mut().poll(&mut cx) else {
                    panic!("rebound scope must refuse before polling the child");
                };
                assert_eq!(
                    error.identifier(),
                    Some("RunMat:parallel:InfrastructureFailure")
                );
                assert_eq!(dropped.get(), 1);
            }
            drop(future);
            assert_eq!(polls.get(), 1);
            assert_eq!(dropped.get(), 1);
            assert!(runtime.cancellation().same_generation(&successor.token()));
            assert_eq!(
                active_runtime_context().unwrap().execution().scope_id(),
                foreign.execution().scope_id()
            );
            assert!(current_command_profiling().is_some());
        }
    }
    // A child may retire its own temporary binding while being polled.
    // Its returned value and still-owned future captures must retire under
    // the original token even though the slot now contains its successor.
    struct RebindingChild {
        _child: TokenProbe,
        output: Option<TokenProbe>,
        original: runmat_execution::CancellationToken,
        successor: runmat_execution::CancellationToken,
        mode: &'static str,
    }
    impl Future for RebindingChild {
        type Output = Result<TokenProbe, crate::RuntimeError>;
        fn poll(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<Self::Output> {
            let this = self.get_mut();
            let active = active_runtime_context().unwrap();
            assert!(active.cancellation().same_generation(&this.original));
            active
                .scoped_cancellation_token(this.original.clone())
                .retire_to(this.successor.clone());
            match this.mode {
                "ok" => Poll::Ready(Ok(this.output.take().unwrap())),
                "error" => Poll::Ready(Err(crate::runtime_error::semantic_error(
                    "ScopeChildFailure",
                    "child failed after rebinding",
                ))),
                _ => Poll::Pending,
            }
        }
    }
    for prepared in [false, true] {
        for mode in ["ok", "error", "pending"] {
            let child_dropped = Rc::new(std::cell::Cell::new(0));
            let output_dropped = Rc::new(std::cell::Cell::new(0));
            let make_probe = |dropped| TokenProbe {
                token: original_token.clone(),
                runtime: runtime.local_identity(),
                dropped,
            };
            let child = RebindingChild {
                _child: make_probe(child_dropped.clone()),
                output: Some(make_probe(output_dropped.clone())),
                original: original_token.clone(),
                successor: successor.token(),
                mode,
            };
            let mut future: Pin<Box<dyn Future<Output = Result<TokenProbe, crate::RuntimeError>>>> =
                if prepared {
                    Box::pin(
                        runtime
                            .prepare_poll_scope()
                            .unwrap()
                            .construct_result_unboxed(move |_| child),
                    )
                } else {
                    Box::pin(
                        RuntimeScopeFactory::new(Some(runtime.clone()), move || child).construct(),
                    )
                };
            let Poll::Ready(Err(error)) = future.as_mut().poll(&mut cx) else {
                panic!("in-poll rebind must not publish output or stay pending");
            };
            assert_eq!(
                error.identifier(),
                Some(if mode == "error" {
                    "RunMat:ScopeChildFailure"
                } else {
                    "RunMat:parallel:InfrastructureFailure"
                })
            );
            assert_eq!(child_dropped.get(), 1);
            assert_eq!(output_dropped.get(), 1);
            assert!(runtime.cancellation().same_generation(&original_token));
            drop(future);
            assert_eq!(child_dropped.get(), 1);
            assert_eq!(output_dropped.get(), 1);
            assert_eq!(
                active_runtime_context().unwrap().execution().scope_id(),
                foreign.execution().scope_id()
            );
        }
    }
    // Rebound-before-construction is a terminal rejection, not a delayed
    // retry after the mutable slot happens to return to the old token.
    let invoked = Rc::new(std::cell::Cell::new(false));
    let dropped = Rc::new(std::cell::Cell::new(0));
    let probe = TokenProbe {
        token: original_token.clone(),
        runtime: runtime.local_identity(),
        dropped: dropped.clone(),
    };
    let made = invoked.clone();
    let factory = RuntimeScopeFactory::new(Some(runtime.clone()), move || {
        made.set(true);
        async move {
            drop(probe);
            Ok::<(), crate::RuntimeError>(())
        }
    });
    let mut rejected = {
        let _rebound = runtime.scoped_cancellation_token(successor.token());
        let future = Box::pin(factory.construct());
        assert!(!invoked.get());
        assert_eq!(dropped.get(), 1);
        assert!(runtime.cancellation().same_generation(&successor.token()));
        future
    };
    assert!(runtime.cancellation().same_generation(&original_token));
    assert!(matches!(
        rejected.as_mut().poll(&mut cx),
        Poll::Ready(Err(_))
    ));
    assert!(!invoked.get());
    drop(rejected);
    assert_eq!(dropped.get(), 1);
}

#[test]
fn workspace_resolver_registration_is_context_scoped_in_production_shape() {
    fn first_lookup(name: &str) -> Option<runmat_value::Value> {
        (name == "x").then_some(runmat_value::Value::Num(1.0))
    }
    fn second_lookup(name: &str) -> Option<runmat_value::Value> {
        (name == "x").then_some(runmat_value::Value::Num(2.0))
    }
    fn empty_snapshot() -> Vec<(String, runmat_value::Value)> {
        Vec::new()
    }
    fn empty_globals() -> Vec<String> {
        Vec::new()
    }

    let first = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    let second = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    {
        let _scope = RuntimeContextGuard::enter(first.clone());
        crate::workspace::register_workspace_resolver(crate::workspace::WorkspaceResolver {
            lookup: first_lookup,
            snapshot: empty_snapshot,
            globals: empty_globals,
            assign: None,
            clear: None,
            remove: None,
        });
    }
    {
        let _scope = RuntimeContextGuard::enter(second.clone());
        crate::workspace::register_workspace_resolver(crate::workspace::WorkspaceResolver {
            lookup: second_lookup,
            snapshot: empty_snapshot,
            globals: empty_globals,
            assign: None,
            clear: None,
            remove: None,
        });
    }
    {
        let _scope = RuntimeContextGuard::enter(first);
        assert_eq!(
            crate::workspace::lookup("x"),
            Some(runmat_value::Value::Num(1.0))
        );
    }
    {
        let _scope = RuntimeContextGuard::enter(second);
        assert_eq!(
            crate::workspace::lookup("x"),
            Some(runmat_value::Value::Num(2.0))
        );
    }
}

#[test]
fn class_and_static_property_state_is_session_owned() {
    fn class(name: &str) -> crate::class_registry::RuntimeClass {
        crate::class_registry::RuntimeClass {
            display: None,
            events: Default::default(),
            name: name.into(),
            parent: None,
            properties: std::collections::HashMap::from([(
                "answer".into(),
                crate::class_registry::RuntimeProperty {
                    display: None,
                    name: "answer".into(),
                    is_static: true,
                    is_constant: false,
                    is_dependent: false,
                    get_access: runmat_types::MemberAccess::Public,
                    set_access: runmat_types::MemberAccess::Public,
                    default_value: None,
                },
            )]),
            methods: std::collections::HashMap::new(),
        }
    }

    let first = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    let second = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    let only_first = runmat_types::ClassIdentity::from("OnlyFirst");
    {
        let _scope = RuntimeContextGuard::enter(first.clone());
        crate::class_registry::register_class(class("OnlyFirst"));
        crate::class_registry::set_static_property_value(
            &only_first,
            "answer",
            runmat_value::Value::Num(1.0),
        );
    }
    {
        let _scope = RuntimeContextGuard::enter(second);
        assert!(crate::class_registry::get_class(&only_first).is_none());
        assert!(crate::class_registry::get_static_property_value(&only_first, "answer").is_none());
    }
    {
        let _scope = RuntimeContextGuard::enter(first);
        assert!(crate::class_registry::get_class(&only_first).is_some());
        assert_eq!(
            crate::class_registry::get_static_property_value(&only_first, "answer"),
            Some(runmat_value::Value::Num(1.0))
        );
    }
}

#[test]
fn lazy_builtin_class_registration_is_session_owned() {
    let first = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    let second = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    {
        let _scope = RuntimeContextGuard::enter(first.clone());
        crate::testing::ensure_testing_classes();
        assert!(
            crate::class_registry::get_class(&crate::testing::TEST_CASE_CLASS.owned()).is_some()
        );
    }
    {
        let _scope = RuntimeContextGuard::enter(second.clone());
        assert!(
            crate::class_registry::get_class(&crate::testing::TEST_CASE_CLASS.owned()).is_none()
        );
        crate::testing::ensure_testing_classes();
        assert!(
            crate::class_registry::get_class(&crate::testing::TEST_CASE_CLASS.owned()).is_some()
        );
    }
    {
        let _scope = RuntimeContextGuard::enter(first);
        assert!(
            crate::class_registry::get_class(&crate::testing::TEST_CASE_CLASS.owned()).is_some()
        );
    }
}

#[test]
fn error_and_compatibility_policy_is_session_owned() {
    let first = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    let second = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    first.set_error_namespace("First");
    first.set_callstack_limit(11);
    second.set_error_namespace("Second");
    second.set_callstack_limit(22);
    {
        let _scope = RuntimeContextGuard::enter(first);
        crate::compatibility::set_runmat_extensions_enabled(true);
        assert_eq!(active_runtime_context().unwrap().error_namespace(), "First");
        assert_eq!(active_runtime_context().unwrap().callstack_limit(), 11);
        assert!(crate::compatibility::runmat_extensions_enabled());
    }
    {
        let _scope = RuntimeContextGuard::enter(second);
        assert_eq!(
            active_runtime_context().unwrap().error_namespace(),
            "Second"
        );
        assert_eq!(active_runtime_context().unwrap().callstack_limit(), 22);
        assert!(!crate::compatibility::runmat_extensions_enabled());
    }
}
