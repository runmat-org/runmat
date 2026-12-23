use super::*;
use std::cell::Cell;
use std::future::Future;

impl<T: MexBoundaryHostServices + 'static> OriginMexBoundaryServices for T {
    fn prepare(
        self: Rc<Self>,
        operation: super::super::services::OriginMexOperation,
        cancellation: runmat_execution::cancellation::CancellationToken,
    ) -> Result<super::super::services::OriginMexCompletionFuture, MexDiagnostic> {
        let completion = match operation {
            super::super::services::OriginMexOperation::Standard(operation) => {
                self.execute_async(*operation, cancellation)
            }
            super::super::services::OriginMexOperation::OptionalGetVariable { workspace, name } => {
                MexEngineCompletion::from_result(
                    self.get_variable(&workspace, &name)
                        .map(|value| value.into_iter().collect()),
                )
            }
        };
        Ok(Box::pin(async move { completion }))
    }
}

fn pending_async_result() -> Arc<NativeAsyncResult> {
    let (callbacks, _receiver) = async_mpsc::unbounded();
    Arc::new(NativeAsyncResult::pending(Arc::new(OriginServiceLease {
        callbacks,
        service_id: 1,
        owner: NativeLaneOwner::default(),
    })))
}

struct PendingOriginServices {
    release: RefCell<Option<oneshot::Receiver<()>>>,
}

impl OriginMexBoundaryServices for PendingOriginServices {
    fn prepare(
        self: Rc<Self>,
        operation: super::super::services::OriginMexOperation,
        _: runmat_execution::cancellation::CancellationToken,
    ) -> Result<super::super::services::OriginMexCompletionFuture, MexDiagnostic> {
        let super::super::services::OriginMexOperation::Standard(operation) = operation else {
            panic!("test only admits Eval callbacks");
        };
        let MexAsyncOperation::Eval { command, .. } = *operation else {
            panic!("test only admits Eval callbacks");
        };
        let pending = if command == "pending" {
            self.release.borrow_mut().take()
        } else {
            None
        };
        Ok(Box::pin(async move {
            if let Some(pending) = pending {
                pending.await.expect("release first origin callback");
            }
            MexEngineCompletion::from_result(Ok(Vec::new()))
        }))
    }
}

#[test]
fn pending_origin_callback_does_not_starve_following_envelope() {
    let (commands, _worker_commands) = mpsc::channel();
    let (sender, callbacks) = async_mpsc::unbounded();
    let lane = NativeMexLane {
        commands,
        callback_closer: sender.clone(),
        callbacks: CallbackInbox::new(callbacks),
        services: RefCell::new(HashMap::new()),
        callback_tasks: CallbackTasks::new(),
        next_service: Cell::new(1),
        callback_depth: Cell::new(0),
        abandoned: Cell::new(false),
        default_owner: NativeLaneOwner::default(),
        session_owners: RefCell::new(Vec::new()),
    };
    let (release, released) = oneshot::channel();
    let service_id = lane
        .register_services(Rc::new(PendingOriginServices {
            release: RefCell::new(Some(released)),
        }))
        .expect("register pending origin service");
    let (first_reply, first_result) = mpsc::sync_channel(1);
    sender
        .unbounded_send(BoundaryEnvelope::Request {
            service_id,
            request: Box::new(BoundaryRequest::Eval {
                command: "pending".into(),
                response: first_reply,
            }),
        })
        .expect("queue pending callback");
    assert!(futures::executor::block_on(lane.service_background_once()));

    let (second_reply, second_result) = mpsc::sync_channel(1);
    sender
        .unbounded_send(BoundaryEnvelope::Request {
            service_id,
            request: Box::new(BoundaryRequest::Eval {
                command: "ready".into(),
                response: second_reply,
            }),
        })
        .expect("queue sibling callback");
    assert!(futures::executor::block_on(lane.service_background_once()));
    assert!(futures::executor::block_on(lane.service_background_once()));
    assert!(second_result.recv().expect("sibling settled").is_ok());
    assert!(matches!(
        first_result.try_recv(),
        Err(mpsc::TryRecvError::Empty)
    ));

    release.send(()).expect("release pending origin callback");
    assert!(futures::executor::block_on(lane.service_background_once()));
    assert!(first_result.recv().expect("first settled").is_ok());
}

#[test]
fn retiring_child_owner_does_not_wait_on_or_revoke_parent_service() {
    let (commands, worker_commands) = mpsc::channel();
    let (sender, callbacks) = async_mpsc::unbounded();
    let lane = NativeMexLane {
        commands,
        callback_closer: sender,
        callbacks: CallbackInbox::new(callbacks),
        services: RefCell::new(HashMap::new()),
        callback_tasks: CallbackTasks::new(),
        next_service: Cell::new(1),
        callback_depth: Cell::new(0),
        abandoned: Cell::new(false),
        default_owner: NativeLaneOwner::default(),
        session_owners: RefCell::new(Vec::new()),
    };
    let parent = NativeLaneOwner::default();
    let child = NativeLaneOwner::default();
    lane.register_session_owner(&parent)
        .expect("parent owns lane");
    lane.register_session_owner(&child)
        .expect("child owns lane");
    lane.register_session_owner(&child)
        .expect("owner registration is idempotent");
    lane.register_services_for(&parent, Rc::new(NoopServices))
        .expect("register parent callback");
    lane.register_services_for(&child, Rc::new(NoopServices))
        .expect("register child callback");
    lane.force_abandon_for(&child);
    lane.retire_session_owner(&child);
    lane.retire_session_owner(&child);
    assert!(lane.has_pending_services_for(&parent));
    assert!(!lane.has_pending_services_for(&child));
    assert!(!lane.abandoned.get());
    futures::executor::block_on(lane.settle_commands_for(&child))
        .expect("child may retire while parent command remains live");
    assert!(matches!(
        worker_commands.try_recv(),
        Ok(NativeCommand::RetireOwner { owner }) if owner.same(&child)
    ));
    assert!(matches!(
        worker_commands.try_recv(),
        Err(mpsc::TryRecvError::Empty)
    ));
    lane.force_abandon_for(&parent);
    lane.retire_session_owner(&parent);
    assert!(lane.abandoned.get());
    assert!(matches!(
        worker_commands.try_recv(),
        Ok(NativeCommand::RetireOwner { owner }) if owner.same(&parent)
    ));
    assert!(matches!(
        worker_commands.try_recv(),
        Ok(NativeCommand::Shutdown)
    ));
}

#[test]
fn nested_shutdown_remains_visible_after_its_immediate_result_is_ignored() {
    let (_commands, receiver) = mpsc::channel();
    let (callbacks, _callback_receiver) = async_mpsc::unbounded();
    let lane = Rc::new(NativeLaneState {
        receiver: RefCell::new(receiver),
        modules: RefCell::new(HashMap::new()),
        callbacks,
        command_depth: Cell::new(1),
        retirement_pending: Cell::new(false),
        retirement_pruning: Cell::new(false),
        stop_requested: Cell::new(false),
    });
    assert!(!process_command(&lane, NativeCommand::Shutdown));
    assert_eq!(lane.command_depth.get(), 1);
    assert!(lane.stop_requested.get());
    // NativeBoundaryProxy intentionally ignores the nested poll result;
    // the outer worker still observes the latched terminal state.
    assert!(!process_next_command(&lane, false));
}

#[test]
fn forced_origin_retirement_rejects_late_native_callback() {
    let (callbacks, receiver) = async_mpsc::unbounded();
    let proxy = NativeBoundaryProxy {
        origin: Arc::new(OriginServiceLease {
            callbacks,
            service_id: 1,
            owner: NativeLaneOwner::default(),
        }),
    };
    drop(receiver);

    let error = proxy
        .eval("late_callback")
        .expect_err("a retired origin must not dispatch to managed callback services");
    assert_eq!(error.identifier.as_deref(), Some("RunMat:MEX:NativeLane"));
}

#[test]
fn forced_lane_drop_rejects_queued_callback_before_service_retirement() {
    let (commands, worker_commands) = mpsc::channel();
    let (sender, callbacks) = async_mpsc::unbounded();
    let lane = NativeMexLane {
        commands,
        callback_closer: sender.clone(),
        callbacks: CallbackInbox::new(callbacks),
        services: RefCell::new(HashMap::new()),
        callback_tasks: CallbackTasks::new(),
        next_service: Cell::new(1),
        callback_depth: Cell::new(0),
        abandoned: Cell::new(false),
        default_owner: NativeLaneOwner::default(),
        session_owners: RefCell::new(Vec::new()),
    };
    let service_id = lane
        .register_services(Rc::new(NoopServices))
        .expect("register origin service");
    let (response, result) = mpsc::sync_channel(1);
    sender
        .unbounded_send(BoundaryEnvelope::Request {
            service_id,
            request: Box::new(BoundaryRequest::Eval {
                command: "queued_after_host_disposal".into(),
                response,
            }),
        })
        .unwrap();

    drop(lane);

    let diagnostic = result
        .recv()
        .expect("queued request must settle on forced disposal")
        .expect_err("queued request must not enter a retired origin service");
    assert_eq!(
        diagnostic.identifier.as_deref(),
        Some("RunMat:MEX:NativeLane")
    );
    assert!(sender
        .unbounded_send(BoundaryEnvelope::InvocationFinished { service_id })
        .is_err());
    assert!(matches!(
        worker_commands.try_recv(),
        Ok(NativeCommand::Shutdown)
    ));
}

#[test]
fn forced_abandon_rejects_queued_request_while_receive_ticket_is_pending() {
    let (commands, _worker_commands) = mpsc::channel();
    let (sender, callbacks) = async_mpsc::unbounded();
    let lane = NativeMexLane {
        commands,
        callback_closer: sender.clone(),
        callbacks: CallbackInbox::new(callbacks),
        services: RefCell::new(HashMap::new()),
        callback_tasks: CallbackTasks::new(),
        next_service: Cell::new(1),
        callback_depth: Cell::new(0),
        abandoned: Cell::new(false),
        default_owner: NativeLaneOwner::default(),
        session_owners: RefCell::new(Vec::new()),
    };
    let mut pending = Box::pin(lane.callbacks.next());
    let waker = futures::task::noop_waker();
    assert!(matches!(
        pending
            .as_mut()
            .poll(&mut std::task::Context::from_waker(&waker)),
        std::task::Poll::Pending
    ));
    let (reply, result) = mpsc::sync_channel(1);
    sender
        .unbounded_send(BoundaryEnvelope::Request {
            service_id: 1,
            request: Box::new(BoundaryRequest::Eval {
                command: "queued_while_receiver_waits".into(),
                response: reply,
            }),
        })
        .expect("queue request after receiver went pending");
    lane.force_abandon();
    let error = result
        .try_recv()
        .expect("forced disposal settles queued request")
        .expect_err("disposed origin must reject callback");
    assert_eq!(error.identifier.as_deref(), Some("RunMat:MEX:NativeLane"));
    drop(pending);
}

#[test]
fn pending_async_cancellation_completes_without_starting_work() {
    let result = pending_async_result();

    assert!(result.cancel(false));
    assert!(result.is_ready());
    assert!(result.cancellation().is_cancelled());
    let error = result
        .result()
        .result
        .expect_err("cancelled work must not produce outputs");
    assert_eq!(error.identifier.as_deref(), Some("RunMat:MEX:Cancelled"));
    assert!(!result.begin());
}

#[test]
fn running_async_cancellation_only_interrupts_when_allowed() {
    let result = pending_async_result();
    assert!(result.begin());

    assert!(!result.cancel(false));
    assert!(!result.cancellation().is_cancelled());
    assert!(!result.is_ready());

    assert!(result.cancel(true));
    assert!(result.cancellation().is_cancelled());
    assert!(!result.is_ready());
    result.complete(MexEngineCompletion::from_result(Err(lane_diagnostic(
        "operation observed cancellation",
    ))));
    assert!(result.is_ready());
}

struct EchoServices {
    origin: std::thread::ThreadId,
    calls: Cell<usize>,
    observed_allocation: Cell<usize>,
}

struct StreamServices;

struct CancellationServices;

struct NoopServices;

impl MexBoundaryHostServices for NoopServices {
    fn eval(&self, _: &str) -> Result<(), MexDiagnostic> {
        Err(lane_diagnostic("unexpected nested eval callback"))
    }

    fn call(&self, _: &str, _: Vec<MxArray>, _: usize) -> Result<Vec<MxArray>, MexDiagnostic> {
        Err(lane_diagnostic("unexpected nested function callback"))
    }

    fn get_variable(&self, _: &str, _: &str) -> Result<Option<MxArray>, MexDiagnostic> {
        Err(lane_diagnostic("unexpected nested workspace read"))
    }

    fn put_variable(&self, _: &str, _: &str, _: MxArray) -> Result<(), MexDiagnostic> {
        Err(lane_diagnostic("unexpected nested workspace write"))
    }

    fn get_object_property(&self, _: MxArray, _: usize, _: &str) -> Result<MxArray, MexDiagnostic> {
        Err(lane_diagnostic("unexpected nested property read"))
    }

    fn set_object_property(
        &self,
        _: MxArray,
        _: usize,
        _: &str,
        _: MxArray,
    ) -> Result<MxArray, MexDiagnostic> {
        Err(lane_diagnostic("unexpected nested property write"))
    }
}

impl MexBoundaryHostServices for StreamServices {
    fn eval(&self, command: &str) -> Result<(), MexDiagnostic> {
        assert_eq!(command, "stream_eval");
        Ok(())
    }

    fn eval_captured(&self, command: &str) -> MexEngineCompletion<()> {
        assert_eq!(command, "stream_eval");
        MexEngineCompletion {
            result: Ok(()),
            stdout: "evaluation output\n".into(),
            stderr: "evaluation error\n".into(),
        }
    }

    fn call(
        &self,
        function: &str,
        arguments: Vec<MxArray>,
        requested_outputs: usize,
    ) -> Result<Vec<MxArray>, MexDiagnostic> {
        if function == "stream_fail" {
            return Err(MexDiagnostic {
                identifier: Some("Fixture:StreamFailure".into()),
                message: "captured callback failed".into(),
            });
        }
        assert_eq!(function, "stream_echo");
        assert_eq!(requested_outputs, 1);
        Ok(arguments)
    }

    fn call_captured(
        &self,
        function: &str,
        arguments: Vec<MxArray>,
        requested_outputs: usize,
    ) -> MexEngineCompletion<Vec<MxArray>> {
        MexEngineCompletion {
            result: self.call(function, arguments, requested_outputs),
            stdout: "function output: π\n".into(),
            stderr: "function error: λ\n".into(),
        }
    }

    fn get_variable(&self, _: &str, _: &str) -> Result<Option<MxArray>, MexDiagnostic> {
        Err(lane_diagnostic("unexpected stream workspace read"))
    }

    fn put_variable(&self, _: &str, _: &str, _: MxArray) -> Result<(), MexDiagnostic> {
        Err(lane_diagnostic("unexpected stream workspace write"))
    }

    fn get_object_property(&self, _: MxArray, _: usize, _: &str) -> Result<MxArray, MexDiagnostic> {
        Err(lane_diagnostic("unexpected stream property read"))
    }

    fn set_object_property(
        &self,
        _: MxArray,
        _: usize,
        _: &str,
        _: MxArray,
    ) -> Result<MxArray, MexDiagnostic> {
        Err(lane_diagnostic("unexpected stream property write"))
    }
}

impl MexBoundaryHostServices for CancellationServices {
    fn execute_async(
        &self,
        operation: MexAsyncOperation,
        cancellation: runmat_execution::cancellation::CancellationToken,
    ) -> MexEngineCompletion<Vec<MxArray>> {
        let MexAsyncOperation::Call { function, .. } = operation else {
            return MexEngineCompletion::from_result(Err(lane_diagnostic(
                "unexpected cancellation operation",
            )));
        };
        assert_eq!(function, "wait_for_cancel");
        let deadline = Instant::now() + Duration::from_secs(2);
        while !cancellation.is_cancelled() && Instant::now() < deadline {
            std::thread::yield_now();
        }
        let diagnostic = if cancellation.is_cancelled() {
            MexDiagnostic {
                identifier: Some("RunMat:MEX:Cancelled".into()),
                message: "asynchronous callback observed cancellation".into(),
            }
        } else {
            lane_diagnostic("asynchronous cancellation was not delivered")
        };
        MexEngineCompletion::from_result(Err(diagnostic))
    }

    fn eval(&self, _: &str) -> Result<(), MexDiagnostic> {
        Err(lane_diagnostic("unexpected cancellation eval"))
    }

    fn call(&self, _: &str, _: Vec<MxArray>, _: usize) -> Result<Vec<MxArray>, MexDiagnostic> {
        Err(lane_diagnostic(
            "cancellation call bypassed async execution",
        ))
    }

    fn get_variable(&self, _: &str, _: &str) -> Result<Option<MxArray>, MexDiagnostic> {
        Err(lane_diagnostic("unexpected cancellation workspace read"))
    }

    fn put_variable(&self, _: &str, _: &str, _: MxArray) -> Result<(), MexDiagnostic> {
        Err(lane_diagnostic("unexpected cancellation workspace write"))
    }

    fn get_object_property(&self, _: MxArray, _: usize, _: &str) -> Result<MxArray, MexDiagnostic> {
        Err(lane_diagnostic("unexpected cancellation property read"))
    }

    fn set_object_property(
        &self,
        _: MxArray,
        _: usize,
        _: &str,
        _: MxArray,
    ) -> Result<MxArray, MexDiagnostic> {
        Err(lane_diagnostic("unexpected cancellation property write"))
    }
}

struct ReentrantServices {
    lane: Rc<NativeMexLane>,
    inner: PathBuf,
    outer: PathBuf,
    calls: Cell<usize>,
    rejected_shutdown: Cell<bool>,
}

#[derive(Default)]
struct WorkspaceServices {
    value: RefCell<Option<MxArray>>,
    observed_allocation: Cell<usize>,
}

struct PropertyServices;

impl MexBoundaryHostServices for PropertyServices {
    fn eval(&self, _: &str) -> Result<(), MexDiagnostic> {
        Err(lane_diagnostic("unexpected property eval callback"))
    }

    fn call(&self, _: &str, _: Vec<MxArray>, _: usize) -> Result<Vec<MxArray>, MexDiagnostic> {
        Err(lane_diagnostic("unexpected property function callback"))
    }

    fn get_variable(&self, _: &str, _: &str) -> Result<Option<MxArray>, MexDiagnostic> {
        Err(lane_diagnostic("unexpected property workspace read"))
    }

    fn put_variable(&self, _: &str, _: &str, _: MxArray) -> Result<(), MexDiagnostic> {
        Err(lane_diagnostic("unexpected property workspace write"))
    }

    fn get_object_property(
        &self,
        object: MxArray,
        index: usize,
        name: &str,
    ) -> Result<MxArray, MexDiagnostic> {
        let count = object.numel();
        let runmat_mex::mxarray::MxArrayData::Object {
            properties, values, ..
        } = object.data()
        else {
            return Err(lane_diagnostic("property input is not an object array"));
        };
        let field = properties
            .iter()
            .position(|property| property == name)
            .ok_or_else(|| lane_diagnostic("property does not exist"))?;
        values
            .get(field.saturating_mul(count).saturating_add(index))
            .and_then(Option::as_deref)
            .cloned()
            .ok_or_else(|| lane_diagnostic("property index is out of range"))
    }

    fn set_object_property(
        &self,
        mut object: MxArray,
        index: usize,
        name: &str,
        value: MxArray,
    ) -> Result<MxArray, MexDiagnostic> {
        let count = object.numel();
        let runmat_mex::mxarray::MxArrayData::Object {
            properties, values, ..
        } = object.data_mut()
        else {
            return Err(lane_diagnostic("property input is not an object array"));
        };
        let field = properties
            .iter()
            .position(|property| property == name)
            .ok_or_else(|| lane_diagnostic("property does not exist"))?;
        let slot = values
            .get_mut(field.saturating_mul(count).saturating_add(index))
            .ok_or_else(|| lane_diagnostic("property index is out of range"))?;
        *slot = Some(Box::new(value));
        Ok(object)
    }
}

impl MexBoundaryHostServices for WorkspaceServices {
    fn eval(&self, _: &str) -> Result<(), MexDiagnostic> {
        Err(lane_diagnostic("unexpected workspace eval callback"))
    }

    fn call(&self, _: &str, _: Vec<MxArray>, _: usize) -> Result<Vec<MxArray>, MexDiagnostic> {
        Err(lane_diagnostic("unexpected workspace function callback"))
    }

    fn get_variable(&self, _: &str, name: &str) -> Result<Option<MxArray>, MexDiagnostic> {
        assert_eq!(name, "kept");
        Ok(self.value.borrow().clone())
    }

    fn put_variable(&self, _: &str, name: &str, value: MxArray) -> Result<(), MexDiagnostic> {
        assert_eq!(name, "kept");
        if let runmat_mex::mxarray::MxArrayData::Numeric(numeric) = value.data() {
            // SAFETY: `value` retains the allocation while stored by this
            // service; only its identity is observed.
            self.observed_allocation
                .set(unsafe { numeric.real.foreign_data_pointer() } as usize);
        }
        self.value.replace(Some(value));
        Ok(())
    }

    fn get_object_property(&self, _: MxArray, _: usize, _: &str) -> Result<MxArray, MexDiagnostic> {
        Err(lane_diagnostic("unexpected workspace property read"))
    }

    fn set_object_property(
        &self,
        _: MxArray,
        _: usize,
        _: &str,
        _: MxArray,
    ) -> Result<MxArray, MexDiagnostic> {
        Err(lane_diagnostic("unexpected workspace property write"))
    }
}

impl MexBoundaryHostServices for ReentrantServices {
    fn eval(&self, _: &str) -> Result<(), MexDiagnostic> {
        Err(lane_diagnostic("unexpected reentrant eval callback"))
    }

    fn call(
        &self,
        function: &str,
        arguments: Vec<MxArray>,
        requested_outputs: usize,
    ) -> Result<Vec<MxArray>, MexDiagnostic> {
        if function != "invoke_inner" {
            return Err(lane_diagnostic("unexpected reentrant function callback"));
        }
        self.calls.set(self.calls.get() + 1);
        let retirement = pollster::block_on(
            self.lane
                .shutdown_module(&self.outer, Rc::new(NoopServices)),
        )
        .map_err(|error| lane_diagnostic(&error.to_string()))?;
        if !matches!(
            retirement,
            MexModuleRetirement::Retained(MexLoadError::ReentrantModule)
        ) {
            return Err(lane_diagnostic(
                "reentrant shutdown retired an active module",
            ));
        }
        self.rejected_shutdown.set(true);
        pollster::block_on(self.lane.invoke(
            &self.inner,
            arguments,
            requested_outputs,
            Rc::new(NoopServices),
        ))
        .map(|invocation| invocation.outputs)
        .map_err(|error| lane_diagnostic(&error.to_string()))
    }

    fn get_variable(&self, _: &str, _: &str) -> Result<Option<MxArray>, MexDiagnostic> {
        Err(lane_diagnostic("unexpected reentrant workspace read"))
    }

    fn put_variable(&self, _: &str, _: &str, _: MxArray) -> Result<(), MexDiagnostic> {
        Err(lane_diagnostic("unexpected reentrant workspace write"))
    }

    fn get_object_property(&self, _: MxArray, _: usize, _: &str) -> Result<MxArray, MexDiagnostic> {
        Err(lane_diagnostic("unexpected reentrant property read"))
    }

    fn set_object_property(
        &self,
        _: MxArray,
        _: usize,
        _: &str,
        _: MxArray,
    ) -> Result<MxArray, MexDiagnostic> {
        Err(lane_diagnostic("unexpected reentrant property write"))
    }
}

impl MexBoundaryHostServices for EchoServices {
    fn eval(&self, _: &str) -> Result<(), MexDiagnostic> {
        Err(lane_diagnostic("unexpected eval callback"))
    }

    fn call(
        &self,
        function: &str,
        arguments: Vec<MxArray>,
        requested_outputs: usize,
    ) -> Result<Vec<MxArray>, MexDiagnostic> {
        assert_eq!(std::thread::current().id(), self.origin);
        assert_eq!(function, "lane_echo");
        assert_eq!(requested_outputs, 1);
        self.calls.set(self.calls.get() + 1);
        if let Some(runmat_mex::mxarray::MxArrayData::Numeric(numeric)) =
            arguments.first().map(MxArray::data)
        {
            // SAFETY: the boundary value owns a lease for the duration of
            // this callback; only allocation identity is observed.
            self.observed_allocation
                .set(unsafe { numeric.real.foreign_data_pointer() } as usize);
        }
        Ok(arguments)
    }

    fn get_variable(&self, _: &str, _: &str) -> Result<Option<MxArray>, MexDiagnostic> {
        Err(lane_diagnostic("unexpected workspace read"))
    }

    fn put_variable(&self, _: &str, _: &str, _: MxArray) -> Result<(), MexDiagnostic> {
        Err(lane_diagnostic("unexpected workspace write"))
    }

    fn get_object_property(&self, _: MxArray, _: usize, _: &str) -> Result<MxArray, MexDiagnostic> {
        Err(lane_diagnostic("unexpected property read"))
    }

    fn set_object_property(
        &self,
        _: MxArray,
        _: usize,
        _: &str,
        _: MxArray,
    ) -> Result<MxArray, MexDiagnostic> {
        Err(lane_diagnostic("unexpected property write"))
    }
}

#[test]
fn native_lane_runs_module_while_origin_services_callbacks() {
    let directory = tempfile::tempdir().expect("temporary C++ MEX directory");
    let source = directory.path().join("native_lane.cpp");
    std::fs::write(
        &source,
        r#"
#include "mex.hpp"
#include "mexAdapter.hpp"

class MexFunction : public matlab::mex::Function {
public:
    void operator()(matlab::mex::ArgumentList outputs,
                    matlab::mex::ArgumentList inputs) override {
        static_assert(std::is_same_v<matlab::engine::RunMatEngine,
                                     matlab::engine::MATLABEngine>);
        auto engine = getEngine();
        outputs[0] = engine->feval(u"lane_echo", inputs[0]);
    }
};
"#,
    )
    .expect("write native-lane fixture");
    let artifact = runmat_mex::MexBuild::new(&source, directory.path())
        .compile()
        .expect("compile native-lane fixture");
    let lane = NativeMexLane::spawn().expect("start native lane");
    let metadata =
        futures::executor::block_on(lane.load(&artifact.module)).expect("load native-lane fixture");
    let values = runmat_mex::MxValueContext::new();
    let input = values
        .encode(
            &runmat_value::Value::Tensor(
                runmat_value::Tensor::new(vec![2.0, 4.0, 8.0], vec![3, 1])
                    .expect("valid input tensor"),
            ),
            metadata.mode,
            metadata.interface,
        )
        .expect("encode native input");
    let services = std::rc::Rc::new(EchoServices {
        origin: std::thread::current().id(),
        calls: Cell::new(0),
        observed_allocation: Cell::new(0),
    });
    let invocation = futures::executor::block_on(lane.invoke(
        &artifact.module,
        vec![input],
        1,
        services.clone(),
    ))
    .expect("invoke native-lane fixture");
    assert_eq!(services.calls.get(), 1);
    let output = values
        .decode(&invocation.outputs[0])
        .expect("decode native output");
    let runmat_value::Value::Tensor(output) = output else {
        panic!("native lane must preserve the tensor output");
    };
    assert_eq!(output.as_f64_slice(), Some(&[2.0, 4.0, 8.0][..]));
    assert_eq!(output.shape(), &[3, 1]);
}

#[test]
fn native_lane_services_reentrant_calls_into_another_module() {
    let directory = tempfile::tempdir().expect("temporary reentrant MEX directory");
    let inner_source = directory.path().join("inner.cpp");
    std::fs::write(
        &inner_source,
        r#"
#include "mex.hpp"
#include "mexAdapter.hpp"

class MexFunction : public matlab::mex::Function {
public:
    void operator()(matlab::mex::ArgumentList outputs,
                    matlab::mex::ArgumentList inputs) override {
        outputs[0] = inputs[0];
    }
};
"#,
    )
    .expect("write inner reentrant fixture");
    let outer_source = directory.path().join("outer.cpp");
    std::fs::write(
        &outer_source,
        r#"
#include "mex.hpp"
#include "mexAdapter.hpp"

class MexFunction : public matlab::mex::Function {
public:
    void operator()(matlab::mex::ArgumentList outputs,
                    matlab::mex::ArgumentList inputs) override {
        outputs[0] = getEngine()->feval(u"invoke_inner", inputs[0]);
    }
};
"#,
    )
    .expect("write outer reentrant fixture");
    let inner = runmat_mex::MexBuild::new(&inner_source, directory.path())
        .compile()
        .expect("compile inner reentrant fixture");
    let outer = runmat_mex::MexBuild::new(&outer_source, directory.path())
        .compile()
        .expect("compile outer reentrant fixture");
    let lane = Rc::new(NativeMexLane::spawn().expect("start reentrant native lane"));
    let metadata = futures::executor::block_on(lane.load(&outer.module))
        .expect("load outer reentrant fixture");
    let foreign_owner = NativeLaneOwner::default();
    assert!(matches!(
        futures::executor::block_on(lane.load_for(&foreign_owner, &outer.module)),
        Err(NativeModuleLoadError::IsolatedHostRequired)
    ));
    let values = runmat_mex::MxValueContext::new();
    let input = values
        .encode(
            &runmat_value::Value::Tensor(
                runmat_value::Tensor::new(vec![7.0, 11.0], vec![2, 1])
                    .expect("valid reentrant input"),
            ),
            metadata.mode,
            metadata.interface,
        )
        .expect("encode reentrant input");
    let services = Rc::new(ReentrantServices {
        lane: Rc::clone(&lane),
        inner: inner.module,
        outer: outer.module.clone(),
        calls: Cell::new(0),
        rejected_shutdown: Cell::new(false),
    });
    let invocation =
        futures::executor::block_on(lane.invoke(&outer.module, vec![input], 1, services.clone()))
            .expect("invoke reentrant fixture");
    assert_eq!(services.calls.get(), 1);
    assert!(services.rejected_shutdown.get());
    assert_eq!(
        values
            .decode(&invocation.outputs[0])
            .expect("reentrant output"),
        runmat_value::Value::Tensor(
            runmat_value::Tensor::new(vec![7.0, 11.0], vec![2, 1])
                .expect("expected reentrant tensor")
        )
    );
    let retirement =
        futures::executor::block_on(lane.shutdown_module(&outer.module, Rc::new(NoopServices)))
            .expect("shutdown after outer invocation");
    assert!(matches!(retirement, MexModuleRetirement::Retired(Ok(()))));

    // The original direct-lane module has retired. A child-owned reload
    // must leave no path-only cache entry after forced child retirement;
    // the still-live parent owner can then load the same physical module.
    let parent_owner = NativeLaneOwner::default();
    let child_owner = NativeLaneOwner::default();
    lane.register_session_owner(&parent_owner)
        .expect("parent session owns lane");
    lane.register_session_owner(&child_owner)
        .expect("child session owns lane");
    futures::executor::block_on(lane.load_for(&child_owner, &outer.module))
        .expect("child owns reloaded module");
    lane.force_abandon_for(&child_owner);
    lane.retire_session_owner(&child_owner);
    futures::executor::block_on(lane.load_for(&parent_owner, &outer.module))
        .expect("retired child module releases path ownership");
    let retirement = futures::executor::block_on(lane.shutdown_module_for(
        &parent_owner,
        &outer.module,
        Rc::new(NoopServices),
    ))
    .expect("parent module shutdown");
    assert!(matches!(retirement, MexModuleRetirement::Retired(Ok(()))));
    lane.retire_session_owner(&parent_owner);
}

#[test]
fn native_lane_services_async_engine_future_without_copying_payload() {
    let directory = tempfile::tempdir().expect("temporary async MEX directory");
    let source = directory.path().join("native_lane_async.cpp");
    std::fs::write(
        &source,
        r#"
#include "mex.hpp"
#include "mexAdapter.hpp"
#include <chrono>

class MexFunction : public matlab::mex::Function {
public:
    void operator()(matlab::mex::ArgumentList outputs,
                    matlab::mex::ArgumentList inputs) override {
        auto future = getEngine()->fevalAsync(u"lane_echo", inputs[0]);
        auto shared = future.share();
        if (shared.wait_for(std::chrono::seconds(1)) != std::future_status::ready) {
            throw matlab::Exception("asynchronous callback did not make progress");
        }
        outputs[0] = shared.get();
        outputs[1] = shared.get();
    }
};
"#,
    )
    .expect("write async native-lane fixture");
    let artifact = runmat_mex::MexBuild::new(&source, directory.path())
        .compile()
        .expect("compile async native-lane fixture");
    let lane = NativeMexLane::spawn().expect("start native lane");
    let metadata = futures::executor::block_on(lane.load(&artifact.module))
        .expect("load async native-lane fixture");
    let values = runmat_mex::MxValueContext::new();
    let input = values
        .encode(
            &runmat_value::Value::Tensor(
                runmat_value::Tensor::new(vec![3.0, 6.0], vec![2, 1]).expect("valid input tensor"),
            ),
            metadata.mode,
            metadata.interface,
        )
        .expect("encode async native input");
    let input_allocation = match input.data() {
        runmat_mex::mxarray::MxArrayData::Numeric(numeric) => {
            // SAFETY: `input` owns this allocation throughout the test;
            // only its identity is observed.
            (unsafe { numeric.real.foreign_data_pointer() }) as usize
        }
        _ => panic!("async native input must use numeric host storage"),
    };
    let services = std::rc::Rc::new(EchoServices {
        origin: std::thread::current().id(),
        calls: Cell::new(0),
        observed_allocation: Cell::new(0),
    });
    let invocation = futures::executor::block_on(lane.invoke(
        &artifact.module,
        vec![input],
        2,
        services.clone(),
    ))
    .expect("invoke async native-lane fixture");
    assert_eq!(services.calls.get(), 1);
    assert_eq!(services.observed_allocation.get(), input_allocation);
    let first = values.decode(&invocation.outputs[0]).expect("first output");
    let second = values
        .decode(&invocation.outputs[1])
        .expect("second output");
    assert_eq!(first, second);
}

#[test]
fn native_lane_cpp_engine_routes_sync_and_async_streams_without_value_copies() {
    let directory = tempfile::tempdir().expect("temporary stream MEX directory");
    let source = directory.path().join("native_lane_streams.cpp");
    std::fs::write(
        &source,
        r#"
#include "mex.hpp"
#include "mexAdapter.hpp"
#include <sstream>

class MexFunction : public matlab::mex::Function {
public:
    void operator()(matlab::mex::ArgumentList outputs,
                    matlab::mex::ArgumentList inputs) override {
        auto engine = getEngine();
        auto syncOut = std::make_shared<std::basic_stringbuf<char16_t>>();
        auto syncErr = std::make_shared<std::basic_stringbuf<char16_t>>();
        outputs[0] = engine->feval(u"stream_echo", inputs[0], syncOut, syncErr);
        if (syncOut->str() != u"function output: π\n" ||
            syncErr->str() != u"function error: λ\n") {
            throw matlab::Exception("synchronous redirected streams were not preserved");
        }

        auto asyncOut = std::make_shared<std::basic_stringbuf<char16_t>>();
        auto asyncErr = std::make_shared<std::basic_stringbuf<char16_t>>();
        auto evaluation = engine->evalAsync(u"stream_eval", asyncOut, asyncErr);
        evaluation.get();
        if (asyncOut->str() != u"evaluation output\n" ||
            asyncErr->str() != u"evaluation error\n") {
            throw matlab::Exception("asynchronous redirected streams were not preserved");
        }

        try {
            engine->fevalAsync(u"stream_fail", inputs[0]).get();
            throw matlab::Exception("failed callback unexpectedly returned");
        } catch (const matlab::engine::MATLABExecutionException &failure) {
            if (std::string(failure.what()) !=
                "Fixture:StreamFailure: captured callback failed") {
                throw matlab::Exception("asynchronous diagnostic lost its identifier or message");
            }
        }

        const double scalar = engine->feval<double>(u"stream_echo", 12.5);
        if (scalar != 12.5) {
            throw matlab::Exception("typed scalar engine conversion changed the value");
        }
        const std::vector<double> vector =
            engine->fevalAsync<std::vector<double>>(
                u"stream_echo", std::vector<double>{3.0, 6.0, 9.0})
                .get();
        if (vector != std::vector<double>{3.0, 6.0, 9.0}) {
            throw matlab::Exception("typed vector engine conversion changed the values");
        }
        const std::int64_t wide =
            engine->feval<std::int64_t>(u"stream_echo",
                                        std::int64_t{9007199254740993LL});
        if (wide != std::int64_t{9007199254740993LL}) {
            throw matlab::Exception("typed integer engine conversion lost precision");
        }
        const std::u16string text =
            engine->feval<std::u16string>(u"stream_echo", u"RunMat π");
        if (text != u"RunMat π") {
            throw matlab::Exception("typed text engine conversion changed the value");
        }
        const std::complex<double> complex =
            engine->feval<std::complex<double>>(
                u"stream_echo", std::complex<double>{2.0, -4.0});
        if (complex != std::complex<double>{2.0, -4.0}) {
            throw matlab::Exception("typed complex engine conversion changed the value");
        }
    }
};
"#,
    )
    .expect("write stream native-lane fixture");
    let artifact = runmat_mex::MexBuild::new(&source, directory.path())
        .compile()
        .expect("compile stream native-lane fixture");
    let lane = NativeMexLane::spawn().expect("start stream native lane");
    let metadata = futures::executor::block_on(lane.load(&artifact.module))
        .expect("load stream native-lane fixture");
    let values = runmat_mex::MxValueContext::new();
    let input = values
        .encode(
            &runmat_value::Value::Tensor(
                runmat_value::Tensor::new(vec![5.0, 10.0], vec![2, 1])
                    .expect("valid stream input tensor"),
            ),
            metadata.mode,
            metadata.interface,
        )
        .expect("encode stream input");
    let input_allocation = match input.data() {
        runmat_mex::mxarray::MxArrayData::Numeric(numeric) => {
            // SAFETY: `input` retains the allocation while its identity is observed.
            (unsafe { numeric.real.foreign_data_pointer() }) as usize
        }
        _ => panic!("stream input must use numeric host storage"),
    };
    let invocation = futures::executor::block_on(lane.invoke(
        &artifact.module,
        vec![input],
        1,
        Rc::new(StreamServices),
    ))
    .expect("invoke stream native-lane fixture");
    let output_allocation = match invocation.outputs[0].data() {
        runmat_mex::mxarray::MxArrayData::Numeric(numeric) => {
            // SAFETY: the output retains the allocation while its identity is observed.
            (unsafe { numeric.real.foreign_data_pointer() }) as usize
        }
        _ => panic!("stream output must use numeric host storage"),
    };
    assert_eq!(output_allocation, input_allocation);
}

#[test]
fn native_lane_cpp_engine_maps_cooperative_cancellation_to_cancel_exception() {
    let directory = tempfile::tempdir().expect("temporary cancellation MEX directory");
    let source = directory.path().join("native_lane_cancellation.cpp");
    std::fs::write(
        &source,
        r#"
#include "mex.hpp"
#include "mexAdapter.hpp"

class MexFunction : public matlab::mex::Function {
public:
    void operator()(matlab::mex::ArgumentList outputs,
                    matlab::mex::ArgumentList inputs) override {
        auto future = getEngine()->fevalAsync(u"wait_for_cancel", inputs[0]);
        if (!future.cancel(true)) {
            throw matlab::Exception("asynchronous cancellation was not accepted");
        }
        try {
            outputs[0] = future.get();
            throw matlab::Exception("cancelled future unexpectedly returned");
        } catch (const matlab::engine::CancelException &) {
            outputs[0] = inputs[0];
        }
    }
};
"#,
    )
    .expect("write cancellation native-lane fixture");
    let artifact = runmat_mex::MexBuild::new(&source, directory.path())
        .compile()
        .expect("compile cancellation native-lane fixture");
    let lane = NativeMexLane::spawn().expect("start cancellation native lane");
    let metadata = futures::executor::block_on(lane.load(&artifact.module))
        .expect("load cancellation native-lane fixture");
    let values = runmat_mex::MxValueContext::new();
    let input = values
        .encode(
            &runmat_value::Value::Tensor(
                runmat_value::Tensor::new(vec![1.0, 2.0], vec![2, 1])
                    .expect("valid cancellation input"),
            ),
            metadata.mode,
            metadata.interface,
        )
        .expect("encode cancellation input");
    let invocation = futures::executor::block_on(lane.invoke(
        &artifact.module,
        vec![input],
        1,
        Rc::new(CancellationServices),
    ))
    .expect("invoke cancellation native-lane fixture");
    assert_eq!(
        values
            .decode(&invocation.outputs[0])
            .expect("decode cancellation output"),
        runmat_value::Value::Tensor(
            runmat_value::Tensor::new(vec![1.0, 2.0], vec![2, 1])
                .expect("expected cancellation output")
        )
    );
}

#[test]
fn native_lane_services_async_workspace_without_copying_payload() {
    let directory = tempfile::tempdir().expect("temporary async workspace MEX directory");
    let source = directory.path().join("native_lane_async_workspace.cpp");
    std::fs::write(
        &source,
        r#"
#include "mex.hpp"
#include "mexAdapter.hpp"

class MexFunction : public matlab::mex::Function {
public:
    void operator()(matlab::mex::ArgumentList outputs,
                    matlab::mex::ArgumentList inputs) override {
        auto engine = getEngine();
        engine->setVariableAsync(u"kept", inputs[0]).get();
        outputs[0] = engine->getVariableAsync(u"kept").get();
    }
};
"#,
    )
    .expect("write async workspace fixture");
    let artifact = runmat_mex::MexBuild::new(&source, directory.path())
        .compile()
        .expect("compile async workspace fixture");
    let lane = NativeMexLane::spawn().expect("start async workspace native lane");
    let metadata = futures::executor::block_on(lane.load(&artifact.module))
        .expect("load async workspace fixture");
    let values = runmat_mex::MxValueContext::new();
    let input = values
        .encode(
            &runmat_value::Value::Tensor(
                runmat_value::Tensor::new(vec![13.0, 17.0], vec![2, 1])
                    .expect("valid async workspace input"),
            ),
            metadata.mode,
            metadata.interface,
        )
        .expect("encode async workspace input");
    let input_allocation = match input.data() {
        runmat_mex::mxarray::MxArrayData::Numeric(numeric) => {
            // SAFETY: only allocation identity is observed while the
            // boundary value owns its host-storage lease.
            (unsafe { numeric.real.foreign_data_pointer() }) as usize
        }
        _ => panic!("async workspace input must use numeric host storage"),
    };
    let services = Rc::new(WorkspaceServices::default());
    let invocation = futures::executor::block_on(lane.invoke(
        &artifact.module,
        vec![input],
        1,
        services.clone(),
    ))
    .expect("invoke async workspace fixture");
    assert_eq!(services.observed_allocation.get(), input_allocation);
    assert_eq!(
        values
            .decode(&invocation.outputs[0])
            .expect("workspace output"),
        runmat_value::Value::Tensor(
            runmat_value::Tensor::new(vec![13.0, 17.0], vec![2, 1])
                .expect("expected async workspace tensor")
        )
    );
}

#[test]
fn native_lane_services_async_indexed_properties_update_array_control() {
    let directory = tempfile::tempdir().expect("temporary async property MEX directory");
    let source = directory.path().join("native_lane_async_property.cpp");
    std::fs::write(
        &source,
        r#"
#include "mex.hpp"
#include "mexAdapter.hpp"

class MexFunction : public matlab::mex::Function {
public:
    void operator()(matlab::mex::ArgumentList outputs,
                    matlab::mex::ArgumentList inputs) override {
        matlab::data::Array object = inputs[0];
        auto engine = getEngine();
        outputs[0] = engine->getPropertyAsync(object, 1, u"Value").get();
        matlab::data::ArrayFactory factory;
        engine->setPropertyAsync(
            object, 1, u"Value", factory.createScalar<double>(9.0)).get();
        outputs[1] = object;
    }
};
"#,
    )
    .expect("write async property fixture");
    let artifact = runmat_mex::MexBuild::new(&source, directory.path())
        .compile()
        .expect("compile async property fixture");
    let lane = NativeMexLane::spawn().expect("start async property native lane");
    let metadata = futures::executor::block_on(lane.load(&artifact.module))
        .expect("load async property fixture");
    let mut first = runmat_value::ObjectInstance::new("FixtureValue");
    first.replace_property_unbounded("Value".into(), runmat_value::Value::Num(2.0));
    let mut second = runmat_value::ObjectInstance::new("FixtureValue");
    second.replace_property_unbounded("Value".into(), runmat_value::Value::Num(4.0));
    let input_value = runmat_value::Value::ObjectArray(
        runmat_value::ObjectArray::from_objects("FixtureValue", vec![first, second], vec![1, 2])
            .expect("valid property object array"),
    );
    let values = runmat_mex::MxValueContext::new();
    let input = values
        .encode(&input_value, metadata.mode, metadata.interface)
        .expect("encode async property input");
    let invocation = futures::executor::block_on(lane.invoke(
        &artifact.module,
        vec![input],
        2,
        Rc::new(PropertyServices),
    ))
    .expect("invoke async property fixture");
    assert_eq!(
        values
            .decode(&invocation.outputs[0])
            .expect("prior property"),
        runmat_value::Value::Num(4.0)
    );
    let updated = values
        .decode(&invocation.outputs[1])
        .expect("updated property object array");
    let runmat_value::Value::ObjectArray(updated) = updated else {
        panic!("property output must remain an object array");
    };
    let runmat_value::Value::Object(second) = &updated.data()[1] else {
        panic!("second property element must remain a value object");
    };
    assert_eq!(
        second.properties().get("Value"),
        Some(&runmat_value::Value::Num(9.0))
    );
}

#[test]
fn native_lane_services_worker_submission_after_gateway_return() {
    let directory = tempfile::tempdir().expect("temporary delayed async MEX directory");
    let source = directory.path().join("native_lane_delayed_async.cpp");
    std::fs::write(
        &source,
        r#"
#include "mex.hpp"
#include "mexAdapter.hpp"
#include <chrono>
#include <future>
#include <thread>

class MexFunction : public matlab::mex::Function {
public:
    void operator()(matlab::mex::ArgumentList outputs,
                    matlab::mex::ArgumentList inputs) override {
        if (!worker_.valid()) {
            auto engine = getEngine();
            auto input = inputs[0];
            mexLock();
            worker_ = std::async(std::launch::async,
                [engine, input]() mutable {
                    std::this_thread::sleep_for(std::chrono::milliseconds(25));
                    return engine->fevalAsync(u"lane_echo", input).get();
                });
            return;
        }
        outputs[0] = worker_.get();
        mexUnlock();
    }

private:
    std::future<matlab::data::Array> worker_;
};
"#,
    )
    .expect("write delayed async native-lane fixture");
    let artifact = runmat_mex::MexBuild::new(&source, directory.path())
        .compile()
        .expect("compile delayed async native-lane fixture");
    let lane = NativeMexLane::spawn().expect("start native lane");
    let metadata = futures::executor::block_on(lane.load(&artifact.module))
        .expect("load delayed async native-lane fixture");
    let values = runmat_mex::MxValueContext::new();
    let input = values
        .encode(
            &runmat_value::Value::Tensor(
                runmat_value::Tensor::new(vec![5.0, 10.0], vec![2, 1])
                    .expect("valid delayed async input"),
            ),
            metadata.mode,
            metadata.interface,
        )
        .expect("encode delayed async input");
    let input_allocation = match input.data() {
        runmat_mex::mxarray::MxArrayData::Numeric(numeric) => {
            // SAFETY: `input` owns this allocation until it is transferred
            // to the native lane; only its identity is observed.
            (unsafe { numeric.real.foreign_data_pointer() }) as usize
        }
        _ => panic!("delayed async input must use numeric host storage"),
    };
    let services = std::rc::Rc::new(EchoServices {
        origin: std::thread::current().id(),
        calls: Cell::new(0),
        observed_allocation: Cell::new(0),
    });

    let started = futures::executor::block_on(lane.invoke(
        &artifact.module,
        vec![input],
        0,
        services.clone(),
    ))
    .expect("start delayed async native-lane work");
    assert!(started.outputs.is_empty());
    assert_eq!(services.calls.get(), 0);

    futures::executor::block_on(async {
        while services.calls.get() == 0 {
            assert!(lane.service_background_once().await);
        }
    });
    assert_eq!(services.observed_allocation.get(), input_allocation);

    let completed =
        futures::executor::block_on(lane.invoke(&artifact.module, Vec::new(), 1, services.clone()))
            .expect("collect delayed async native-lane result");
    let output = values
        .decode(&completed.outputs[0])
        .expect("delayed output");
    assert_eq!(
        output,
        runmat_value::Value::Tensor(
            runmat_value::Tensor::new(vec![5.0, 10.0], vec![2, 1])
                .expect("expected delayed async tensor")
        )
    );
}
