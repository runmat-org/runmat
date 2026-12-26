//! Local thread workers retain their scheduler slot across invocations. Only
//! serialized program data crosses the boundary. Runtime sessions and GC
//! handles are created and dropped on the owning thread.
use super::{collective::ProcessCollectiveBroker, TransferFailure};
use crate::{
    protocol::{ReservedProgramExecutionRequest, WorkerResponse},
    test_workload::{HostConsoleOwner, HostProgramContext},
};
use runmat_execution::{
    console::{ConsoleBudget, ConsoleTranscript, ScopedConsoleTranscript},
    identity::WorkerId,
    ProgramInvocationContext,
};
use runmat_runtime::context::RuntimeConsoleScopeIdentity;
use std::{
    collections::HashMap,
    rc::Rc,
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc, Arc, Mutex,
    },
    thread,
};

type Output = (
    WorkerResponse,
    Option<ConsoleTranscript>,
    Vec<ScopedConsoleTranscript>,
);
type ResultOf<T> = Result<T, TransferFailure>;
type Work = Box<dyn FnOnce() + Send>;

use runmat_runtime::context::{RuntimeContext, WorkerRandomStreams};

struct SlotState {
    constants: runmat_runtime::parallel::constant::Values,
    streams: WorkerRandomStreams,
    persistents: runmat_runtime::workspace::session::WorkerPersistents,
    retention_error: Option<String>,
}
thread_local! {
    static SLOT: std::cell::RefCell<Option<SlotState>> = const {std::cell::RefCell::new(None)};
}

#[must_use]
pub(crate) struct SlotGuard(RuntimeContext, Option<SlotState>);
impl Drop for SlotGuard {
    fn drop(&mut self) {
        if let Some(mut state) = self.1.take() {
            state.streams.swap_with(&self.0);
            state.constants.swap_with(&self.0);
            state.retention_error = state.persistents.retain(&self.0).err();
            SLOT.with(|slot| *slot.borrow_mut() = Some(state));
        }
    }
}
pub(crate) fn enter_slot(runtime: &RuntimeContext) -> Option<SlotGuard> {
    let mut state = SLOT.with(|slot| slot.borrow_mut().take())?;
    state.streams.swap_with(runtime);
    state.constants.swap_with(runtime);
    state.persistents.restore(runtime);
    Some(SlotGuard(runtime.clone(), Some(state)))
}

struct Worker {
    send: mpsc::Sender<Work>,
    join: thread::JoinHandle<()>,
}

#[derive(Default)]
struct State {
    closed: bool,
    slots: HashMap<WorkerId, Worker>,
}
#[derive(Default)]
pub(crate) struct Workers {
    state: Mutex<State>,
    quarantined: Arc<AtomicBool>,
}

fn failure(e: impl ToString) -> TransferFailure {
    TransferFailure::Infrastructure(e.to_string())
}

impl Workers {
    fn schedule<T: Send + 'static>(
        &self,
        id: WorkerId,
        work: impl FnOnce() -> T + Send + 'static,
    ) -> ResultOf<T> {
        let (reply, result) = mpsc::sync_channel(1);
        let thread_id;
        {
            let mut state = self.state.lock().map_err(failure)?;
            if state.closed || self.quarantined.load(Ordering::Acquire) {
                return Err(TransferFailure::Cancelled);
            }
            let worker = match state.slots.entry(id) {
                std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
                std::collections::hash_map::Entry::Vacant(entry) => {
                    let (send, recv) = mpsc::channel::<Work>();
                    let quarantined = self.quarantined.clone();
                    let join = thread::Builder::new()
                        .name(format!("runmat-pool-{id:?}"))
                        .stack_size(16 * 1024 * 1024)
                        .spawn(move || {
                            let seed = u32::from_le_bytes(id.bytes()[..4].try_into().unwrap());
                            SLOT.with(|slot| {
                                *slot.borrow_mut() = Some(SlotState {
                                    constants: Default::default(),
                                    streams: WorkerRandomStreams::new(seed),
                                    persistents: Default::default(),
                                    retention_error: None,
                                })
                            });
                            while let Ok(job) = runmat_gc::gc_safe_region(|| recv.recv()) {
                                if quarantined.load(Ordering::Acquire) {
                                    break;
                                }
                                if std::panic::catch_unwind(std::panic::AssertUnwindSafe(job))
                                    .is_err()
                                {
                                    break;
                                }
                            }
                            // Drop root leases before thread-local GC teardown.
                            SLOT.with(|slot| drop(slot.take()));
                        })
                        .map_err(failure)?;
                    entry.insert(Worker { send, join })
                }
            };
            thread_id = worker.join.thread().id();
            worker
                .send
                .send(Box::new(move || {
                    let output = work();
                    let error = SLOT.with(|slot| {
                        slot.borrow_mut()
                            .as_mut()
                            .and_then(|s| s.retention_error.take())
                    });
                    let _ = reply.send(match error {
                        Some(message) => Err(failure(message)),
                        None => Ok(output),
                    });
                }))
                .map_err(|_| failure("thread worker exited before accepting its task"))?;
        }
        if let Ok(value) = runmat_gc::gc_safe_region(|| result.recv()) {
            return value;
        }
        // A panicked interpreter may have left thread-local state behind.
        // Only retire this generation, even if another waiter replaced it.
        let retired = {
            let mut state = self.state.lock().map_err(failure)?;
            match state.slots.entry(id) {
                std::collections::hash_map::Entry::Occupied(entry)
                    if entry.get().join.thread().id() == thread_id =>
                {
                    Some(entry.remove())
                }
                _ => None,
            }
        };
        if let Some(worker) = retired {
            runmat_gc::gc_safe_region(|| {
                let _ = worker.join.join();
            });
        }
        Err(TransferFailure::WorkerLost(
            "thread worker stopped during execution".into(),
        ))
    }

    pub(super) fn execute(
        &self,
        queues: runmat_runtime::parallel::queue::Endpoint,
        id: WorkerId,
        request: ReservedProgramExecutionRequest,
        broker: Arc<ProcessCollectiveBroker>,
        stop: Arc<AtomicBool>,
        console: Option<(ConsoleBudget, RuntimeConsoleScopeIdentity)>,
    ) -> ResultOf<ResultOf<Output>> {
        use runmat_execution_artifact::ExecutableForm;
        request.validate().map_err(failure)?;
        let (program, resources) = request.into_parts();
        if !matches!(
            program.artifact.form,
            ExecutableForm::InterpreterBytecodeV2
                | ExecutableForm::InterpreterScriptV2
                | ExecutableForm::InterpreterRegionSourcesV1
                | ExecutableForm::ExecutableUnitV4
        ) || program.recipe.interop != runmat_types::InteropManifest::empty()
        {
            return Err(failure(
                "thread workers require an interpreter program without foreign dependencies",
            ));
        }
        if program.console.is_some() != console.is_some() {
            return Err(failure("thread console reservation mismatch"));
        }
        let result = self.schedule(id, move || {
            if stop.load(Ordering::Acquire) {
                return Err(TransferFailure::Cancelled);
            }
            let _relay = runmat_runtime::parallel::queue::enter_worker(Rc::new(queues));
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .map_err(failure)?;
            let collective = match &program.context {
                ProgramInvocationContext::SpmdTask { task } => Some(Rc::new(
                    crate::worker::collective::WorkerCollectiveService::threaded(
                        task.clone(),
                        broker,
                        stop.clone(),
                    ),
                )
                    as Rc<dyn runmat_runtime::context::RuntimeCollectiveService>),
                _ => None,
            };
            let budget = console.as_ref().map(|(budget, _)| *budget);
            let console_owner = console
                .map(|(budget, identity)| {
                    crate::console_bridge::console_admission_from_subgrant(budget).map(|owner| {
                        HostConsoleOwner {
                            owner,
                            identity,
                            budget,
                        }
                    })
                })
                .transpose()
                .map_err(failure)?;
            let (response, capture) = runtime.block_on(
                crate::test_workload::execute_host_program_request_with_console(
                    program,
                    HostProgramContext {
                        resources: Some(&resources),
                        collective,
                        cancellation: Some(stop),
                        console_owner,
                        ..Default::default()
                    },
                ),
            );
            Self::finish(response, capture, budget)
        });
        match result {
            Err(err @ TransferFailure::WorkerLost(_)) => Ok(Err(err)),
            other => other,
        }
    }

    fn finish(
        response: WorkerResponse,
        capture: Option<crate::console_bridge::NativeCapturedConsole>,
        budget: Option<ConsoleBudget>,
    ) -> ResultOf<Output> {
        let mut scopes = Vec::new();
        let root = if let Some(capture) = capture {
            capture
                .scopes
                .visit(&mut |s| {
                    scopes.push(ScopedConsoleTranscript {
                        scope_id: s.identity.scope_id,
                        pool_id: s.identity.pool_id,
                        task_id: s.identity.task_id,
                        attempt_id: s.identity.attempt_id,
                        transcript: Box::new(s.transcript.clone()),
                    });
                    Ok(())
                })
                .map_err(failure)?;
            Some(*capture.transcript)
        } else {
            None
        };
        crate::console_bridge::validate_imported_subtree(root.as_ref(), &scopes, budget)
            .map_err(failure)?;
        Ok((response, root, scopes))
    }

    pub(super) fn graph(
        &self,
        queues: runmat_runtime::parallel::queue::Endpoint,
        reference: crate::protocol::StagedGraphWorkerReference,
        store: &crate::local_store::ArtifactStore,
        token: runmat_execution::cancellation::CancellationToken,
    ) -> ResultOf<ResultOf<Output>> {
        use crate::test_workload::{GraphAttemptHost, GraphHostExecution};
        let assignment = reference.assignment.clone();
        let budget = reference.console_budget;
        let resources = reference.resources.clone();
        let bytes = usize::try_from(reference.stored_length).map_err(failure)?;
        let opened =
            crate::worker::open_staged_graph_in_store(reference, store).map_err(failure)?;
        let request = opened.program.request;
        if request.job_id.is_some()
            || opened.script_grant.is_some()
            || opened.program.attached_task_hooks.is_some()
            || request.project_runtime_policy.is_some()
            || request.selected_bundle_archives.iter().any(Option::is_some)
            || request.recipe.interop != runmat_types::InteropManifest::empty()
        {
            return Err(failure(
                "thread pools require local graph tasks without foreign dependencies or job hooks",
            ));
        }
        let controls = request.invocation_controls.as_ref().and_then(|c| c.console);
        let floor = request
            .input_allocation_floor_bytes(bytes)
            .map_err(failure)?;
        if crate::console_retention::allocation_floor(floor, controls, budget).map_err(failure)?
            > resources.memory_bytes
            || crate::console_retention::artifact_floor(0, controls, budget).map_err(failure)?
                > resources.max_artifact_bytes
        {
            return Err(failure(
                "graph inputs and console exceed thread reservation",
            ));
        }
        let quarantined = self.quarantined.clone();
        let result = self.schedule(assignment.worker_id, move || {
            if token.is_cancelled() {
                return Err(TransferFailure::Cancelled);
            }
            let _relay = runmat_runtime::parallel::queue::enter_worker(Rc::new(queues));
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .map_err(failure)?;
            let console_host =
                crate::worker::console::graph_host(controls, budget, &assignment, None)
                    .map_err(failure)?;
            let outcome =
                runtime.block_on(crate::test_workload::execute_host_selected_graph_request(
                    request,
                    Some(token.clone()),
                    None,
                    GraphAttemptHost {
                        console_host: console_host.clone(),
                        ..Default::default()
                    },
                ));
            let response = match outcome {
                GraphHostExecution::Completed(response) => response,
                GraphHostExecution::RetirementUnverified { message, owner } => {
                    // The host is thread-affine and still owns live resources.
                    // Quarantine it for the process lifetime on failed retirement.
                    quarantined.store(true, Ordering::Release);
                    std::mem::forget(owner);
                    return Err(TransferFailure::RetirementUnverified(message));
                }
            };
            let capture = if let Some(host) = console_host {
                Some(crate::console_bridge::NativeCapturedConsole {
                    transcript: Box::new(host.finish(!token.is_cancelled()).map_err(failure)?),
                    scopes: host.retained_console_source(),
                    budget: budget.ok_or_else(|| failure("missing thread console grant"))?,
                })
            } else {
                None
            };
            Self::finish(response, capture, budget)
        });
        match result {
            Err(err @ TransferFailure::WorkerLost(_)) => Ok(Err(err)),
            other => other,
        }
    }

    pub(crate) fn close(&self) {
        let workers = {
            let mut state = self
                .state
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            state.closed = true;
            std::mem::take(&mut state.slots)
        };
        runmat_gc::gc_safe_region(|| {
            for Worker { send, join } in workers.into_values() {
                drop(send);
                let _ = join.join();
            }
        });
    }
}
impl Drop for Workers {
    fn drop(&mut self) {
        self.close();
    }
}

#[test]
fn thread_slots_overlap_reuse_and_retire() {
    use std::time::Duration;
    let workers = Arc::new(Workers::default());
    let mut completion = super::TaskCompletion::new();
    completion.threads = Some(workers.clone());
    let token = completion.thread_token();
    let first = WorkerId::derive(&[b"first"]);
    let second = WorkerId::derive(&[b"second"]);
    let origin = || (std::process::id(), thread::current().id());
    let caller = origin();
    let a = workers.schedule(first, origin).unwrap();
    assert_eq!(a.0, caller.0);
    assert_ne!(a.1, caller.1);
    let (ready, started) = mpsc::channel();
    let timeout = Duration::from_secs(10);
    thread::scope(|scope| {
        let pool = &workers;
        let running = scope.spawn(move || {
            pool.schedule(first, move || {
                let runtime = tokio::runtime::Builder::new_current_thread().enable_time().build().unwrap();
                runtime.block_on(async move {
                    let mut cancelled = std::pin::pin!(token.cancelled());
                    tokio::select! {
                        biased;
                        _ = &mut cancelled => panic!("cancelled before registration"),
                        _ = std::future::ready(()) => ready.send(()).unwrap(),
                    }
                    tokio::select! {
                        biased;
                        _ = tokio::time::sleep(timeout) => panic!("cancellation did not wake a suspended task"),
                        reason = cancelled => assert_eq!(reason, runmat_execution::CancellationReason::User),
                    }
                });
                origin()
            })
        });
        started.recv_timeout(timeout).unwrap();
        let b = workers.schedule(second, origin).unwrap();
        completion.cancel();
        assert_eq!(completion.completion_order(), None);
        assert_eq!(running.join().unwrap().unwrap(), a);
        assert_eq!(b.0, caller.0);
        assert_ne!(b.1, a.1);
        assert_ne!(b.1, caller.1);
    });
    assert!(matches!(
        workers.schedule(first, || panic!("worker panic")),
        Err(TransferFailure::WorkerLost(_))
    ));
    assert_ne!(workers.schedule(first, origin).unwrap(), a);
    workers.close();
    assert!(matches!(
        workers.schedule(first, origin),
        Err(TransferFailure::Cancelled)
    ));
}
