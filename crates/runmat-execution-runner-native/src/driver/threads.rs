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
pub(crate) struct Workers(Mutex<State>);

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
            let mut state = self.0.lock().map_err(failure)?;
            if state.closed {
                return Err(TransferFailure::Cancelled);
            }
            let worker = match state.slots.entry(id) {
                std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
                std::collections::hash_map::Entry::Vacant(entry) => {
                    let (send, recv) = mpsc::channel::<Work>();
                    let join = thread::Builder::new()
                        .name(format!("runmat-pool-{id:?}"))
                        .stack_size(16 * 1024 * 1024)
                        .spawn(move || {
                            while let Ok(job) = runmat_gc::gc_safe_region(|| recv.recv()) {
                                if std::panic::catch_unwind(std::panic::AssertUnwindSafe(job))
                                    .is_err()
                                {
                                    break;
                                }
                            }
                        })
                        .map_err(failure)?;
                    entry.insert(Worker { send, join })
                }
            };
            thread_id = worker.join.thread().id();
            worker
                .send
                .send(Box::new(move || {
                    let _ = reply.send(work());
                }))
                .map_err(|_| failure("thread worker exited before accepting its task"))?;
        }
        if let Ok(value) = runmat_gc::gc_safe_region(|| result.recv()) {
            return Ok(value);
        }
        // A panicked interpreter may have left thread-local state behind.
        // Only retire this generation, even if another waiter replaced it.
        let retired = {
            let mut state = self.0.lock().map_err(failure)?;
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
        id: WorkerId,
        request: ReservedProgramExecutionRequest,
        broker: Arc<ProcessCollectiveBroker>,
        stop: Arc<AtomicBool>,
        budget: Option<ConsoleBudget>,
        identity: RuntimeConsoleScopeIdentity,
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
        if program.console.is_some() != budget.is_some() {
            return Err(failure("thread console reservation mismatch"));
        }
        let result = self.schedule(id, move || {
            if stop.load(Ordering::Acquire) {
                return Err(TransferFailure::Cancelled);
            }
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
            let console_owner = budget
                .map(|budget| {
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
        });
        match result {
            Err(err @ TransferFailure::WorkerLost(_)) => Ok(Err(err)),
            other => other,
        }
    }

    pub(crate) fn close(&self) {
        let workers = {
            let mut state = self.0.lock().unwrap_or_else(|poison| poison.into_inner());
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
    let workers = Workers::default();
    let first = WorkerId::derive(&[b"first"]);
    let second = WorkerId::derive(&[b"second"]);
    let origin = || (std::process::id(), thread::current().id());
    let caller = origin();
    let a = workers.schedule(first, origin).unwrap();
    assert_eq!(a.0, caller.0);
    assert_ne!(a.1, caller.1);
    let (ready, started) = mpsc::channel();
    let (release, wait) = mpsc::channel();
    let timeout = Duration::from_secs(10);
    thread::scope(|scope| {
        let pool = &workers;
        let running = scope.spawn(move || {
            pool.schedule(first, move || {
                ready.send(()).unwrap();
                wait.recv_timeout(timeout).unwrap();
                origin()
            })
        });
        started.recv_timeout(timeout).unwrap();
        let b = workers
            .schedule(second, move || {
                release.send(()).unwrap();
                origin()
            })
            .unwrap();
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
