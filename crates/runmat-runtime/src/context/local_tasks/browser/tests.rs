use super::*;
use crate::context::{LocalTaskCommandOrigin, RuntimeContext, RuntimeServicePorts};
use crate::execution::RuntimeExecutionService;
use runmat_execution::profiling::CommandProfilingRoot;
use std::marker::PhantomPinned;
use std::task::{Context, Poll};
use wasm_bindgen_test::wasm_bindgen_test;

fn owner() -> RuntimeContextLocalId {
    RuntimeContext::new(Rc::new(RuntimeExecutionService::new())).local_identity()
}

#[wasm_bindgen_test(async)]
async fn reentrant_shutdown_cannot_prove_retirement_during_child_drop() {
    struct Probe {
        supervisor: Weak<BrowserLocalTaskSupervisor>,
        observed_pending: Rc<Cell<bool>>,
    }
    impl Drop for Probe {
        fn drop(&mut self) {
            let supervisor = self.supervisor.upgrade().expect("host is live");
            let mut retirement = Box::pin(supervisor.shutdown_and_retire());
            let wake = futures::task::noop_waker();
            let mut context = Context::from_waker(&wake);
            self.observed_pending
                .set(retirement.as_mut().poll(&mut context).is_pending());
        }
    }
    let supervisor = Rc::new(BrowserLocalTaskSupervisor::new());
    let observed_pending = Rc::new(Cell::new(false));
    let probe = Probe {
        supervisor: Rc::downgrade(&supervisor),
        observed_pending: observed_pending.clone(),
    };
    let owner = owner();
    let _lease = supervisor
        .submission_port(owner)
        .spawn_local(
            owner,
            Box::pin(async move {
                let _probe = probe;
                std::future::pending::<()>().await;
            }),
        )
        .expect("child admission");
    supervisor.shutdown();
    assert!(
        observed_pending.get(),
        "the exact dropping slot must stay visible"
    );
    supervisor.shutdown_and_retire().await;
    assert!(supervisor.0.tasks.borrow().is_empty());
}

fn profiled_runtime(
    supervisor: &BrowserLocalTaskSupervisor,
    command: &CommandProfilingRoot,
) -> RuntimeContext {
    let runtime = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    runtime
        .clone()
        .with_service_ports(
            RuntimeServicePorts::default()
                .with_local_tasks(supervisor.submission_port(runtime.local_identity())),
        )
        .with_command_profiling(command.receipt())
}

#[wasm_bindgen_test(async)]
async fn browser_canonical_ready_and_active_cancel_settle_after_task_retirement() {
    let supervisor = Rc::new(BrowserLocalTaskSupervisor::new());
    let completed = CommandProfilingRoot::new();
    let ready_runtime = profiled_runtime(&supervisor, &completed);
    let ready = ready_runtime
        .spawn_local_with_command_origin(
            "browser ready",
            LocalTaskCommandOrigin::CurrentSelected,
            |selected| {
                assert!(selected.command_profiling().is_some());
                Box::pin(async {})
            },
        )
        .expect("ready admission");
    assert_eq!(ready.join().await, RuntimeLocalTaskOutcome::Completed);
    assert_eq!(completed.seal().deferred_work.expect("valid").completed, 1);

    let cancelled = CommandProfilingRoot::new();
    let cancelled_runtime = profiled_runtime(&supervisor, &cancelled);
    let weak = Rc::downgrade(&supervisor);
    let active = cancelled_runtime
        .spawn_local_with_command_origin(
            "browser active cancellation",
            LocalTaskCommandOrigin::CurrentSelected,
            move |_| {
                Box::pin(async move {
                    weak.upgrade().expect("host alive").shutdown();
                })
            },
        )
        .expect("active admission");
    assert_eq!(active.join().await, RuntimeLocalTaskOutcome::Cancelled);
    supervisor.shutdown_and_retire().await;
    assert!(active.state.retired.get());
    assert!(supervisor.0.tasks.borrow().is_empty());
    assert_eq!(cancelled.seal().deferred_work.expect("valid").missing, 1);
}

#[wasm_bindgen_test]
fn browser_rejected_foreign_admission_drops_future_before_failed_receipt() {
    let supervisor = BrowserLocalTaskSupervisor::new();
    let foreign = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    let command = CommandProfilingRoot::new();
    let runtime = foreign
        .with_service_ports(
            RuntimeServicePorts::default().with_local_tasks(supervisor.submission_port(owner())),
        )
        .with_command_profiling(command.receipt());
    let drops = Rc::new(Cell::new(0));
    let task_drops = drops.clone();
    let result = runtime.spawn_local_with_command_origin(
        "browser foreign admission",
        LocalTaskCommandOrigin::CurrentSelected,
        move |_| Box::pin(PendingDrop(task_drops, PhantomPinned)),
    );
    assert!(result.is_err());
    assert_eq!(drops.get(), 1);
    assert_eq!(command.seal().deferred_work.expect("valid").failed, 1);
}

#[wasm_bindgen_test]
fn browser_unpolled_shutdown_retires_deferred_future_as_missing() {
    let supervisor = BrowserLocalTaskSupervisor::new();
    let command = CommandProfilingRoot::new();
    let runtime = profiled_runtime(&supervisor, &command);
    let drops = Rc::new(Cell::new(0));
    let task_drops = drops.clone();
    let lease = runtime
        .spawn_local_with_command_origin(
            "browser pending",
            LocalTaskCommandOrigin::CurrentSelected,
            move |_| Box::pin(PendingDrop(task_drops, PhantomPinned)),
        )
        .expect("pending admission");
    supervisor.shutdown();
    assert_eq!(drops.get(), 1);
    assert_eq!(lease.outcome(), Some(RuntimeLocalTaskOutcome::Cancelled));
    assert_eq!(command.seal().deferred_work.expect("valid").missing, 1);
}

#[wasm_bindgen_test(async)]
async fn browser_event_loop_completes_local_non_send_task() {
    let supervisor = BrowserLocalTaskSupervisor::new();
    let owner = owner();
    let count = Rc::new(Cell::new(0));
    let child_count = count.clone();
    let lease = supervisor
        .submission_port(owner)
        .spawn_local(
            owner,
            Box::pin(async move {
                child_count.set(1);
            }),
        )
        .expect("spawn");
    assert_eq!(lease.join().await, RuntimeLocalTaskOutcome::Completed);
    assert_eq!(count.get(), 1);
}

#[wasm_bindgen_test(async)]
async fn browser_shutdown_from_current_callback_reports_cancelled() {
    let supervisor = Rc::new(BrowserLocalTaskSupervisor::new());
    let weak = Rc::downgrade(&supervisor);
    let owner = owner();
    let lease = supervisor
        .submission_port(owner)
        .spawn_local(
            owner,
            Box::pin(async move {
                weak.upgrade().expect("host owns supervisor").shutdown();
                // The child reaches Ready in the same poll that requested shutdown.
            }),
        )
        .expect("spawn");
    assert_eq!(lease.join().await, RuntimeLocalTaskOutcome::Cancelled);
    assert_eq!(lease.outcome(), Some(RuntimeLocalTaskOutcome::Cancelled));
}

struct PendingDrop(Rc<Cell<usize>>, PhantomPinned);

impl Future for PendingDrop {
    type Output = ();
    fn poll(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<Self::Output> {
        Poll::Pending
    }
}
impl Drop for PendingDrop {
    fn drop(&mut self) {
        self.0.set(self.0.get() + 1);
    }
}

#[wasm_bindgen_test]
fn browser_shutdown_drops_unpolled_pinned_child_synchronously() {
    let supervisor = BrowserLocalTaskSupervisor::new();
    let owner = owner();
    let drops = Rc::new(Cell::new(0));
    let lease = supervisor
        .submission_port(owner)
        .spawn_local(owner, Box::pin(PendingDrop(drops.clone(), PhantomPinned)))
        .expect("spawn");
    supervisor.shutdown();
    assert_eq!(drops.get(), 1);
    assert_eq!(lease.outcome(), Some(RuntimeLocalTaskOutcome::Cancelled));
}
