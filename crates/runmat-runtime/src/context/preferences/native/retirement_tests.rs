use super::*;
use runmat_execution::profiling::{CommandProfilingRoot, DeferredWorkCounts};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};

struct Capture(Arc<AtomicBool>);

impl Drop for Capture {
    fn drop(&mut self) {
        self.0.store(true, Ordering::SeqCst);
    }
}

#[test]
fn queued_unrun_work_retires_capture_then_records_missing() {
    let command = CommandProfilingRoot::new();
    let retired = Arc::new(AtomicBool::new(false));
    let capture = Capture(Arc::clone(&retired));
    let work = BlockingWork::new(
        move || drop(capture),
        command.receipt().begin_deferred_work(),
    );
    drop(work);
    assert!(retired.load(Ordering::SeqCst));
    assert_eq!(
        command.seal().deferred_work,
        Some(DeferredWorkCounts {
            admitted: 1,
            missing: 1,
            ..DeferredWorkCounts::default()
        })
    );
}

#[test]
fn completed_attempt_transfers_returned_owner_to_caller() {
    let command = CommandProfilingRoot::new();
    let retired = Arc::new(AtomicBool::new(false));
    let capture = Capture(Arc::clone(&retired));
    let returned =
        BlockingWork::new(move || capture, command.receipt().begin_deferred_work()).run();
    assert!(!retired.load(Ordering::SeqCst));
    assert_eq!(
        command.seal().deferred_work,
        Some(DeferredWorkCounts {
            admitted: 1,
            completed: 1,
            ..DeferredWorkCounts::default()
        })
    );
    drop(returned);
    assert!(retired.load(Ordering::SeqCst));
}

#[test]
fn unwound_worker_records_missing() {
    let command = CommandProfilingRoot::new();
    let retired = Arc::new(AtomicBool::new(false));
    let capture = Capture(Arc::clone(&retired));
    let work = BlockingWork::new(
        move || {
            let _capture = capture;
            panic!("worker panic");
        },
        command.receipt().begin_deferred_work(),
    );
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| work.run())).is_err());
    assert!(retired.load(Ordering::SeqCst));
    assert_eq!(
        command.seal().deferred_work,
        Some(DeferredWorkCounts {
            admitted: 1,
            missing: 1,
            ..DeferredWorkCounts::default()
        })
    );
}
