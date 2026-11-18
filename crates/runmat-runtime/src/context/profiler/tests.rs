use super::*;
use std::rc::Rc;

fn runtime() -> RuntimeContext {
    RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
}
fn start(runtime: &RuntimeContext, invocations: usize, history: usize, mode: ProfilerHistoryMode) {
    let prepared = runtime
        .prepare_profiler_collector(
            ProfilerCapacities {
                invocations,
                history,
            },
            mode,
        )
        .unwrap();
    runtime.commit_profiler_collector(prepared).unwrap();
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn nested_invocations_keep_parent_identity_and_history_saturation_keeps_timings() {
    let runtime = runtime();
    start(&runtime, 4, 1, ProfilerHistoryMode::Timestamp);
    let parent = runtime.begin_profiler_invocation(None).unwrap();
    let parent_id = parent.id();
    let child = runtime
        .clone()
        .begin_profiler_invocation(Some(parent_id))
        .unwrap();
    let child_id = child.id();
    let replacement = runtime
        .prepare_profiler_collector(
            ProfilerCapacities {
                invocations: 2,
                history: 0,
            },
            ProfilerHistoryMode::None,
        )
        .unwrap();
    assert!(matches!(
        runtime.commit_profiler_collector(replacement),
        Err(ProfilerCollectorError::ActiveInvocations)
    ));
    assert_eq!(runtime.profiler_collector_status().unwrap().active, 2);
    assert!(matches!(
        runtime.set_profiler_running(false),
        Err(ProfilerCollectorError::ActiveInvocations)
    ));
    let child_elapsed = child.finish(&runtime).unwrap();
    let parent_elapsed = parent.finish(&runtime).unwrap();
    assert!(parent_elapsed >= child_elapsed);
    let status = runtime.profiler_collector_status().unwrap();
    assert_eq!(status.active, 0);
    assert_eq!(status.invocations, 2);
    assert_eq!(status.history, 1);
    assert!(status.history_truncated);
    assert_eq!(status.fault, None);
    {
        let state = runtime.state().profiler.borrow();
        let collector = state.collector.as_ref().unwrap();
        assert_eq!(
            collector.invocations[child_id.ordinal].parent,
            Some(parent_id)
        );
        assert_eq!(
            collector.invocations[parent_id.ordinal].elapsed,
            Some(parent_elapsed)
        );
        assert_eq!(collector.history[0].invocation, parent_id);
        assert!(!collector.history[0].exit);
        assert!(collector.history[0].timestamp.is_some());
    }
    runtime.set_profiler_running(false).unwrap();
    assert!(matches!(
        runtime.begin_profiler_invocation(None),
        Err(ProfilerCollectorError::NotRunning)
    ));
    runtime.set_profiler_running(true).unwrap();
    runtime
        .begin_profiler_invocation(None)
        .unwrap()
        .finish(&runtime)
        .unwrap();
    assert_eq!(runtime.profiler_collector_status().unwrap().invocations, 3);
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn preparation_conflicts_and_clear_fence_old_guards_without_mutating_new_generation() {
    let runtime = runtime();
    start(&runtime, 3, 0, ProfilerHistoryMode::None);
    let before = runtime.profiler_configuration();
    assert!(matches!(
        runtime.prepare_profiler_collector(
            ProfilerCapacities {
                invocations: usize::MAX,
                history: 0
            },
            ProfilerHistoryMode::None
        ),
        Err(ProfilerCollectorError::Allocation(_))
    ));
    assert_eq!(runtime.profiler_configuration(), before);
    let staged = runtime
        .prepare_profiler_collector(
            ProfilerCapacities {
                invocations: 2,
                history: 2,
            },
            ProfilerHistoryMode::Sequence,
        )
        .unwrap();
    runtime.set_profiler_running(false).unwrap();
    assert!(matches!(
        runtime.commit_profiler_collector(staged),
        Err(ProfilerCollectorError::TransitionConflict)
    ));
    assert_eq!(runtime.profiler_configuration(), before);
    runtime.set_profiler_running(true).unwrap();
    let stale = runtime.begin_profiler_invocation(None).unwrap();
    let stale_id = stale.id();
    runtime.clear_profiler_collector().unwrap();
    assert_eq!(
        runtime.profiler_configuration(),
        before,
        "clear preserves established options"
    );
    start(&runtime, 3, 2, ProfilerHistoryMode::Sequence);
    assert!(matches!(
        runtime.begin_profiler_invocation(Some(stale_id)),
        Err(ProfilerCollectorError::InvalidParent)
    ));
    let fresh = runtime.begin_profiler_invocation(None).unwrap();
    assert_ne!(stale_id, fresh.id());
    assert!(matches!(
        stale.finish(&runtime),
        Err(ProfilerCollectorError::TransitionConflict)
    ));
    assert_eq!(runtime.profiler_collector_status().unwrap().fault, None);
    fresh.finish(&runtime).unwrap();
    assert_eq!(runtime.profiler_collector_status().unwrap().history, 2);
    assert!(runtime
        .state()
        .profiler
        .borrow()
        .collector
        .as_ref()
        .unwrap()
        .history
        .iter()
        .all(|event| event.timestamp.is_none()));
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn sessions_reject_foreign_parent_tokens_and_abandoned_guards_never_fabricate_exit() {
    let first = runtime();
    let second = runtime();
    start(&first, 2, 2, ProfilerHistoryMode::Sequence);
    start(&second, 2, 2, ProfilerHistoryMode::Sequence);
    let guard = first.begin_profiler_invocation(None).unwrap();
    assert!(matches!(
        second.begin_profiler_invocation(Some(guard.id())),
        Err(ProfilerCollectorError::InvalidParent)
    ));
    drop(guard);
    let status = first.profiler_collector_status().unwrap();
    assert_eq!(status.fault, Some(ProfilerFault::Abandoned));
    assert!(!status.running);
    assert_eq!(status.history, 1);
    assert!(matches!(
        first.set_profiler_running(true),
        Err(ProfilerCollectorError::Invalidated)
    ));
    second
        .begin_profiler_invocation(None)
        .unwrap()
        .finish(&second)
        .unwrap();
    assert_eq!(second.profiler_collector_status().unwrap().fault, None);
    let live = second.begin_profiler_invocation(None).unwrap();
    let weak = Rc::downgrade(second.state());
    // This internal test retains no RuntimeContext in the invocation guard.
    drop(second);
    assert!(weak.upgrade().is_none());
    drop(live);
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn invocation_capacity_exhaustion_is_a_fault_not_silent_history_truncation() {
    let runtime = runtime();
    start(&runtime, 1, 0, ProfilerHistoryMode::None);
    runtime
        .begin_profiler_invocation(None)
        .unwrap()
        .finish(&runtime)
        .unwrap();
    assert!(matches!(
        runtime.begin_profiler_invocation(None),
        Err(ProfilerCollectorError::CapacityExhausted)
    ));
    let status = runtime.profiler_collector_status().unwrap();
    assert_eq!(status.fault, Some(ProfilerFault::Capacity));
    assert!(!status.history_truncated);
}
