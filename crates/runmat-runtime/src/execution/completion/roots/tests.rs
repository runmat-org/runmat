use super::*;
use crate::context::{
    host_effect::ManagedHostEffectLedger, ParallelCapability, RuntimeParallelResources,
    RuntimeParallelService, RuntimeServicePorts,
};
use std::cell::RefCell;
use std::rc::Rc;

thread_local! {
    static AFTER_ROOT_PLAN: RefCell<Option<Box<dyn FnMut()>>> = RefCell::new(None);
}

/// Runs between planning and publication: the window where a root added or
/// released on another thread stales the plan.
pub(super) fn after_root_plan() {
    let hook = AFTER_ROOT_PLAN.with(|hook| hook.borrow_mut().take());
    if let Some(mut hook) = hook {
        hook();
        AFTER_ROOT_PLAN.with(|slot| *slot.borrow_mut() = Some(hook));
    }
}

struct HookGuard;
impl Drop for HookGuard {
    fn drop(&mut self) {
        AFTER_ROOT_PLAN.with(|slot| slot.borrow_mut().take());
    }
}

fn install_hook(hook: impl FnMut() + 'static) -> HookGuard {
    AFTER_ROOT_PLAN.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
    HookGuard
}

struct Finite(ManagedHostEffectLedger);
impl RuntimeParallelService for Finite {
    fn supports(&self, _: ParallelCapability) -> bool {
        false
    }
    fn placement_resources(&self) -> RuntimeParallelResources {
        let state = self.0.snapshot();
        RuntimeParallelResources {
            memory_available_bytes: Some(state.free_bytes()),
            epoch: state.epoch,
            ..Default::default()
        }
    }
    fn managed_host_effect_ledger(&self) -> Option<ManagedHostEffectLedger> {
        Some(self.0.clone())
    }
}

fn finite_runtime() -> RuntimeContext {
    let ledger = ManagedHostEffectLedger::new(16 * 1024 * 1024);
    RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
        .with_service_ports(RuntimeServicePorts::default().with_parallel(Rc::new(Finite(ledger))))
}

/// Root a held handle through the finite captured path while `changes` roots
/// are added to the shared registry inside the plan-to-publish window.
fn root_with_racing_changes(
    changes: usize,
) -> Result<RootedValueHandles, RootedValueAdmissionError> {
    let target = runmat_gc::gc_allocate_rooted(Value::Num(1.0)).expect("rooted target");
    let runtime = finite_runtime();
    let captured = CapturedHostAllocation::capture(&runtime).expect("capture");
    assert!(
        captured.trace_scratch().is_some(),
        "the finite runtime must take the admitted plan path"
    );
    let racing = Rc::new(RefCell::new(Vec::new()));
    let sink = racing.clone();
    let mut remaining = changes;
    let _hook = install_hook(move || {
        if remaining > 0 {
            remaining -= 1;
            sink.borrow_mut()
                .push(runmat_gc::gc_allocate_rooted(Value::Num(2.0)).expect("racing root"));
        }
    });
    let result = RootedValueHandles::for_values_and_handles_iterator_captured(
        std::iter::empty(),
        std::iter::once(target.handle()),
        &runtime,
        &captured,
    );
    drop(racing);
    result
}

#[test]
fn root_plan_replans_after_a_root_change_in_the_publish_window() {
    runmat_gc::gc_test_context(|| {
        let roots =
            root_with_racing_changes(1).expect("a stale plan must be re-planned, not reported");
        assert!(!roots.is_empty());
    });
}

#[test]
fn root_plan_publishes_through_racing_changes_on_every_attempt() {
    // Racing roots move the registry revision before every publication, as
    // other interpreter threads do in a parallel test run. The target handle
    // is already in the table, so each plan still fits and the first one
    // publishes (runmat-gc validate_plan); a stale report needs a plan whose
    // table was retired, which runmat-gc's root_admission tests cover.
    runmat_gc::gc_test_context(|| {
        let roots = root_with_racing_changes(ROOT_PLAN_ATTEMPTS)
            .expect("racing root changes that keep the planned table must not stale the plan");
        assert!(!roots.is_empty());
    });
}
