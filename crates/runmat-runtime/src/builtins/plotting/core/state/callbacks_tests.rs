use super::*;
use crate::execution::RuntimeExecutionService;
use runmat_types::{ForeignAffinity, ForeignLifetime, ForeignOwnership, ForeignTypeIdentity};
use runmat_value::{ForeignRef, ForeignResourceKey, ForeignResourceRelease};
use std::rc::Rc;

runmat_thread_local! {
    static ON_FOREIGN_RELEASE: RefCell<Option<Box<dyn Fn()>>> = RefCell::new(None);
}

#[derive(Debug)]
struct ReenterRootMap;

impl ForeignResourceRelease for ReenterRootMap {
    fn release(&self, _: &ForeignResourceKey) {
        let callback = ON_FOREIGN_RELEASE.with(|slot| slot.borrow_mut().take());
        callback.expect("selected reentrant release witness")();
    }
}

fn reentrant_value() -> Value {
    Value::Foreign(ForeignRef::managed(
        ForeignResourceKey {
            host_identity: "plot-callback-test".into(),
            handle: 1,
            generation: 1,
        },
        ForeignTypeIdentity {
            family: "test".into(),
            name: "reentrant-plot-callback-root".into(),
            version: 1,
        },
        ForeignOwnership::Shared,
        ForeignAffinity::OriginThread,
        ForeignLifetime::Session,
        Arc::new(ReenterRootMap),
    ))
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn direct_root_retirement_reenters_after_tls_borrow_ends() {
    let before = direct_root_count();
    let token = retain(reentrant_value(), "fsurf").expect("retain managed value");
    ON_FOREIGN_RELEASE.with(|slot| {
        *slot.borrow_mut() = Some(Box::new(move || assert_eq!(direct_root_count(), before)));
    });
    drop(token);
    ON_FOREIGN_RELEASE.with(|slot| assert!(slot.borrow().is_none()));
}

#[test]
fn session_root_pruning_reenters_after_context_borrow_ends() {
    let runtime = crate::context::RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    let token = {
        let _active = runtime.enter();
        retain(reentrant_value(), "fsurf").expect("retain managed value")
    };
    let selected = runtime.clone();
    ON_FOREIGN_RELEASE.with(|slot| {
        *slot.borrow_mut() = Some(Box::new(move || {
            assert_eq!(selected.plot_callback_root_count(), 0)
        }));
    });
    drop(token);
    assert_eq!(runtime.plot_callback_root_count(), 0);
    ON_FOREIGN_RELEASE.with(|slot| assert!(slot.borrow().is_none()));
}

#[test]
fn application_data_overwrite_and_close_retire_before_return_without_a_pruning_read() {
    use crate::builtins::plotting::state::{self, app_data};
    use crate::builtins::plotting::tests::{ensure_plot_test_env, lock_plot_registry};
    let _plots = lock_plot_registry();
    ensure_plot_test_env();
    state::reset_plot_state();
    let runtime = crate::context::RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    let handle = state::FigureHandle::from(71);
    state::select_figure(handle);
    let receiver = state::figure_graphics_receiver(handle).unwrap().unwrap();
    app_data::store(
        Some(&runtime),
        Some(&receiver),
        "payload".into(),
        reentrant_value(),
    )
    .unwrap();
    let selected = runtime.clone();
    ON_FOREIGN_RELEASE.with(|slot| {
        *slot.borrow_mut() = Some(Box::new(move || {
            // Neither observation prunes roots. The finalizer can borrow
            // both owners only after publication released their guards.
            assert_eq!(selected.state().graphics_values.borrow_mut().len(), 1);
            assert_eq!(state::figure_handles(), vec![handle]);
        }));
    });
    app_data::store(
        Some(&runtime),
        Some(&receiver),
        "payload".into(),
        Value::Bool(true),
    )
    .unwrap();
    ON_FOREIGN_RELEASE.with(|slot| {
        assert!(
            slot.borrow().is_none(),
            "overwrite must physically release the old value before returning"
        )
    });

    app_data::store(
        Some(&runtime),
        Some(&receiver),
        "payload".into(),
        reentrant_value(),
    )
    .unwrap();
    let selected = runtime.clone();
    ON_FOREIGN_RELEASE.with(|slot| {
        *slot.borrow_mut() = Some(Box::new(move || {
            assert!(selected.state().graphics_values.borrow_mut().is_empty());
            assert!(state::figure_handles().is_empty());
        }));
    });
    futures::executor::block_on(crate::builtins::close::close_builtin(
        Some(runtime.clone()),
        crate::builtins::common::test_support::builtin_arguments(vec![Value::Num(71.0)]),
    ))
    .unwrap();
    ON_FOREIGN_RELEASE.with(|slot| {
        assert!(
            slot.borrow().is_none(),
            "ordinary close must release revoked app data before returning"
        )
    });
}

#[test]
fn bulk_close_detaches_all_revoked_roots_before_foreign_release() {
    use crate::builtins::plotting::state::{self, app_data};
    use crate::builtins::plotting::tests::{ensure_plot_test_env, lock_plot_registry};
    let _plots = lock_plot_registry();
    ensure_plot_test_env();
    state::reset_plot_state();
    let runtime = crate::context::RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    for id in 74..77 {
        let handle = state::FigureHandle::from(id);
        state::select_figure(handle);
        let receiver = state::figure_graphics_receiver(handle).unwrap().unwrap();
        app_data::store(
            Some(&runtime),
            Some(&receiver),
            "payload".into(),
            if id == 74 {
                reentrant_value()
            } else {
                Value::Bool(true)
            },
        )
        .unwrap();
    }
    let selected = runtime.clone();
    ON_FOREIGN_RELEASE.with(|slot| {
        *slot.borrow_mut() = Some(Box::new(move || {
            // The unbounded drain detaches the whole batch under one
            // borrow before any finalizer runs. Neither read prunes.
            assert!(selected.state().graphics_values.borrow_mut().is_empty());
            assert!(state::figure_handles().is_empty());
        }));
    });
    futures::executor::block_on(crate::builtins::close::close_builtin(
        Some(runtime),
        crate::builtins::common::test_support::builtin_arguments(vec![Value::String("all".into())]),
    ))
    .unwrap();
    ON_FOREIGN_RELEASE.with(|slot| assert!(slot.borrow().is_none()));
}

#[test]
fn empty_close_does_not_drain_unrelated_revoked_roots() {
    use crate::builtins::plotting::state;
    use crate::builtins::plotting::tests::{ensure_plot_test_env, lock_plot_registry};
    let _plots = lock_plot_registry();
    ensure_plot_test_env();
    state::reset_plot_state();
    let runtime = crate::context::RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    let token = retain_value_in_context(Some(&runtime), reentrant_value(), "setappdata").unwrap();
    ON_FOREIGN_RELEASE.with(|slot| *slot.borrow_mut() = Some(Box::new(|| {})));
    drop(token);
    futures::executor::block_on(crate::builtins::close::close_builtin(
        Some(runtime.clone()),
        crate::builtins::common::test_support::builtin_arguments(vec![]),
    ))
    .unwrap();
    ON_FOREIGN_RELEASE.with(|slot| assert!(slot.borrow().is_some()));
    runtime.prune_revoked_graphics_values();
    ON_FOREIGN_RELEASE.with(|slot| assert!(slot.borrow().is_none()));
}

#[test]
fn failed_cross_session_app_data_write_retires_only_its_unpublished_root() {
    use crate::builtins::plotting::state::{self, app_data};
    use crate::builtins::plotting::tests::{ensure_plot_test_env, lock_plot_registry};
    let _plots = lock_plot_registry();
    ensure_plot_test_env();
    state::reset_plot_state();
    let owner = crate::context::RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    let other = crate::context::RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    let handle = state::FigureHandle::from(72);
    state::select_figure(handle);
    let receiver = state::figure_graphics_receiver(handle).unwrap().unwrap();
    app_data::store(
        Some(&owner),
        Some(&receiver),
        "payload".into(),
        Value::Num(19.0),
    )
    .unwrap();
    let selected = other.clone();
    ON_FOREIGN_RELEASE.with(|slot| {
        *slot.borrow_mut() = Some(Box::new(move || {
            assert!(selected.state().graphics_values.borrow_mut().is_empty());
            assert_eq!(state::figure_handles(), vec![handle]);
        }));
    });
    let failure = app_data::store(
        Some(&other),
        Some(&receiver),
        "payload".into(),
        reentrant_value(),
    )
    .unwrap_err();
    assert_eq!(
        failure.identifier(),
        Some("RunMat:graphics:AppDataOwnerMismatch")
    );
    // Prove the failed new root was released before any getappdata/count
    // access could incidentally prune it.
    ON_FOREIGN_RELEASE.with(|slot| assert!(slot.borrow().is_none()));
    assert_eq!(owner.state().graphics_values.borrow().len(), 1);
    assert_eq!(
        app_data::load_named(Some(&owner), Some(&receiver), "payload").unwrap(),
        Some(Value::Num(19.0))
    );
    state::close_figure(Some(handle)).unwrap();
    owner.prune_revoked_graphics_values();
}

#[test]
fn foreign_context_close_revokes_but_does_not_borrow_the_originating_value_owner() {
    use crate::builtins::plotting::state::{self, app_data};
    use crate::builtins::plotting::tests::{ensure_plot_test_env, lock_plot_registry};
    let _plots = lock_plot_registry();
    ensure_plot_test_env();
    state::reset_plot_state();
    let owner = crate::context::RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    let other = crate::context::RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    let handle = state::FigureHandle::from(73);
    state::select_figure(handle);
    let receiver = state::figure_graphics_receiver(handle).unwrap().unwrap();
    app_data::store(
        Some(&owner),
        Some(&receiver),
        "payload".into(),
        reentrant_value(),
    )
    .unwrap();
    let selected = owner.clone();
    ON_FOREIGN_RELEASE.with(|slot| {
        *slot.borrow_mut() = Some(Box::new(move || {
            assert!(selected.state().graphics_values.borrow_mut().is_empty());
            assert!(state::figure_handles().is_empty());
        }));
    });
    futures::executor::block_on(crate::builtins::close::close_builtin(
        Some(other),
        crate::builtins::common::test_support::builtin_arguments(vec![Value::Num(73.0)]),
    ))
    .unwrap();
    ON_FOREIGN_RELEASE.with(|slot| {
        assert!(
            slot.borrow().is_some(),
            "a different context cannot perform owner-lane physical retirement"
        )
    });
    assert!(owner
        .state()
        .graphics_values
        .borrow()
        .values()
        .all(|root| !root.live.load(Ordering::Acquire)));
    owner.prune_revoked_graphics_values();
    ON_FOREIGN_RELEASE.with(|slot| assert!(slot.borrow().is_none()));
}

#[test]
fn callback_is_visible_only_to_its_owner_and_released_with_session() {
    let first = crate::context::RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    let second = crate::context::RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    let value_token =
        retain_value_in_context(Some(&first), Value::Bool(true), "setappdata").unwrap();
    let token = {
        let _active = first.enter();
        retain_behavior(Value::Num(17.0), "pan").unwrap()
    };
    {
        let _active = second.enter();
        assert!(resolve(&token, "get").is_err());
        assert!(value_token.resolve_in_context(Some(&second)).is_none());
    }
    {
        let _active = first.enter();
        assert_eq!(resolve(&token, "get").unwrap(), Value::Num(17.0));
        assert_eq!(
            value_token.resolve_in_context(Some(&first)),
            Some(Value::Bool(true))
        );
    }
    let session = first.session_lease();
    let surviving_copy = token.clone();
    drop(first);
    assert!(session.upgrade().is_none());
    assert!(resolve(&token, "get").is_err());
    assert!(resolve(&surviving_copy, "get").is_err());
    assert!(value_token.resolve_in_context(None).is_none());
}

#[test]
fn copied_chart_tokens_retain_one_direct_callable_until_last_owner_drops() {
    let token = retain(Value::Num(3.0), "fsurf").unwrap();
    assert_eq!(resolve(&token, "get").unwrap(), Value::Num(3.0));
    let copy = token.clone();
    drop(token);
    assert_eq!(resolve(&copy, "get").unwrap(), Value::Num(3.0));
    assert_eq!(direct_root_count(), 1);
    drop(copy);
    assert_eq!(direct_root_count(), 0);
}

#[test]
fn foreign_last_owner_drop_revokes_and_origin_session_prunes_its_root() {
    let first = crate::context::RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    let second = crate::context::RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    let token = {
        let _active = first.enter();
        retain(Value::Num(19.0), "fsurf").unwrap()
    };
    let shared_live = token.value.0.live.clone();
    let copy = token.clone();
    assert_eq!(first.plot_callback_root_count(), 1);
    {
        let _active = second.enter();
        drop(token);
    }
    {
        let _active = first.enter();
        assert_eq!(resolve(&copy, "get").unwrap(), Value::Num(19.0));
    }
    {
        let _active = second.enter();
        drop(copy);
    }
    assert!(!shared_live.load(Ordering::Acquire));
    assert_eq!(first.plot_callback_root_count(), 0);
}

#[test]
fn foreign_thread_direct_last_drop_only_revokes_origin_tls_root() {
    let token = retain(Value::Num(23.0), "fsurf").unwrap();
    let shared_live = token.value.0.live.clone();
    assert_eq!(direct_root_count(), 1);
    std::thread::spawn(move || drop(token))
        .join()
        .expect("foreign last drop");
    assert!(!shared_live.load(Ordering::Acquire));
    assert_eq!(direct_root_count(), 0);
}

#[test]
fn exhausted_slot_space_is_a_typed_error_without_consuming_identity() {
    let counter = AtomicU64::new(u64::MAX);
    let error = reserve_slot(&counter, "fsurf").expect_err("no wrapping callback slot");
    assert!(error.message().contains("identity space exhausted"));
    assert_eq!(counter.load(Ordering::Relaxed), u64::MAX);
}
