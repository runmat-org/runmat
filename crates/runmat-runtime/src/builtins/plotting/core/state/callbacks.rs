//! Retained graphics values and GC roots belong to their issuing session.
//! A graphics object keeps only an opaque, non-reusable slot and owner identity.

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;

use runmat_thread_local::runmat_thread_local;
use runmat_value::Value;

use crate::context::RuntimeContextLocalId;
use crate::BuiltinResult;

use super::super::plotting_error;

static NEXT_SLOT: AtomicU64 = AtomicU64::new(1);

runmat_thread_local! {
    // The explicit direct-call owner supports the legacy Rust API when no
    // RuntimeContext is active. Figure teardown removes these roots.
    static DIRECT_VALUES: RefCell<HashMap<u64, GraphicsValueRoot>> = RefCell::new(HashMap::new());
}

#[derive(Debug)]
pub(crate) struct GraphicsValueRoot {
    pub(crate) value: Value,
    pub(crate) live: Arc<AtomicBool>,
    _roots: crate::execution::RootedValueLease,
    // No role is published merely because its property value was stored.
    pub(crate) behavior_authority: Option<std::rc::Rc<crate::context::BackgroundCallbackAuthority>>,
}

impl Drop for GraphicsValueRoot {
    fn drop(&mut self) {
        self.live.store(false, Ordering::Release);
    }
}

#[path = "callbacks/behavior.rs"]
mod behavior;
pub(super) use behavior::{retain_behavior, retain_behavior_in_context};

#[derive(Clone, Debug)]
pub struct PlotCallableToken {
    value: GraphicsValueToken,
}

/// A rooted value reference with no callback behavior interface.
#[derive(Clone, Debug)]
pub(super) struct GraphicsValueToken(Arc<GraphicsValueLease>);

struct GraphicsValueLease {
    slot: u64,
    owner: GraphicsValueOwner,
    origin_thread: std::thread::ThreadId,
    live: Arc<AtomicBool>,
}

impl std::fmt::Debug for GraphicsValueLease {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GraphicsValueLease")
            .field("slot", &self.slot)
            .field("owner", &self.owner)
            .finish_non_exhaustive()
    }
}

impl Drop for GraphicsValueLease {
    fn drop(&mut self) {
        // Copied tokens share this lease. Only the last owner retires the value.
        self.live.store(false, Ordering::Release);
        if self.owner == GraphicsValueOwner::DirectCall
            && std::thread::current().id() == self.origin_thread
        {
            // A finalizer may already be borrowing this TLS map. In that
            // case the revoked entry is pruned at the next owner-lane access
            // or with the thread-local map at thread teardown.
            let _ = DIRECT_VALUES.try_with(|values| {
                if let Ok(mut values) = values.try_borrow_mut() {
                    let retired = values.remove(&self.slot);
                    drop(values);
                    drop(retired);
                }
            });
        }
        // Session roots are never touched from an ambient context in Drop.
        // The originating context prunes revoked slots on access and owns
        // their deterministic final retirement at context teardown.
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum GraphicsValueOwner {
    Session(RuntimeContextLocalId),
    DirectCall,
}

/// An exact owner-lane mutation retires revoked session roots before it
/// returns, after later-declared registry guards and displaced tokens drop.
/// Contextless/foreign-thread token Drop still only revokes the opaque slot.
#[must_use]
pub(crate) struct GraphicsValueRetirementGuard<'a> {
    runtime: Option<&'a crate::context::RuntimeContext>,
    armed: bool,
}

pub(crate) fn retire_revoked_values_on_exit(
    runtime: Option<&crate::context::RuntimeContext>,
) -> GraphicsValueRetirementGuard<'_> {
    GraphicsValueRetirementGuard {
        runtime,
        armed: false,
    }
}

impl GraphicsValueRetirementGuard<'_> {
    pub(crate) fn arm(&mut self) {
        self.armed = true;
    }
    pub(crate) fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for GraphicsValueRetirementGuard<'_> {
    fn drop(&mut self) {
        if let Some(runtime) = self.runtime.filter(|_| self.armed) {
            runtime.prune_revoked_graphics_values();
        }
    }
}

fn reserve_slot(counter: &AtomicU64, builtin: &'static str) -> BuiltinResult<u64> {
    counter
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |slot| {
            slot.checked_add(1)
        })
        .map_err(|_| {
            plotting_error(
                builtin,
                format!("{builtin}: graphics value identity space exhausted"),
            )
        })
}

pub(crate) fn take_revoked(values: &mut HashMap<u64, GraphicsValueRoot>) -> Vec<GraphicsValueRoot> {
    values
        .extract_if(|_, root| !root.live.load(Ordering::Acquire))
        .map(|(_, root)| root)
        .collect()
}

pub fn retain(value: Value, builtin: &'static str) -> BuiltinResult<PlotCallableToken> {
    retain_in_context(crate::context::legacy::active().as_ref(), value, builtin)
}

/// Canonical chart ingress supplies the actual session; no ambient owner is
/// substituted when a direct embedding call deliberately supplies none.
pub(crate) fn retain_in_context(
    runtime: Option<&crate::context::RuntimeContext>,
    value: Value,
    builtin: &'static str,
) -> BuiltinResult<PlotCallableToken> {
    retain_value_in_context(runtime, value, builtin).map(|value| PlotCallableToken { value })
}

pub(super) fn retain_value_in_context(
    runtime: Option<&crate::context::RuntimeContext>,
    value: Value,
    builtin: &'static str,
) -> BuiltinResult<GraphicsValueToken> {
    retain_root_in_context(runtime, value, None, builtin)
}

fn retain_root_in_context(
    runtime: Option<&crate::context::RuntimeContext>,
    value: Value,
    authority: Option<crate::context::BackgroundCallbackAuthority>,
    builtin: &'static str,
) -> BuiltinResult<GraphicsValueToken> {
    let slot = reserve_slot(&NEXT_SLOT, builtin)?;
    let live = Arc::new(AtomicBool::new(true));
    let roots = crate::execution::RootedValueLease::for_traced(&value)
        .map_err(crate::execution::ExecutionServiceError::into_runtime_error)?;
    let root = GraphicsValueRoot {
        value,
        live: Arc::clone(&live),
        _roots: roots,
        behavior_authority: authority.map(std::rc::Rc::new),
    };
    let owner = if let Some(runtime) = runtime {
        runtime.retain_graphics_value(slot, root);
        GraphicsValueOwner::Session(runtime.local_identity())
    } else {
        DIRECT_VALUES.with(|values| {
            let (retired, replaced) = {
                let mut values = values.borrow_mut();
                let retired = take_revoked(&mut values);
                let replaced = values.insert(slot, root);
                (retired, replaced)
            };
            drop(replaced);
            drop(retired);
        });
        GraphicsValueOwner::DirectCall
    };
    Ok(GraphicsValueToken(Arc::new(GraphicsValueLease {
        slot,
        owner,
        origin_thread: std::thread::current().id(),
        live,
    })))
}

impl GraphicsValueToken {
    pub(super) fn is_live(&self) -> bool {
        self.0.live.load(Ordering::Acquire)
    }

    pub(super) fn is_visible_to(&self, runtime: Option<&crate::context::RuntimeContext>) -> bool {
        match (self.0.owner, runtime) {
            (GraphicsValueOwner::Session(_), Some(runtime)) => self.belongs_to(runtime),
            (GraphicsValueOwner::DirectCall, None) => {
                self.is_live() && std::thread::current().id() == self.0.origin_thread
            }
            _ => false,
        }
    }

    fn belongs_to(&self, runtime: &crate::context::RuntimeContext) -> bool {
        self.0.owner == GraphicsValueOwner::Session(runtime.local_identity()) && self.is_live()
    }

    pub(super) fn resolve_in_context(
        &self,
        runtime: Option<&crate::context::RuntimeContext>,
    ) -> Option<Value> {
        match (self.0.owner, runtime) {
            (GraphicsValueOwner::Session(_), Some(runtime)) if self.belongs_to(runtime) => {
                runtime.graphics_value(self.0.slot)
            }
            (GraphicsValueOwner::DirectCall, None)
                if std::thread::current().id() == self.0.origin_thread =>
            {
                DIRECT_VALUES.with(|values| {
                    let (retired, value) = {
                        let mut values = values.borrow_mut();
                        let retired = take_revoked(&mut values);
                        let value = values.get(&self.0.slot).map(|root| root.value.clone());
                        (retired, value)
                    };
                    drop(retired);
                    value
                })
            }
            _ => None,
        }
    }

    /// Project a captured set under one original value-owner borrow. Each
    /// caller holds the tokens until the result is formed, so overwrite or
    /// close cannot remove a subset while the snapshot is being resolved.
    pub(super) fn resolve_named_snapshot(
        entries: &[(Arc<str>, Self)],
        runtime: Option<&crate::context::RuntimeContext>,
    ) -> Option<runmat_value::StructValue> {
        let resolve = |roots: &HashMap<u64, GraphicsValueRoot>| {
            let mut builder =
                runmat_value::UnboundedStructValueBuilder::with_capacity(entries.len());
            for (key, token) in entries {
                if !token.is_visible_to(runtime) {
                    return None;
                }
                let root = roots.get(&token.0.slot)?;
                builder.insert(key.as_ref(), root.value.clone());
            }
            Some(builder.finish())
        };
        match runtime {
            Some(runtime) => {
                let snapshot = resolve(&runtime.state().graphics_values.borrow());
                // A finalizer can reenter either owner, so retire only after
                // every field has been captured and the owner borrow is gone.
                runtime.prune_revoked_graphics_values();
                snapshot
            }
            None => DIRECT_VALUES.with(|values| {
                let snapshot = resolve(&values.borrow());
                let retired = take_revoked(&mut values.borrow_mut());
                drop(retired);
                snapshot
            }),
        }
    }
}

pub fn resolve(token: &PlotCallableToken, builtin: &'static str) -> BuiltinResult<Value> {
    token
        .value
        .resolve_in_context(crate::context::legacy::active().as_ref())
        .ok_or_else(|| {
            plotting_error(
                builtin,
                format!("{builtin}: function callback belongs to another or ended session"),
            )
        })
}

#[cfg(test)]
pub fn direct_root_count() -> usize {
    DIRECT_VALUES.with(|values| {
        let (retired, count) = {
            let mut values = values.borrow_mut();
            let retired = take_revoked(&mut values);
            (retired, values.len())
        };
        drop(retired);
        count
    })
}

#[cfg(test)]
mod tests {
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
            crate::builtins::common::test_support::builtin_arguments(vec![Value::String(
                "all".into(),
            )]),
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
        let token =
            retain_value_in_context(Some(&runtime), reentrant_value(), "setappdata").unwrap();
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
        let shared_live = Arc::clone(&token.value.0.live);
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
        let shared_live = Arc::clone(&token.value.0.live);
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
}
