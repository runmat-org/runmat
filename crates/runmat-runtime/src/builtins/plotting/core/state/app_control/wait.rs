//! Observe the original app-control entry across committed scene successors.

use super::super::receiver_wait::FigureWaitOutcome;
use super::*;
use crate::execution::await_cancellable_with_token;
use futures::future::poll_fn;
use futures::task::AtomicWaker;
use runmat_execution::cancellation::CancellationToken;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, Weak};
use std::task::Poll;

const NAME: &str = "waitfor";

#[derive(Clone, Copy)]
enum Property {
    Value,
    Visible,
    Enable,
}

impl Property {
    fn parse(value: &Value) -> BuiltinResult<Self> {
        let name = language::text(value, 32, NAME)?;
        if name.eq_ignore_ascii_case("Value") {
            Ok(Self::Value)
        } else if name.eq_ignore_ascii_case("Visible") {
            Ok(Self::Visible)
        } else if name.eq_ignore_ascii_case("Enable") {
            Ok(Self::Enable)
        } else {
            Err(failure(NAME, "this control property is not observable"))
        }
    }

    fn read(self, frame: &AppControlFrame) -> Option<bool> {
        match (self, frame.kind) {
            (Self::Value, kind) => kind.value(),
            (Self::Visible, kind) if kind != AppControlKind::Tab => Some(frame.visible),
            (Self::Enable, kind) if kind.is_pressable() || kind == AppControlKind::Label => {
                Some(frame.enabled)
            }
            _ => None,
        }
    }
}

struct Watch {
    condition: Option<(Property, Option<bool>)>,
    terminal: AtomicU8,
    waker: AtomicWaker,
}

impl Watch {
    const PENDING: u8 = 0;
    const MATCHED: u8 = 1;
    const RETIRED: u8 = 2;

    fn latch(&self, terminal: u8) -> bool {
        self.terminal
            .compare_exchange(
                Self::PENDING,
                terminal,
                Ordering::Release,
                Ordering::Relaxed,
            )
            .is_ok()
    }

    fn matches(&self, before: &AppControlFrame, after: &AppControlFrame) -> bool {
        let Some((property, expected)) = self.condition else {
            return false;
        };
        let (Some(old), Some(new)) = (property.read(before), property.read(after)) else {
            return false;
        };
        old != new && expected.is_none_or(|expected| expected == new)
    }
}

pub(super) struct ControlWakeups(Vec<Arc<Watch>>);

impl ControlWakeups {
    pub(super) fn wake(self) {
        for watch in self.0 {
            watch.waker.wake();
        }
    }
}

/// This list belongs to the actual control, not a Figure/slot identifier.
/// Only the active waiter owns its subscription. A later wait or write
/// discards dead entries without retaining the disposed future or its roots.
#[derive(Default)]
pub(super) struct ControlWaiters(Vec<Weak<Watch>>);

impl ControlWaiters {
    pub(super) fn latch_commit(
        &mut self,
        before: &AppControlFrame,
        after: &AppControlFrame,
    ) -> ControlWakeups {
        let mut ready = Vec::new();
        self.0.retain(|waiter| {
            let Some(watch) = waiter.upgrade() else {
                return false;
            };
            if watch.matches(before, after) && watch.latch(Watch::MATCHED) {
                ready.push(watch);
                return false;
            }
            true
        });
        ControlWakeups(ready)
    }

    pub(super) fn has_waiters(&self) -> bool {
        !self.0.is_empty()
    }
}

impl Drop for ControlWaiters {
    fn drop(&mut self) {
        // Registry mutations retire removed entries after unlocking.
        for watch in self.0.drain(..).filter_map(|watch| watch.upgrade()) {
            if watch.latch(Watch::RETIRED) {
                watch.waker.wake();
            }
        }
    }
}

/// Root the exact original language handle while the selected host verifies
/// its parent presentation and drives this invocation. This request is not a
/// grant to enact callbacks on the app's numeric Figure or slot.
#[doc(hidden)]
pub struct AppControlWaitRequest {
    runtime: RuntimeContextLocalId,
    generation: CancellationToken,
    selection: GraphicsPropertySelection,
    condition: Option<(Property, Option<bool>)>,
    arguments: crate::call::BuiltinArguments,
}

enum Observation {
    Settled(FigureWaitOutcome),
    Pending(Arc<Watch>),
}

fn issued_control_retired(runtime: &RuntimeContext, value: &Value) -> bool {
    let Value::HandleObject(handle) = value else {
        return false;
    };
    runmat_gc::gc_with_value(&handle.target, |target| {
        let Value::Object(object) = target else {
            return false;
        };
        object.class_name() == handle.class_name.as_identity()
            && object.graphics_receiver().is_some_and(|receiver| {
                matches!(receiver.kind(), GraphicsReceiverKind::AppControl { .. })
                    && runtime.app_control_receivers().is_retired(receiver)
            })
    })
    .unwrap_or(false)
}

impl AppControlWaitRequest {
    pub(crate) fn prepare(
        runtime: &RuntimeContext,
        arguments: crate::call::BuiltinArguments,
    ) -> BuiltinResult<Option<Self>> {
        if !(1..=3).contains(&arguments.len()) {
            return Err(failure(
                NAME,
                "expected a control and optional property and value",
            ));
        }
        let work = CoordinateWork::admit(Some(runtime), NAME)?;
        if issued_control_retired(runtime, &arguments[0]) {
            work.check()?;
            return Ok(None);
        }
        let generation = runtime.cancellation();
        let selection =
            crate::builtins::plotting::properties::select_graphics_property(&arguments[0], NAME)?
                .filter(|selected| {
                    matches!(
                        selected.receiver().kind(),
                        GraphicsReceiverKind::AppControl { .. }
                    )
                })
                .ok_or_else(|| failure(NAME, "requires an exact live app control"))?;
        let condition = arguments
            .get(1)
            .map(|property| {
                Ok::<_, RuntimeError>((
                    Property::parse(property)?,
                    arguments
                        .get(2)
                        .map(|value| language::on_off(value, NAME))
                        .transpose()?,
                ))
            })
            .transpose()?;
        {
            let guard = registry();
            let state = selection
                .validate(&guard)
                .map_err(|source| map_figure_error(NAME, source))?;
            owned_slot(runtime, &selection, state, NAME)?;
            work.check()?;
        }
        Ok(Some(Self {
            runtime: runtime.local_identity(),
            generation,
            selection,
            condition,
            arguments,
        }))
    }

    #[cfg(any(
        all(feature = "gui", not(target_arch = "wasm32")),
        all(feature = "plot-web", target_arch = "wasm32")
    ))]
    pub(crate) fn parent_scene(&self) -> (&GraphicsReceiverRef, &GraphicsSceneLease) {
        (
            self.selection.figure_receiver(),
            self.selection.scene_lease(),
        )
    }

    #[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
    pub(crate) fn generation(&self) -> &CancellationToken {
        &self.generation
    }

    pub(crate) fn check(&self, runtime: &RuntimeContext) -> BuiltinResult<()> {
        if self.runtime != runtime.local_identity()
            || !self.generation.same_generation(&runtime.cancellation())
        {
            return Err(failure(
                NAME,
                "the original app wait invocation is no longer selected",
            ));
        }
        if self.generation.is_cancelled() {
            return Err(crate::execution::ExecutionServiceError::Cancelled
                .into_runtime_error_in_context(Some(runtime)));
        }
        Ok(())
    }

    fn subscribe(
        &self,
        runtime: &RuntimeContext,
        work: &CoordinateWork<'_>,
    ) -> BuiltinResult<Observation> {
        let selection = &self.selection;
        let condition = self.condition;
        let watch = {
            let mut guard = registry();
            let state = match selection.validate(&guard) {
                Ok(state) => state,
                Err(_)
                    if runtime
                        .app_control_receivers()
                        .is_retired(selection.receiver()) =>
                {
                    work.check()?;
                    return Ok(Observation::Settled(FigureWaitOutcome::Retired));
                }
                Err(source) => return Err(map_figure_error(NAME, source)),
            };
            let slot = owned_slot(runtime, selection, state, NAME)?;
            work.check()?;
            if let Some((property, expected)) = condition {
                let control = HierarchyControl::at(state, runtime.local_identity(), slot, NAME)?;
                let current = property.read(control.frame).ok_or_else(|| {
                    failure(NAME, "this control does not have the selected property")
                })?;
                if expected == Some(current) {
                    return Ok(Observation::Settled(FigureWaitOutcome::PropertySatisfied));
                }
            }
            let entry = guard
                .figures
                .get_mut(&selection.figure_handle())
                .expect("selected figure under registry guard")
                .app_controls
                .get_mut(&slot)
                .expect("selected control under registry guard");
            let watch = Arc::new(Watch {
                condition,
                terminal: AtomicU8::new(Watch::PENDING),
                waker: AtomicWaker::new(),
            });
            entry
                .waiters
                .0
                .retain(|watcher| watcher.strong_count() != 0);
            entry.waiters.0.push(Arc::downgrade(&watch));
            watch
        };
        Ok(Observation::Pending(watch))
    }

    #[cfg(any(test, all(feature = "gui", not(target_arch = "wasm32"))))]
    pub(crate) async fn observe(
        self,
        runtime: &RuntimeContext,
    ) -> BuiltinResult<FigureWaitOutcome> {
        self.check(runtime)?;
        let work = CoordinateWork::admit(Some(runtime), NAME)?;
        let observation = self.subscribe(runtime, &work)?;
        self.observe_prepared(runtime, work, observation).await
    }

    #[cfg(all(feature = "plot-web", target_arch = "wasm32"))]
    pub(crate) fn prepare_browser(
        self,
        runtime: &RuntimeContext,
    ) -> BuiltinResult<(
        impl std::future::Future<Output = BuiltinResult<FigureWaitOutcome>> + '_,
        Box<dyn Fn() -> bool>,
    )> {
        self.check(runtime)?;
        let work = CoordinateWork::admit(Some(runtime), NAME)?;
        let observation = self.subscribe(runtime, &work)?;
        let complete: Box<dyn Fn() -> bool> = match &observation {
            Observation::Settled(_) => Box::new(|| true),
            Observation::Pending(watch) => {
                let watch = watch.clone();
                Box::new(move || watch.terminal.load(Ordering::Acquire) != Watch::PENDING)
            }
        };
        Ok((self.observe_prepared(runtime, work, observation), complete))
    }

    async fn observe_prepared(
        self,
        runtime: &RuntimeContext,
        work: CoordinateWork<'_>,
        observation: Observation,
    ) -> BuiltinResult<FigureWaitOutcome> {
        self.check(runtime)?;
        let watch = match observation {
            Observation::Settled(outcome) => return Ok(outcome),
            Observation::Pending(watch) => watch,
        };
        let Self {
            arguments,
            selection,
            generation,
            ..
        } = self;
        // Leave the registry and admission scene behind. Only the control entry
        // can publish a result; normal scene successors do not cancel this wait.
        drop(selection);
        let outcome = await_cancellable_with_token(
            &generation,
            poll_fn(|cx| {
                watch.waker.register(cx.waker());
                match watch.terminal.load(Ordering::Acquire) {
                    Watch::MATCHED => Poll::Ready(FigureWaitOutcome::PropertySatisfied),
                    Watch::RETIRED => Poll::Ready(FigureWaitOutcome::Retired),
                    _ => Poll::Pending,
                }
            }),
        )
        .await
        .map_err(|error| error.into_runtime_error_in_context(Some(runtime)))?;
        work.check()?;
        drop(arguments);
        Ok(outcome)
    }
}
