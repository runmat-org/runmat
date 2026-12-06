//! Wait on a selected Figure without retaining a registry lock across a poll.

use super::{
    graphics_receiver_valid, observer_registry, registry, FigureHandle, FigureObserverRegistry,
    FigureState, FIGURE_OBSERVERS,
};
use crate::context::RuntimeContext;
use crate::execution::{await_cancellable_with_token, ExecutionServiceError};
use crate::BuiltinResult;
use futures::future::poll_fn;
use futures::task::AtomicWaker;
use runmat_value::{GraphicsReceiverKind, GraphicsReceiverRef};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::task::Poll;

/// Typed conditions for the exact selected Figure. `None` waits for a change;
/// `Some` waits for equality with an admitted, canonical property value.
#[doc(hidden)]
pub enum FigureWaitCondition {
    Close,
    Name(Option<String>),
    Tag(Option<String>),
    NumberTitle(Option<bool>),
    Visible(Option<bool>),
    Position(Option<[f64; 4]>),
}

/// Reports whether a prepared Figure wait has already completed.
#[cfg(runmat_surface_host)]
pub(crate) type FigureWaitCompleted = Box<dyn Fn() -> bool>;

/// The result a Figure wait resolves to.
#[cfg(runmat_surface_host)]
pub(crate) type FigureWaitResult = BuiltinResult<FigureWaitOutcome>;

/// Keep retirement distinct from a satisfied property for the language caller.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FigureWaitOutcome {
    Retired,
    PropertySatisfied,
}

pub(super) struct FigureWaitState {
    receiver: GraphicsReceiverRef,
    condition: FigureWaitCondition,
    matched: AtomicBool,
    pub(super) waker: AtomicWaker,
}

impl FigureWaitCondition {
    fn initially_matches(&self, state: &FigureState) -> bool {
        match self {
            Self::Name(Some(value)) => {
                value.as_str() == state.figure.name.as_deref().unwrap_or_default()
            }
            Self::Tag(Some(value)) => value == &state.tag,
            Self::NumberTitle(Some(value)) => *value == state.figure.number_title,
            Self::Visible(Some(value)) => *value == state.figure.visible,
            Self::Position(Some(value)) => *value == state.position_for_property(),
            _ => false,
        }
    }

    fn matches_commit(&self, before: &FigurePropertyWaitSnapshot, state: &FigureState) -> bool {
        let changed = match self {
            Self::Name(_) => before.name != state.figure.name.as_deref().unwrap_or_default(),
            Self::Tag(_) => before.tag != state.tag,
            Self::NumberTitle(_) => before.number_title != state.figure.number_title,
            Self::Visible(_) => before.visible != state.figure.visible,
            Self::Position(_) => before.position != state.position_for_property(),
            Self::Close => return false,
        };
        changed
            && (matches!(
                self,
                Self::Name(None)
                    | Self::Tag(None)
                    | Self::NumberTitle(None)
                    | Self::Visible(None)
                    | Self::Position(None)
            ) || self.initially_matches(state))
    }
}

pub(super) struct FigurePropertyWaitSnapshot {
    name: String,
    tag: String,
    number_title: bool,
    visible: bool,
    position: [f64; 4],
}

impl FigurePropertyWaitSnapshot {
    /// Capture only when a property waiter needs a before/after comparison.
    /// Call under the Figure registry so no watcher can register mid-write.
    pub(super) fn capture(handle: FigureHandle, state: &FigureState) -> Option<Self> {
        let receiver = state.figure_receiver.as_ref()?;
        let observers = FIGURE_OBSERVERS.get()?;
        let watching = observers
            .observers
            .lock()
            .expect("figure observers poisoned")
            .waiters
            .iter()
            .filter(|(selected, _)| *selected == handle)
            .filter_map(|(_, waiter)| waiter.upgrade())
            .any(|waiter| {
                waiter.receiver.shares_lease(receiver)
                    && !matches!(waiter.condition, FigureWaitCondition::Close)
                    && !waiter.matched.load(Ordering::Relaxed)
            });
        watching.then(|| Self {
            name: state.figure.name.as_deref().unwrap_or_default().to_owned(),
            tag: state.tag.clone(),
            number_title: state.figure.number_title,
            visible: state.figure.visible,
            position: state.position_for_property(),
        })
    }
}

/// Called under the Figure registry guard to latch the transition in mutation
/// order. Wake the returned futures only after releasing that guard.
pub(super) fn latch_figure_property_commit(
    handle: FigureHandle,
    state: &FigureState,
    before: Option<FigurePropertyWaitSnapshot>,
) -> Vec<Arc<FigureWaitState>> {
    let (Some(before), Some(observers), Some(receiver)) =
        (before, FIGURE_OBSERVERS.get(), &state.figure_receiver)
    else {
        return Vec::new();
    };
    observers
        .observers
        .lock()
        .expect("figure observers poisoned")
        .waiters
        .iter()
        .filter(|(selected, _)| *selected == handle)
        .filter_map(|(_, waiter)| waiter.upgrade())
        .filter(|waiter| {
            waiter.receiver.shares_lease(receiver)
                && waiter.condition.matches_commit(&before, state)
                && !waiter.matched.swap(true, Ordering::Release)
        })
        .collect()
}

pub(super) fn wake_figure_property_waiters(waiters: Vec<Arc<FigureWaitState>>) {
    for waiter in waiters {
        waiter.waker.wake();
    }
}

/// Keep the registration scoped to one future, including cancellation or drop.
struct FigureWaitSubscription {
    registry: &'static FigureObserverRegistry,
    waiter: Arc<FigureWaitState>,
}

impl FigureWaitSubscription {
    fn new(
        handle: FigureHandle,
        receiver: GraphicsReceiverRef,
        condition: FigureWaitCondition,
    ) -> Self {
        let registry = observer_registry();
        let waiter = Arc::new(FigureWaitState {
            receiver,
            condition,
            matched: AtomicBool::new(false),
            waker: AtomicWaker::new(),
        });
        registry
            .observers
            .lock()
            .expect("figure observers poisoned")
            .waiters
            .push((handle, Arc::downgrade(&waiter)));
        Self { registry, waiter }
    }
}

impl Drop for FigureWaitSubscription {
    fn drop(&mut self) {
        let exact = Arc::downgrade(&self.waiter);
        self.registry
            .observers
            .lock()
            .expect("figure observers poisoned")
            .waiters
            .retain(|(_, waiter)| !waiter.ptr_eq(&exact));
    }
}

/// The host admits this exact Figure and binds a private invocation token
/// before entering the wait. The process-wide registry cannot grant access.
#[cfg(any(test, all(feature = "gui", not(target_arch = "wasm32"))))]
pub(crate) async fn wait_for_captured_figure(
    runtime: &RuntimeContext,
    receiver: GraphicsReceiverRef,
    condition: FigureWaitCondition,
) -> BuiltinResult<FigureWaitOutcome> {
    prepare_figure_wait(runtime, receiver, condition)?.await
}

/// Register synchronously with the exact admitted receiver. A Figure close
/// before the caller's first poll is still a committed retirement.
#[cfg(any(test, all(feature = "gui", not(target_arch = "wasm32"))))]
pub(crate) fn prepare_figure_wait(
    runtime: &RuntimeContext,
    receiver: GraphicsReceiverRef,
    condition: FigureWaitCondition,
) -> BuiltinResult<impl std::future::Future<Output = BuiltinResult<FigureWaitOutcome>> + '_> {
    let subscription = subscribe_figure(runtime, &receiver, condition)?;
    Ok(observe_figure(runtime, receiver, subscription))
}

#[cfg(runmat_surface_host)]
pub(crate) fn prepare_browser_figure_wait(
    runtime: &RuntimeContext,
    receiver: GraphicsReceiverRef,
    condition: FigureWaitCondition,
) -> BuiltinResult<(
    impl std::future::Future<Output = FigureWaitResult> + '_,
    FigureWaitCompleted,
)> {
    let subscription = subscribe_figure(runtime, &receiver, condition)?;
    let watch = subscription.as_ref().map(|entry| Arc::clone(&entry.waiter));
    let observed = receiver.clone();
    let complete = move || {
        watch
            .as_ref()
            .is_none_or(|watch| watch.matched.load(Ordering::Acquire))
            || super::figure_receiver_retired(&observed)
    };
    Ok((
        observe_figure(runtime, receiver, subscription),
        Box::new(complete),
    ))
}

fn subscribe_figure(
    runtime: &RuntimeContext,
    receiver: &GraphicsReceiverRef,
    condition: FigureWaitCondition,
) -> BuiltinResult<Option<FigureWaitSubscription>> {
    if runtime.is_cancelled() {
        return Err(ExecutionServiceError::Cancelled.into_runtime_error_in_context(Some(runtime)));
    }
    let GraphicsReceiverKind::Figure { figure } = receiver.kind() else {
        return Err(invalid_figure());
    };
    let handle = FigureHandle::from(figure);
    let subscription = {
        // Test the current property and install the watcher in one registry
        // transaction so the first subsequent committed transition is visible.
        let reg = registry();
        let state = reg
            .figures
            .get(&handle)
            .filter(|state| {
                state
                    .figure_receiver
                    .as_ref()
                    .is_some_and(|current| current.shares_lease(receiver))
            })
            .ok_or_else(invalid_figure)?;
        (!condition.initially_matches(state))
            .then(|| FigureWaitSubscription::new(handle, receiver.clone(), condition))
    };
    Ok(subscription)
}

async fn observe_figure(
    runtime: &RuntimeContext,
    receiver: GraphicsReceiverRef,
    subscription: Option<FigureWaitSubscription>,
) -> BuiltinResult<FigureWaitOutcome> {
    let Some(subscription) = subscription else {
        return Ok(FigureWaitOutcome::PropertySatisfied);
    };
    let original = runtime.cancellation();
    let outcome = await_cancellable_with_token(
        &original,
        poll_fn(|context| {
            let waiter = &subscription.waiter;
            waiter.waker.register(context.waker());
            let live = graphics_receiver_valid(&receiver);
            if waiter.matched.load(Ordering::Acquire) {
                Poll::Ready(FigureWaitOutcome::PropertySatisfied)
            } else if !live {
                Poll::Ready(FigureWaitOutcome::Retired)
            } else {
                Poll::Pending
            }
        }),
    )
    .await
    .map_err(|error| error.into_runtime_error_in_context(Some(runtime)))?;
    if !original.same_generation(&runtime.cancellation()) {
        return Err(ExecutionServiceError::Cancelled.into_runtime_error_in_context(Some(runtime)));
    }
    Ok(outcome)
}

fn invalid_figure() -> crate::RuntimeError {
    crate::build_runtime_error("waitfor: expected the exact live Figure receiver")
        .with_builtin("waitfor")
        .with_identifier("RunMat:waitfor:SelectedFigureRequired")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}

/// Observe one admitted Axes/UIAxes through its parent window. A committed
/// edit to the parent scene does not replace the Axes lifetime.
#[cfg(any(
    all(feature = "gui", not(target_arch = "wasm32")),
    runmat_surface_host
))]
#[doc(hidden)]
pub struct AxesWaitRequest {
    runtime: crate::context::RuntimeContextLocalId,
    generation: runmat_execution::CancellationToken,
    selection: super::GraphicsPropertySelection,
    condition:
        Option<crate::builtins::plotting::properties::axes_wait_condition::AxesWaitCondition>,
    arguments: crate::call::BuiltinArguments,
}

#[cfg(any(
    all(feature = "gui", not(target_arch = "wasm32")),
    runmat_surface_host
))]
enum AxesObservation {
    Settled(FigureWaitOutcome),
    Pending {
        retirement: runmat_execution::CancellationToken,
        property: Option<Arc<super::axes_wait_property::Watch>>,
    },
}

#[cfg(any(
    all(feature = "gui", not(target_arch = "wasm32")),
    runmat_surface_host
))]
impl AxesWaitRequest {
    pub(crate) fn prepare(
        runtime: &RuntimeContext,
        selection: super::GraphicsPropertySelection,
        arguments: crate::call::BuiltinArguments,
        condition: Option<
            crate::builtins::plotting::properties::axes_wait_condition::AxesWaitCondition,
        >,
    ) -> BuiltinResult<Self> {
        let request = Self {
            runtime: runtime.local_identity(),
            generation: runtime.cancellation(),
            selection,
            condition,
            arguments,
        };
        request.check(runtime)?;
        request.entry(&registry(), runtime)?;
        Ok(request)
    }

    pub(crate) fn parent_scene(&self) -> (&GraphicsReceiverRef, &runmat_value::GraphicsSceneLease) {
        (
            self.selection.figure_receiver(),
            self.selection.scene_lease(),
        )
    }

    #[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
    pub(crate) fn generation(&self) -> &runmat_execution::CancellationToken {
        &self.generation
    }

    pub(crate) fn check(&self, runtime: &RuntimeContext) -> BuiltinResult<()> {
        if self.generation.is_cancelled()
            || !self.generation.same_generation(&runtime.cancellation())
        {
            return Err(
                ExecutionServiceError::Cancelled.into_runtime_error_in_context(Some(runtime))
            );
        }
        if runtime.execution_assignment().is_some() || self.runtime != runtime.local_identity() {
            return Err(invalid_axes(
                "the original Axes wait invocation is no longer selected",
            ));
        }
        crate::context::host_allocation::require_unbounded_workspace(
            Some(runtime),
            "waitfor",
            "waiting for an Axes requires an unbounded workspace",
        )
    }

    fn entry(
        &self,
        registry: &super::PlotRegistry,
        runtime: &RuntimeContext,
    ) -> BuiltinResult<usize> {
        let GraphicsReceiverKind::Axes { index, .. } = self.selection.receiver().kind() else {
            return Err(invalid_axes("expected an exact Axes or UIAxes"));
        };
        let axes = self
            .selection
            .validate(registry)
            .ok()
            .and_then(|state| state.axes_receivers.get(&index))
            .filter(|entry| {
                entry
                    .value
                    .as_ref()
                    .is_none_or(|value| value.is_visible_to(Some(runtime)))
            });
        if axes.is_none() {
            return Err(invalid_axes(
                "the Axes no longer belongs to the selected Figure scene",
            ));
        }
        Ok(index)
    }

    fn subscribe(&mut self, runtime: &RuntimeContext) -> BuiltinResult<AxesObservation> {
        self.check(runtime)?;
        // The normalized equality target can own a complete label vector.
        // Transfer it into the observer instead of cloning under the lock.
        let condition = self.condition.take();
        let mut guard = registry();
        let index = match self.entry(&guard, runtime) {
            Ok(index) => index,
            Err(_) if super::axes_receiver_retired(self.selection.receiver()) => {
                return Ok(AxesObservation::Settled(FigureWaitOutcome::Retired));
            }
            Err(error) => return Err(error),
        };
        let state = guard
            .figures
            .get_mut(&self.selection.figure_handle())
            .expect("the selected Figure is still locked");
        let entry = state
            .axes_receivers
            .get_mut(&index)
            .expect("the selected Axes is still locked");
        let property = if let Some(condition) = condition {
            let (meta, layout) = super::axes_read_metadata(&state.figure, index)
                .ok_or_else(|| invalid_axes("the selected Axes metadata is unavailable"))?;
            let value = condition
                .read(&state.figure, index, meta, layout)
                .ok_or_else(|| condition.unavailable())?;
            let Some(watch) = entry.property_waiters.subscribe(condition, value) else {
                return Ok(AxesObservation::Settled(
                    FigureWaitOutcome::PropertySatisfied,
                ));
            };
            Some(watch)
        } else {
            None
        };
        Ok(AxesObservation::Pending {
            retirement: entry.retirement_token(),
            property,
        })
    }

    #[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
    pub(crate) async fn observe(
        mut self,
        runtime: &RuntimeContext,
    ) -> BuiltinResult<FigureWaitOutcome> {
        let observation = self.subscribe(runtime)?;
        self.observe_prepared(runtime, observation).await
    }

    #[cfg(runmat_surface_host)]
    pub(crate) fn prepare_browser(
        mut self,
        runtime: &RuntimeContext,
    ) -> BuiltinResult<(
        impl std::future::Future<Output = FigureWaitResult> + '_,
        FigureWaitCompleted,
    )> {
        let observation = self.subscribe(runtime)?;
        let complete: Box<dyn Fn() -> bool> = match &observation {
            AxesObservation::Settled(_) => Box::new(|| true),
            AxesObservation::Pending {
                retirement,
                property,
            } => {
                let (retirement, property) = (retirement.clone(), property.clone());
                Box::new(move || {
                    retirement.is_cancelled()
                        || property.as_ref().is_some_and(|watch| watch.settled())
                })
            }
        };
        Ok((self.observe_prepared(runtime, observation), complete))
    }

    async fn observe_prepared(
        self,
        runtime: &RuntimeContext,
        observation: AxesObservation,
    ) -> BuiltinResult<FigureWaitOutcome> {
        let (retirement, property) = match observation {
            AxesObservation::Settled(outcome) => return Ok(outcome),
            AxesObservation::Pending {
                retirement,
                property,
            } => (retirement, property),
        };
        let mut retired = std::pin::pin!(retirement.cancelled());
        let outcome = await_cancellable_with_token(
            &self.generation,
            poll_fn(|cx| {
                // A property that matched in an earlier commit remains visible
                // even if the original Axes was deleted before this poll.
                if let Some(watch) = &property {
                    if let Poll::Ready(result) = watch.poll(cx) {
                        return Poll::Ready(result.map(|()| FigureWaitOutcome::PropertySatisfied));
                    }
                }
                std::future::Future::poll(retired.as_mut(), cx)
                    .map(|_| Ok(FigureWaitOutcome::Retired))
            }),
        )
        .await
        .map_err(|error| error.into_runtime_error_in_context(Some(runtime)))?;
        self.check(runtime)?;
        // Original language receiver remains rooted until the wait completes.
        drop(self.arguments);
        outcome
    }
}

#[cfg(any(
    all(feature = "gui", not(target_arch = "wasm32")),
    runmat_surface_host
))]
pub(crate) fn invalid_axes(message: &'static str) -> crate::RuntimeError {
    crate::build_runtime_error(format!("waitfor: {message}"))
        .with_builtin("waitfor")
        .with_identifier("RunMat:waitfor:SelectedAxesRequired")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builtins::plotting::state::{
        clear_figure, close_figure, figure_graphics_receiver, new_figure_handle, reset_plot_state,
        select_figure, set_figure_name, set_figure_number_title, set_figure_position_for_property,
        set_figure_tag_for_property, set_figure_visible, PropertyMutationTarget,
    };
    use crate::builtins::plotting::tests::lock_plot_registry;
    use crate::execution::RuntimeExecutionService;
    use futures::task::{waker, ArcWake};
    use runmat_execution::cancellation::CancellationSource;
    use runmat_execution::CancellationReason;
    use std::future::Future;
    use std::rc::Rc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::task::Context;

    #[derive(Default)]
    struct Wakes(AtomicUsize);

    impl ArcWake for Wakes {
        fn wake_by_ref(arc_self: &Arc<Self>) {
            arc_self.0.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn wait_for_captured_figure_close(
        runtime: &RuntimeContext,
        receiver: GraphicsReceiverRef,
    ) -> impl Future<Output = BuiltinResult<FigureWaitOutcome>> + '_ {
        wait_for_captured_figure(runtime, receiver, FigureWaitCondition::Close)
    }

    #[test]
    fn figure_close_waits_for_the_original_lease_and_releases_its_wake() {
        let _registry = lock_plot_registry();
        reset_plot_state();
        let cancellation = CancellationSource::new();
        let runtime = RuntimeContext::with_cancellation(
            Rc::new(RuntimeExecutionService::new()),
            cancellation.token(),
        );
        let handle = new_figure_handle();
        let former = figure_graphics_receiver(handle).unwrap().unwrap();
        let wakes = Arc::new(Wakes::default());
        let waker = waker(wakes.clone());
        let mut cx = Context::from_waker(&waker);
        let forged = GraphicsReceiverRef::issued(former.kind(), former.generation());
        assert!(matches!(
            Box::pin(wait_for_captured_figure_close(&runtime, forged))
                .as_mut()
                .poll(&mut cx),
            Poll::Ready(Err(_))
        ));
        let mut wait = Box::pin(wait_for_captured_figure_close(&runtime, former.clone()));
        assert!(wait.as_mut().poll(&mut cx).is_pending());
        let other = new_figure_handle();
        close_figure(Some(other)).unwrap();
        assert_eq!(wakes.0.load(Ordering::Relaxed), 0);
        close_figure(Some(handle)).unwrap();
        assert!(wakes.0.load(Ordering::Relaxed) > 0);
        select_figure(handle);
        let successor = figure_graphics_receiver(handle).unwrap().unwrap();
        assert!(!former.shares_lease(&successor));
        assert!(matches!(
            wait.as_mut().poll(&mut cx),
            Poll::Ready(Ok(FigureWaitOutcome::Retired))
        ));
        assert!(graphics_receiver_valid(&successor));

        let mut prepared = Box::pin(
            prepare_figure_wait(&runtime, successor.clone(), FigureWaitCondition::Close).unwrap(),
        );
        close_figure(Some(handle)).unwrap();
        assert!(matches!(
            prepared.as_mut().poll(&mut cx),
            Poll::Ready(Ok(FigureWaitOutcome::Retired))
        ));
        select_figure(handle);
        let successor = figure_graphics_receiver(handle).unwrap().unwrap();

        let mut abandoned = Box::pin(wait_for_captured_figure_close(&runtime, successor.clone()));
        assert!(abandoned.as_mut().poll(&mut cx).is_pending());
        drop(abandoned);
        let previous = wakes.0.load(Ordering::Relaxed);
        reset_plot_state();
        assert_eq!(wakes.0.load(Ordering::Relaxed), previous);

        select_figure(handle);
        let receiver = figure_graphics_receiver(handle).unwrap().unwrap();
        let mut wait_reset = Box::pin(wait_for_captured_figure_close(&runtime, receiver));
        assert!(wait_reset.as_mut().poll(&mut cx).is_pending());
        reset_plot_state();
        assert!(wakes.0.load(Ordering::Relaxed) > previous);
        assert!(matches!(
            wait_reset.as_mut().poll(&mut cx),
            Poll::Ready(Ok(FigureWaitOutcome::Retired))
        ));

        select_figure(handle);
        let receiver = figure_graphics_receiver(handle).unwrap().unwrap();
        let invocation = runtime
            .clone()
            .with_cancellation_token(cancellation.token());
        let mut wait_cancel = Box::pin(wait_for_captured_figure_close(
            &invocation,
            receiver.clone(),
        ));
        assert!(wait_cancel.as_mut().poll(&mut cx).is_pending());
        let later = CancellationSource::new();
        let _scope = runtime.scoped_cancellation_token(later.token());
        assert!(cancellation.cancel(CancellationReason::User));
        assert!(matches!(
            wait_cancel.as_mut().poll(&mut cx),
            Poll::Ready(Err(_))
        ));
        assert!(graphics_receiver_valid(&receiver));
        close_figure(Some(handle)).unwrap();
    }

    #[test]
    fn figure_property_wait_latches_the_exact_committed_transition() {
        use FigureWaitCondition as Condition;
        use FigureWaitOutcome as Outcome;
        let _registry = lock_plot_registry();
        reset_plot_state();
        let cancellation = CancellationSource::new();
        let runtime = RuntimeContext::with_cancellation(
            Rc::new(RuntimeExecutionService::new()),
            cancellation.token(),
        );
        let handle = new_figure_handle();
        let receiver = figure_graphics_receiver(handle).unwrap().unwrap();
        let wait = |condition| {
            Box::pin(wait_for_captured_figure(
                &runtime,
                receiver.clone(),
                condition,
            ))
        };
        let wakes = Arc::new(Wakes::default());
        let waker = waker(wakes.clone());
        let mut cx = Context::from_waker(&waker);
        set_figure_name(handle, "before".into()).unwrap();
        set_figure_visible(handle, true).unwrap();
        assert!(matches!(
            wait(Condition::Name(Some("before".into())))
                .as_mut()
                .poll(&mut cx),
            Poll::Ready(Ok(Outcome::PropertySatisfied))
        ));
        let mut changed = wait(Condition::Name(None));
        let mut equal = wait(Condition::Name(Some("during".into())));
        let mut tag = wait(Condition::Tag(Some("tag".into())));
        let mut number_title = wait(Condition::NumberTitle(None));
        let mut visible = wait(Condition::Visible(Some(false)));
        assert!(changed.as_mut().poll(&mut cx).is_pending());
        assert!(equal.as_mut().poll(&mut cx).is_pending());
        assert!(tag.as_mut().poll(&mut cx).is_pending());
        assert!(number_title.as_mut().poll(&mut cx).is_pending());
        assert!(visible.as_mut().poll(&mut cx).is_pending());
        set_figure_name(handle, "before".into()).unwrap();
        let other = new_figure_handle();
        set_figure_name(other, "during".into()).unwrap();
        assert_eq!(wakes.0.load(Ordering::Relaxed), 0);

        // Both writes happen while the waiter is asleep. The first exact
        // transition must survive its reversal before the next poll.
        set_figure_name(handle, "during".into()).unwrap();
        set_figure_name(handle, "before".into()).unwrap();
        assert_eq!(wakes.0.load(Ordering::Relaxed), 2);
        assert!(matches!(
            changed.as_mut().poll(&mut cx),
            Poll::Ready(Ok(Outcome::PropertySatisfied))
        ));
        assert!(matches!(
            equal.as_mut().poll(&mut cx),
            Poll::Ready(Ok(Outcome::PropertySatisfied))
        ));
        assert!(tag.as_mut().poll(&mut cx).is_pending());
        assert!(number_title.as_mut().poll(&mut cx).is_pending());
        assert!(visible.as_mut().poll(&mut cx).is_pending());
        set_figure_tag_for_property(&PropertyMutationTarget::alias(), handle, "tag".into())
            .unwrap();
        assert!(matches!(
            tag.as_mut().poll(&mut cx),
            Poll::Ready(Ok(Outcome::PropertySatisfied))
        ));
        // The default NumberTitle is true; its compatible property setter is
        // the authority for the transition, independent of the scene revision.
        set_figure_number_title(handle, false).unwrap();
        assert!(matches!(
            number_title.as_mut().poll(&mut cx),
            Poll::Ready(Ok(Outcome::PropertySatisfied))
        ));
        set_figure_visible(handle, false).unwrap();
        assert!(matches!(
            visible.as_mut().poll(&mut cx),
            Poll::Ready(Ok(Outcome::PropertySatisfied))
        ));
        let authored = [20.0, 30.0, 320.0, 240.0];
        let placed = [-40.0, 50.0, 480.0, 360.0];
        let position = |figure, value| {
            set_figure_position_for_property(&PropertyMutationTarget::alias(), figure, value)
                .unwrap();
        };
        position(handle, authored);
        assert!(matches!(
            wait(Condition::Position(Some(authored)))
                .as_mut()
                .poll(&mut cx),
            Poll::Ready(Ok(Outcome::PropertySatisfied))
        ));
        let mut position_changed = wait(Condition::Position(None));
        let mut position_equal = wait(Condition::Position(Some(placed)));
        assert!(position_changed.as_mut().poll(&mut cx).is_pending());
        assert!(position_equal.as_mut().poll(&mut cx).is_pending());
        let before = wakes.0.load(Ordering::Relaxed);
        position(handle, authored);
        position(other, placed);
        assert_eq!(wakes.0.load(Ordering::Relaxed), before);
        position(handle, placed);
        position(handle, authored);
        assert!(matches!(
            position_changed.as_mut().poll(&mut cx),
            Poll::Ready(Ok(Outcome::PropertySatisfied))
        ));
        assert!(matches!(
            position_equal.as_mut().poll(&mut cx),
            Poll::Ready(Ok(Outcome::PropertySatisfied))
        ));

        #[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
        {
            use crate::builtins::plotting::state::{
                record_native_window_position, GraphicsPropertySelection,
            };
            let selection = GraphicsPropertySelection::capture(receiver.clone()).unwrap();
            let unselected_scene = runmat_value::GraphicsSceneLease::candidate(handle.as_u32());
            let mut observed = wait(Condition::Position(Some(placed)));
            assert!(observed.as_mut().poll(&mut cx).is_pending());
            let before = wakes.0.load(Ordering::Relaxed);
            assert!(!record_native_window_position(
                &receiver,
                &unselected_scene,
                Some(placed)
            ));
            assert!(record_native_window_position(
                &receiver,
                selection.scene_lease(),
                Some(authored)
            ));
            assert_eq!(wakes.0.load(Ordering::Relaxed), before);
            assert!(record_native_window_position(
                &receiver,
                selection.scene_lease(),
                Some(placed)
            ));
            assert!(record_native_window_position(
                &receiver,
                selection.scene_lease(),
                None
            ));
            assert!(matches!(
                observed.as_mut().poll(&mut cx),
                Poll::Ready(Ok(Outcome::PropertySatisfied))
            ));
        }

        // clf keeps figure properties such as Name (only clf('reset') restores
        // them), so a wait for an empty Name stays pending across the clear.
        let mut reset = wait(Condition::Name(Some(String::new())));
        assert!(reset.as_mut().poll(&mut cx).is_pending());
        clear_figure(Some(handle)).unwrap();
        assert!(graphics_receiver_valid(&receiver));
        assert!(reset.as_mut().poll(&mut cx).is_pending());
        drop(reset);
        let mut on_close = wait(Condition::Tag(Some("missing".into())));
        assert!(on_close.as_mut().poll(&mut cx).is_pending());
        close_figure(Some(handle)).unwrap();
        assert!(matches!(
            on_close.as_mut().poll(&mut cx),
            Poll::Ready(Ok(Outcome::Retired))
        ));
        close_figure(Some(other)).unwrap();
    }
}
