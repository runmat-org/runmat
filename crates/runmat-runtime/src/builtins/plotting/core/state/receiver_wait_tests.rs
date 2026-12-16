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
    set_figure_tag_for_property(&PropertyMutationTarget::alias(), handle, "tag".into()).unwrap();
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
        set_figure_position_for_property(&PropertyMutationTarget::alias(), figure, value).unwrap();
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
