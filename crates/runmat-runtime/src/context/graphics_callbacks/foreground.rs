//! A selected control lifecycle call can own a foreground invocation.

use super::*;
use crate::builtins::plotting::state::{self, app_control};
use runmat_value::GraphicsSceneLease;

pub(crate) struct ForegroundLifecycle {
    receiver: GraphicsReceiverRef,
    figure: GraphicsReceiverRef,
    deleting: bool,
    live: Cell<bool>,
    suspended: RefCell<Option<GraphicsSceneLease>>,
}

impl ForegroundLifecycle {
    pub(super) fn state(&self, runtime: &RuntimeContext) -> Option<(GraphicsSceneLease, bool)> {
        if !self.live.get() || runtime.is_cancelled() {
            return None;
        }
        let (figure, scene, interruptible) =
            app_control::foreground_lifecycle_policy(runtime, &self.receiver, self.deleting)?;
        figure
            .shares_lease(&self.figure)
            .then_some((scene, interruptible))
    }

    #[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
    pub(crate) fn live_native_selection(
        &self,
        runtime: &RuntimeContext,
    ) -> Option<(GraphicsReceiverRef, GraphicsSceneLease)> {
        if self.is_suspended() {
            return None;
        }
        Some((self.figure.clone(), self.state(runtime)?.0))
    }

    pub(super) fn suspend(
        self: &Rc<Self>,
        scene: GraphicsSceneLease,
    ) -> Option<ForegroundSuspension> {
        let mut suspended = self.suspended.borrow_mut();
        if !self.live.get() || suspended.is_some() {
            return None;
        }
        *suspended = Some(scene);
        Some(ForegroundSuspension(self.clone()))
    }

    pub(super) fn is_suspended(&self) -> bool {
        self.live.get() && self.suspended.borrow().is_some()
    }

    pub(super) fn selects_figure(&self, figure: &GraphicsReceiverRef) -> bool {
        self.figure.shares_lease(figure)
    }

    pub(super) fn admits_child(
        &self,
        figure: &GraphicsReceiverRef,
        scene: &GraphicsSceneLease,
    ) -> bool {
        self.is_suspended()
            && (!self.selects_figure(figure)
                || self
                    .suspended
                    .borrow()
                    .as_ref()
                    .is_some_and(|current| current.shares_lease(scene)))
    }

    pub(super) fn adopt_child(
        &self,
        figure: &GraphicsReceiverRef,
        original: &GraphicsSceneLease,
        mutation: Option<&GraphicsCallbackMutationScope>,
    ) -> bool {
        if !self.admits_child(figure, original) {
            return false;
        }
        if !self.selects_figure(figure) {
            return true;
        }
        let Some(next) = mutation.and_then(|scope| scope.final_scene(figure, original)) else {
            return false;
        };
        if !state::figure_scene_is_current(figure, &next) {
            return false;
        }
        *self.suspended.borrow_mut() = Some(next);
        true
    }

    pub(super) fn still_selected(&self, runtime: &RuntimeContext) -> bool {
        self.state(runtime).is_some_and(|(scene, _)| {
            self.suspended
                .borrow()
                .as_ref()
                .is_some_and(|selected| selected.shares_lease(&scene))
        })
    }
}

pub(super) struct ForegroundSuspension(Rc<ForegroundLifecycle>);

impl Drop for ForegroundSuspension {
    fn drop(&mut self) {
        self.0.suspended.borrow_mut().take();
    }
}

pub(crate) struct ForegroundLifecycleGuard<'a> {
    queue: &'a RuntimeGraphicsCallbackQueue,
    frame: CallbackFrameId,
    selected: Rc<ForegroundLifecycle>,
}

impl ForegroundLifecycleGuard<'_> {
    pub(crate) fn permit(&self) -> Weak<ForegroundLifecycle> {
        Rc::downgrade(&self.selected)
    }

    pub(crate) fn is_live(&self) -> bool {
        self.selected.live.get() && !self.queue.is_closed()
    }
}

impl Drop for ForegroundLifecycleGuard<'_> {
    fn drop(&mut self) {
        self.selected.live.set(false);
        if !self.queue.is_closed() {
            let frame = self.queue.0.active.borrow_mut().pop();
            debug_assert!(frame.is_some_and(|frame| frame.id == self.frame));
        }
        signal_waiters(&self.queue.0.wait_wake);
    }
}

impl RuntimeGraphicsCallbackQueue {
    pub(crate) fn begin_control_foreground_lifecycle(
        &self,
        runtime: &RuntimeContext,
        receiver: &GraphicsReceiverRef,
        deleting: bool,
    ) -> Result<ForegroundLifecycleGuard<'_>, RuntimeError> {
        let retired = || {
            build_runtime_error(
                "the foreground control lifecycle callback has no selected authority",
            )
            .with_identifier("RunMat:graphics:CallbackFrameMismatch")
            .build()
        };
        if self.is_closed()
            || !self.belongs_to(runtime.local_identity())
            || runtime.is_cancelled()
            || runtime.has_execution_assignment()
            || runtime.graphics_callback_mutation().is_some()
            || runtime.foreground_graphics_lifecycle().is_some()
            || !runtime
                .service_ports()
                .graphics_callback_queue()
                .is_some_and(|queue| queue.points_to(self))
        {
            return Err(retired());
        }
        let (figure, _, _) = app_control::foreground_lifecycle_policy(runtime, receiver, deleting)
            .ok_or_else(retired)?;
        let mut active = self.0.active.borrow_mut();
        if !active.is_empty() {
            return Err(retired());
        }
        active.try_reserve(1).map_err(|_| {
            build_runtime_error("cannot reserve a foreground graphics callback frame")
                .with_identifier("RunMat:graphics:CallbackFrameCapacity")
                .build()
        })?;
        let frame = self.issue_callback_frame_id()?;
        let selected = Rc::new(ForegroundLifecycle {
            receiver: receiver.clone(),
            figure,
            deleting,
            live: Cell::new(true),
            suspended: RefCell::new(None),
        });
        active.push(ActiveCallback {
            id: frame,
            source: CallbackFrameSource::Foreground(selected.clone()),
            receiver: Some(receiver.clone()),
            mutation: None,
            cancellation: runtime.cancellation(),
        });
        Ok(ForegroundLifecycleGuard {
            queue: self,
            frame,
            selected,
        })
    }

    pub(super) fn foreground_lifecycle_active(&self) -> bool {
        self.0
            .active
            .borrow()
            .iter()
            .any(|frame| matches!(&frame.source, CallbackFrameSource::Foreground(_)))
    }
}
