//! Invocation-local scene successors issued only by admitted mutation guards.

use runmat_value::{GraphicsReceiverRef, GraphicsSceneLease};
use std::cell::{Cell, RefCell};
use std::rc::Rc;

#[derive(Clone)]
pub(crate) struct GraphicsCallbackMutationScope(Rc<Inner>);

struct Inner {
    receiver: GraphicsReceiverRef,
    original: GraphicsSceneLease,
    current: RefCell<GraphicsSceneLease>,
    live: Cell<bool>,
    #[cfg(feature = "plot-core")]
    suspended: Cell<bool>,
}

/// Callback exit revokes even clones retained by suspended work.
pub(super) struct MutationInvocation(GraphicsCallbackMutationScope);
impl Drop for MutationInvocation {
    fn drop(&mut self) {
        self.0 .0.live.set(false);
    }
}

#[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
pub(super) struct MutationSuspension(GraphicsCallbackMutationScope);

#[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
impl Drop for MutationSuspension {
    fn drop(&mut self) {
        self.0 .0.suspended.set(false);
    }
}

impl GraphicsCallbackMutationScope {
    #[cfg(feature = "plot-core")]
    pub(crate) fn is_live(&self) -> bool {
        self.0.live.get()
    }

    #[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
    pub(crate) fn live_scene(&self) -> Option<GraphicsSceneLease> {
        (self.0.live.get() && !self.0.suspended.get()).then(|| self.0.current.borrow().clone())
    }

    #[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
    pub(crate) fn live_selection(&self) -> Option<(GraphicsReceiverRef, GraphicsSceneLease)> {
        Some((self.0.receiver.clone(), self.live_scene()?))
    }

    #[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
    pub(crate) fn same_scope(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.0, &other.0)
    }

    #[cfg(feature = "plot-core")]
    pub(crate) fn figure(&self) -> u32 {
        self.0.original.figure()
    }
    pub(super) fn begin(
        receiver: GraphicsReceiverRef,
        scene: GraphicsSceneLease,
    ) -> (Self, MutationInvocation) {
        let scope = Self(Rc::new(Inner {
            receiver,
            original: scene.clone(),
            current: RefCell::new(scene),
            live: Cell::new(true),
            #[cfg(feature = "plot-core")]
            suspended: Cell::new(false),
        }));
        let invocation = MutationInvocation(scope.clone());
        (scope, invocation)
    }

    pub(crate) fn selects(&self, receiver: &GraphicsReceiverRef) -> bool {
        self.0.receiver.shares_lease(receiver)
    }

    #[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
    pub(super) fn suspend(&self) -> Option<MutationSuspension> {
        (self.0.live.get() && !self.0.suspended.replace(true))
            .then(|| MutationSuspension(self.clone()))
    }

    #[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
    pub(super) fn is_suspended(&self) -> bool {
        self.0.live.get() && self.0.suspended.get()
    }

    #[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
    pub(super) fn can_delegate(
        &self,
        receiver: &GraphicsReceiverRef,
        scene: &GraphicsSceneLease,
    ) -> bool {
        self.is_suspended() && self.selects(receiver) && self.0.current.borrow().shares_lease(scene)
    }

    #[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
    pub(super) fn adopt_child(
        &self,
        child: &Self,
        receiver: &GraphicsReceiverRef,
        original: &GraphicsSceneLease,
    ) -> bool {
        if !self.can_delegate(receiver, original) {
            return false;
        }
        let Some(successor) = child.final_scene(receiver, original) else {
            return false;
        };
        *self.0.current.borrow_mut() = successor;
        true
    }

    /// Called under the actual guard, before effects.
    #[cfg(feature = "plot-core")]
    pub(crate) fn admits(
        &self,
        receiver: &GraphicsReceiverRef,
        predecessor: &GraphicsSceneLease,
    ) -> bool {
        self.0.live.get()
            && !self.0.suspended.get()
            && self.selects(receiver)
            && self.0.current.borrow().shares_lease(predecessor)
    }

    #[cfg(feature = "plot-core")]
    pub(crate) fn record_successor(
        &self,
        receiver: &GraphicsReceiverRef,
        predecessor: &GraphicsSceneLease,
        successor: &GraphicsSceneLease,
    ) -> bool {
        if !self.admits(receiver, predecessor) {
            self.0.live.set(false);
            return false;
        }
        *self.0.current.borrow_mut() = successor.clone();
        true
    }

    pub(crate) fn final_scene(
        &self,
        receiver: &GraphicsReceiverRef,
        original: &GraphicsSceneLease,
    ) -> Option<GraphicsSceneLease> {
        (self.0.live.get() && self.selects(receiver) && self.0.original.shares_lease(original))
            .then(|| self.0.current.borrow().clone())
    }
}
