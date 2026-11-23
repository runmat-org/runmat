//! Invocation-local scene successors issued only by admitted mutation guards.

#[cfg(feature = "plot-core")]
use super::CallbackClaim;
use runmat_value::{GraphicsReceiverRef, GraphicsSceneLease};
use std::cell::{Cell, RefCell};
use std::rc::Rc;
#[cfg(feature = "plot-core")]
use std::sync::Arc;

#[derive(Clone)]
pub(crate) struct GraphicsCallbackMutationScope(Rc<Inner>);

struct Inner {
    receiver: GraphicsReceiverRef,
    original: GraphicsSceneLease,
    current: RefCell<GraphicsSceneLease>,
    retired: Cell<bool>,
    #[cfg(feature = "plot-core")]
    close_claim: Option<Arc<CallbackClaim>>,
    live: Cell<bool>,
    #[cfg(feature = "plot-core")]
    suspended: Cell<bool>,
    #[cfg(all(feature = "plot-core", any(test, feature = "menu-qualification")))]
    opening_editor: Option<runmat_plot::plots::app_geometry::AppEditorReceipt>,
    #[cfg(all(feature = "plot-core", any(test, feature = "menu-qualification")))]
    opening_popup: Option<runmat_plot::plots::app_geometry::ContextPopupOpeningVeto>,
}

/// Callback exit revokes even clones retained by suspended work.
pub(super) struct MutationInvocation(GraphicsCallbackMutationScope);
impl Drop for MutationInvocation {
    fn drop(&mut self) {
        self.0 .0.live.set(false);
    }
}

#[cfg(any(
    all(feature = "gui", not(target_arch = "wasm32")),
    all(feature = "plot-web", target_arch = "wasm32")
))]
pub(super) struct MutationSuspension(GraphicsCallbackMutationScope);

#[cfg(any(
    all(feature = "gui", not(target_arch = "wasm32")),
    all(feature = "plot-web", target_arch = "wasm32")
))]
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
        (self.0.live.get() && !self.0.retired.get() && !self.0.suspended.get())
            .then(|| self.0.current.borrow().clone())
    }

    #[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
    pub(crate) fn live_selection(&self) -> Option<(GraphicsReceiverRef, GraphicsSceneLease)> {
        Some((self.0.receiver.clone(), self.live_scene()?))
    }

    #[cfg(any(
        all(feature = "gui", not(target_arch = "wasm32")),
        all(feature = "plot-web", target_arch = "wasm32")
    ))]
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
        #[cfg(feature = "plot-core")] close_claim: Option<Arc<CallbackClaim>>,
        #[cfg(all(feature = "plot-core", any(test, feature = "menu-qualification")))]
        opening_editor: Option<runmat_plot::plots::app_geometry::AppEditorReceipt>,
        #[cfg(all(feature = "plot-core", any(test, feature = "menu-qualification")))]
        opening_popup: Option<runmat_plot::plots::app_geometry::ContextPopupOpeningVeto>,
    ) -> (Self, MutationInvocation) {
        let scope = Self(Rc::new(Inner {
            receiver,
            original: scene.clone(),
            current: RefCell::new(scene),
            retired: Cell::new(false),
            #[cfg(feature = "plot-core")]
            close_claim,
            live: Cell::new(true),
            #[cfg(feature = "plot-core")]
            suspended: Cell::new(false),
            #[cfg(all(feature = "plot-core", any(test, feature = "menu-qualification")))]
            opening_editor,
            #[cfg(all(feature = "plot-core", any(test, feature = "menu-qualification")))]
            opening_popup,
        }));
        let invocation = MutationInvocation(scope.clone());
        (scope, invocation)
    }

    #[cfg(all(feature = "plot-core", any(test, feature = "menu-qualification")))]
    pub(crate) fn opening_editor(
        &self,
    ) -> Option<&runmat_plot::plots::app_geometry::AppEditorReceipt> {
        (self.0.live.get() && !self.0.retired.get() && !self.0.suspended.get())
            .then_some(self.0.opening_editor.as_ref())
            .flatten()
    }

    #[cfg(all(feature = "plot-core", any(test, feature = "menu-qualification")))]
    pub(crate) fn suppress_opening_popup(&self, menu: &GraphicsReceiverRef) -> bool {
        self.0.live.get()
            && !self.0.retired.get()
            && !self.0.suspended.get()
            && self
                .0
                .opening_popup
                .as_ref()
                .is_some_and(|opening| opening.suppress(menu))
    }

    pub(crate) fn selects(&self, receiver: &GraphicsReceiverRef) -> bool {
        self.0.receiver.shares_lease(receiver)
    }

    #[cfg(any(
        all(feature = "gui", not(target_arch = "wasm32")),
        all(feature = "plot-web", target_arch = "wasm32")
    ))]
    pub(super) fn suspend(&self) -> Option<MutationSuspension> {
        (self.0.live.get() && !self.0.retired.get() && !self.0.suspended.replace(true))
            .then(|| MutationSuspension(self.clone()))
    }

    #[cfg(any(
        all(feature = "gui", not(target_arch = "wasm32")),
        all(feature = "plot-web", target_arch = "wasm32")
    ))]
    pub(super) fn is_suspended(&self) -> bool {
        self.0.live.get() && !self.0.retired.get() && self.0.suspended.get()
    }

    #[cfg(any(
        all(feature = "gui", not(target_arch = "wasm32")),
        all(feature = "plot-web", target_arch = "wasm32")
    ))]
    pub(super) fn can_delegate(
        &self,
        receiver: &GraphicsReceiverRef,
        scene: &GraphicsSceneLease,
    ) -> bool {
        self.is_suspended() && self.selects(receiver) && self.0.current.borrow().shares_lease(scene)
    }

    #[cfg(any(
        all(feature = "gui", not(target_arch = "wasm32")),
        all(feature = "plot-web", target_arch = "wasm32")
    ))]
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
            && !self.0.retired.get()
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
        (self.0.live.get()
            && !self.0.retired.get()
            && self.selects(receiver)
            && self.0.original.shares_lease(original))
        .then(|| self.0.current.borrow().clone())
    }

    /// Record canonical deletion of this callback's Figure. The registry
    /// owner calls this while removing the exact predecessor, before waking
    /// observers or releasing the host surface. No later scene can inherit it.
    #[cfg(feature = "plot-core")]
    pub(crate) fn record_figure_retirement(
        &self,
        receiver: &GraphicsReceiverRef,
        predecessor: &GraphicsSceneLease,
    ) {
        if self.admits(receiver, predecessor)
            && self
                .0
                .close_claim
                .as_ref()
                .is_some_and(|claim| claim.retire_for_selected_figure_close())
        {
            self.0.retired.set(true);
        }
    }

    #[cfg(feature = "plot-core")]
    pub(crate) fn committed_figure_retirement(
        &self,
        receiver: &GraphicsReceiverRef,
        original: &GraphicsSceneLease,
    ) -> bool {
        self.0.live.get()
            && self.0.retired.get()
            && self.selects(receiver)
            && self.0.original.shares_lease(original)
    }
}
