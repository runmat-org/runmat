//! The exact lifecycle lease of a figure created by a worker invocation.
//!
//! This is neither a scene snapshot nor a numeric figure-ID inventory. Scene
//! successors retain this lease; closing and recreating a figure never does.

use super::{close_figure_selected, FigureHandle, FigureState};
use std::rc::Rc;

pub(super) fn claim(state: &mut FigureState, handle: FigureHandle) {
    let Some(runtime) = crate::context::legacy::active() else {
        return;
    };
    if !runtime.state().worker_invocation_resources.get() {
        return;
    }
    let owner = Rc::new(());
    state.invocation_owner = Some(owner.clone());
    runtime.register_session_resource_cleanup(move || {
        // The predicate and removal share the existing registry lock. A
        // replacement with the same displayed ID cannot be retired by us.
        let _ = close_figure_selected(Some(handle), |state| {
            state
                .invocation_owner
                .as_ref()
                .is_some_and(|current| Rc::ptr_eq(current, &owner))
        });
    });
}

#[cfg(test)]
#[path = "invocation_retirement_tests.rs"]
mod tests;
