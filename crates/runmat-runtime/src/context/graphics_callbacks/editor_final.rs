//! One terminal editor ticket can admit the exact changing callback before it commits.

use super::*;
use runmat_value::{GraphicsAppEditorChange, GraphicsAppEditorOutcome};
use std::{
    future::{poll_fn, Future},
    pin::pin,
    task::Poll,
};

#[cfg(any(
    test,
    all(feature = "gui", not(target_arch = "wasm32")),
    all(feature = "plot-web", target_arch = "wasm32")
))]
impl GraphicsCallbackIngress {
    /// Compose two already-issued property claims without exposing callable
    /// authority on the presenter thread. Only the commit route may carry it.
    pub(crate) fn with_editor_final_draft(mut self, draft: &Self) -> Option<Self> {
        if self.kind != GraphicsCallbackKind::AppEditorInput
            || draft.kind != GraphicsCallbackKind::AppEditorDraft
            || !Arc::ptr_eq(&self.closed, &draft.closed)
            || self.figure != draft.figure
            || !self.editor_receiver.as_ref().is_some_and(|receiver| {
                draft
                    .editor_receiver
                    .as_ref()
                    .is_some_and(|other| receiver.shares_lease(other))
            })
            || !draft.is_live()
        {
            return None;
        }
        self.editor_final_draft = Some(EditorDraftAdmission {
            registration: draft.registration,
            claim: Arc::clone(&draft.live),
        });
        Some(self)
    }
}

impl RuntimeGraphicsCallbackQueue {
    pub(crate) fn current_editor_draft_receipt(
        &self,
        runtime: &RuntimeContext,
        control: &GraphicsReceiverRef,
        scene: &runmat_value::GraphicsSceneLease,
    ) -> Option<AppEditorReceipt> {
        if !self.belongs_to(runtime.local_identity()) {
            return None;
        }
        let active = self.0.active.borrow();
        let active = active.last()?.host_envelope()?;
        if active.event.kind != GraphicsCallbackKind::AppEditorDraft
            || !self.callback_scope_live(runtime, &active.claim, Some(control))
        {
            return None;
        }
        let Some(AppInput::Editor { receipt, .. }) = &active.app_input else {
            return None;
        };
        (receipt.control().shares_lease(control)
            && receipt.scene().shares_lease(scene)
            && receipt.is_admissible())
        .then(|| receipt.clone())
    }

    /// Execute the retained changing responder as a phase of the current
    /// terminal invocation. There is no second queue item or host receipt.
    pub(crate) async fn run_editor_final_draft(
        &self,
        runtime: &RuntimeContext,
        control: &GraphicsReceiverRef,
        original: &runmat_value::GraphicsSceneLease,
    ) -> Result<(), RuntimeError> {
        let retired = || {
            build_runtime_error("the terminal editor's changing callback selection retired")
                .with_identifier("RunMat:graphics:EditorFinalDraftRetired")
                .build()
        };
        if !self.belongs_to(runtime.local_identity()) {
            return Err(retired());
        }
        let active = self
            .0
            .active
            .borrow()
            .last()
            .and_then(ActiveCallback::host_envelope)
            .cloned()
            .ok_or_else(retired)?;
        let Some(GraphicsCallbackRolePayload::AppEditor {
            figure,
            scene,
            control: original_control,
            change: GraphicsAppEditorChange::Commit { text, .. },
        }) = &active.payload
        else {
            return Err(retired());
        };
        let mutation = runtime
            .graphics_callback_mutation()
            .filter(|scope| scope.admits(figure, original))
            .ok_or_else(retired)?;
        if active.event.kind != GraphicsCallbackKind::AppEditorInput
            || !control.shares_lease(original_control)
            || !scene.shares_lease(original)
        {
            return Err(retired());
        }
        let Some(AppInput::Editor {
            receipt,
            final_draft,
        }) = &active.app_input
        else {
            return Err(retired());
        };
        if !receipt.is_queued_or_dispatching() {
            return Err(retired());
        }
        let Some(draft) = final_draft else {
            return Ok(());
        };
        let (selected, callback) = {
            let registrations = self.0.registrations.borrow();
            let registration = registrations
                .get(&draft.registration)
                .filter(|record| {
                    record.kind == GraphicsCallbackKind::AppEditorDraft
                        && record.figure == active.event.figure
                        && Arc::ptr_eq(&record.live, &draft.claim)
                        && record
                            .receiver
                            .as_ref()
                            .is_some_and(|owner| owner.shares_lease(control))
                        && record.selected.local_identity() == runtime.local_identity()
                        && !record.selected.is_cancelled()
                })
                .ok_or_else(retired)?;
            let RegisteredCallback::Bound(callback) = &registration.callback else {
                return Err(retired());
            };
            (registration.selected.clone(), Rc::clone(callback))
        };
        let mut invocation = draft.claim.begin().ok_or_else(retired)?;
        let cancellation = runtime.cancellation();
        // A changing callback that deletes its own field keeps running (as
        // MATLAB keeps running a callback after deleting its source), so
        // both claims keep the authority of their running invocations.
        let still_active = || {
            !self.is_closed()
                && !runtime.is_cancelled()
                && active.claim.authorizes_running_invocation()
                && !cancellation.is_cancelled()
                && cancellation.same_generation(&runtime.cancellation())
                && draft.claim.authorizes_running_invocation()
                && receipt.is_queued_or_dispatching()
                && self
                    .0
                    .active
                    .borrow()
                    .last()
                    .and_then(ActiveCallback::host_envelope)
                    .is_some_and(|current| Arc::ptr_eq(current, &active))
        };
        if !still_active() {
            invocation.abort_before_invocation();
            return Err(retired());
        }
        // Keep the draft callable's original code/source ports. Share only
        // the terminal invocation's cancellation and exact scene mutation.
        let selected = selected
            .with_cancellation_token(cancellation.clone())
            .with_graphics_callback_mutation(Some(mutation.clone()));
        let event = GraphicsCallbackHostEvent {
            kind: GraphicsCallbackKind::AppEditorDraft,
            ..active.event
        };
        let payload = GraphicsCallbackRolePayload::AppEditor {
            figure: figure.clone(),
            scene: scene.clone(),
            control: control.clone(),
            change: GraphicsAppEditorChange::FinalDraft(text.clone()),
        };
        let mut callback =
            pin!(selected.scope(async { callback(selected.clone(), event, payload).await }));
        let result = runtime
            .cpu_cooperation()
            .await_cancellable(poll_fn(|cx| {
                if !still_active() {
                    return Poll::Ready(Err(retired()));
                }
                callback.as_mut().poll(cx)
            }))
            .await
            .unwrap_or_else(|error| Err(error.into_runtime_error()));
        if !still_active()
            || !(crate::plotting_hooks::graphics_receiver_valid(control)
                || draft.claim.source_deleted_during_invocation())
        {
            return result.and(Err(retired()));
        }
        invocation.terminal();
        match result? {
            GraphicsCallbackResult::AppEditor(GraphicsAppEditorOutcome::DraftObserved) => Ok(()),
            _ => Err(build_runtime_error(
                "terminal editor changing phase did not return a draft acknowledgement",
            )
            .with_identifier("RunMat:graphics:EditorFinalDraftResult")
            .build()),
        }
    }
}
