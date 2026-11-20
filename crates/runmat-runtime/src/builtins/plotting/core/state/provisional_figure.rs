//! Exact cleanup for a Figure presented before it is returned to the caller.

use super::{
    close_figure_receiver_with_notice, insert_reserved_figure, notify_event, registry,
    FigureEventKind, FigureEventView, FigureSnapshotEntry, FigureState,
};
use crate::context::{RuntimeContext, RuntimeGraphicsPresentationService, RuntimeGraphicsScene};
use crate::{BuiltinResult, RuntimeError};

pub(crate) struct ProvisionalFigure<'a> {
    runtime: &'a RuntimeContext,
    service: &'a dyn RuntimeGraphicsPresentationService,
    scene: RuntimeGraphicsScene,
    name: &'static str,
    published: bool,
}

impl<'a> ProvisionalFigure<'a> {
    pub(super) fn stage(
        runtime: &'a RuntimeContext,
        service: &'a dyn RuntimeGraphicsPresentationService,
        scene: RuntimeGraphicsScene,
        state: FigureState,
        name: &'static str,
        check: impl FnOnce() -> BuiltinResult<()>,
    ) -> BuiltinResult<Self> {
        let mut guard = registry();
        check()?;
        // The renderer needs a live exact receiver for its first frame.
        // Do not select it or emit Created until the operation commits.
        insert_reserved_figure(&mut guard, scene.snapshot.handle, state, name)?;
        Ok(Self {
            runtime,
            service,
            scene,
            name,
            published: false,
        })
    }

    pub(crate) fn scene(&self) -> &RuntimeGraphicsScene {
        &self.scene
    }

    #[cfg(test)]
    pub(super) async fn present_first_app_scene(&self) -> BuiltinResult<()> {
        self.runtime
            .scope(crate::context::complete_fresh_graphics(
                self.runtime,
                self.service,
                RuntimeGraphicsScene {
                    receiver: self.scene.receiver.clone(),
                    snapshot: self.scene.snapshot.clone(),
                },
            ))
            .await
    }

    pub(super) fn scene_for_state(state: &FigureState) -> RuntimeGraphicsScene {
        let receiver = state
            .figure_receiver
            .as_ref()
            .expect("reserved Figure receiver");
        RuntimeGraphicsScene {
            receiver: receiver.clone(),
            snapshot: FigureSnapshotEntry {
                handle: super::FigureHandle::from(state.scene_lease.figure()),
                revision: state.revision,
                scene_lease: state.scene_lease.clone(),
                figure: state.figure.snapshot(),
            },
        }
    }

    #[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
    pub(crate) fn publish(self, check: impl FnOnce() -> BuiltinResult<()>) -> BuiltinResult<()> {
        self.publish_if(check, |_| true, || {})
    }

    pub(super) fn publish_if(
        mut self,
        check: impl FnOnce() -> BuiltinResult<()>,
        accepts: impl FnOnce(&FigureState) -> bool,
        committed: impl FnOnce(),
    ) -> BuiltinResult<()> {
        let scene = &self.scene;
        let handle = scene.snapshot.handle;
        {
            let mut guard = registry();
            check()?;
            if !guard.figures.get(&handle).is_some_and(|state| {
                state.scene_lease.shares_lease(scene.scene())
                    && state
                        .figure_receiver
                        .as_ref()
                        .is_some_and(|receiver| receiver.shares_lease(scene.receiver()))
                    && accepts(state)
            }) {
                return Err(failure(
                    self.name,
                    "fresh Figure retired before publication",
                ));
            }
            guard.current = handle;
        }
        self.published = true;
        committed();
        notify_event(FigureEventView {
            handle,
            kind: FigureEventKind::Created,
            revision: Some(scene.snapshot.revision),
            figure: Some(scene.figure()),
            receiver: Some(scene.receiver()),
            scene: Some(scene.scene()),
        });
        Ok(())
    }
}

impl Drop for ProvisionalFigure<'_> {
    fn drop(&mut self) {
        if !self.published {
            let _scope = self.runtime.enter();
            // No Created event was emitted. Retire only this receiver and its
            // host attachment without emitting an unmatched Closed event.
            let receiver = self.scene.receiver();
            let _ = close_figure_receiver_with_notice(self.name, receiver, false);
            self.service.retire_scene(receiver);
        }
    }
}

#[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
pub(crate) fn stage_fresh_native_plot<'a>(
    runtime: &'a RuntimeContext,
    service: &'a dyn RuntimeGraphicsPresentationService,
    check: impl FnOnce() -> BuiltinResult<()>,
) -> BuiltinResult<ProvisionalFigure<'a>> {
    let name = "movegui";
    let (handle, receiver) = super::reserve_figure(name)?;
    let state = FigureState::new_unowned(
        handle,
        Some(receiver),
        FigureState::blank(super::FigureKind::Plot),
    );
    let scene = ProvisionalFigure::scene_for_state(&state);
    let bytes = scene
        .retained_byte_upper_bound()
        .ok_or_else(|| failure(name, "fresh Figure retention overflowed"))?;
    {
        let _scope = runtime.enter();
        service.admit_fresh_native_figure_placement(runtime, bytes)?;
    }
    ProvisionalFigure::stage(runtime, service, scene, state, name, check)
}

fn failure(name: &'static str, message: &str) -> RuntimeError {
    crate::build_runtime_error(message)
        .with_builtin(name)
        .with_identifier("RunMat:graphics:ProvisionalFigure")
        .build()
}
