//! Exact cleanup for a Figure presented before it is returned to the caller.

use super::super::coordinate_admission::CoordinateWork;
use super::{
    close_figure_receiver_with_notice, insert_reserved_figure, notify_event, registry,
    FigureEventKind, FigureEventView, FigureSnapshotEntry, FigureState,
};
use crate::context::{
    RuntimeContext, RuntimeFreshAppFigureReservation, RuntimeGraphicsPresentationService,
    RuntimeGraphicsScene,
};
use crate::execution::RootedValue;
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

pub(super) async fn prepare_app_surface(
    runtime: &RuntimeContext,
    service: &dyn RuntimeGraphicsPresentationService,
    scene: &RuntimeGraphicsScene,
    work: &CoordinateWork<'_>,
    name: &'static str,
) -> BuiltinResult<Option<Box<dyn RuntimeFreshAppFigureReservation>>> {
    let bound = scene
        .retained_byte_upper_bound()
        .ok_or_else(|| failure(name, "fresh Figure retention overflowed"))?;
    let preparation = {
        let _scope = runtime.enter();
        service.prepare_fresh_app_figure(runtime, bound)?
    };
    let Some(mut preparation) = preparation else {
        return Ok(None);
    };
    let reservation = runtime
        .cpu_cooperation()
        .await_cancellable(runtime.scope(std::future::poll_fn(|cx| {
            if let Err(error) = work.check() {
                return std::task::Poll::Ready(Err(error));
            }
            preparation.as_mut().poll(cx)
        })))
        .await
        .map_err(|cause| cause.into_runtime_error_in_context(Some(runtime)))??;
    reservation.select_first_scene(runtime, scene)?;
    Ok(Some(reservation))
}

pub(crate) async fn create_selected_app_figure(
    runtime: &RuntimeContext,
    service: &dyn RuntimeGraphicsPresentationService,
    initial: runmat_plot::plots::figure::Figure,
    tag: String,
    language: super::AppFigureLanguage,
    work: &CoordinateWork<'_>,
) -> BuiltinResult<RootedValue> {
    const NAME: &str = "uifigure";
    if runtime.graphics_callback_mutation().is_some() {
        return Err(failure(
            NAME,
            "cannot open a fresh app Figure from a selected callback",
        ));
    }
    work.check()?;
    let (handle, (receiver, owner)) = super::reserve_figure(NAME)?;
    let value = super::graphics_receiver::materialize_receiver_object(
        runmat_types::standard::FIGURE,
        receiver.clone(),
    )
    .map_err(|cause| super::plotting_error_with_source(NAME, cause.to_string(), cause))?;
    let rooted = RootedValue::new(value).map_err(|cause| cause.into_runtime_error())?;
    #[cfg(any(test, feature = "app-ui"))]
    let mut retirement = super::callbacks::retire_revoked_values_on_exit(Some(runtime));
    let mut state = FigureState::new_unowned(handle, Some((receiver, owner)), initial);
    // The selected presenter proves the first frame; the Figure still needs
    // its language control owner from the Runtime that issued the receiver.
    state.control_owner = FigureState::control_owner_for(runtime);
    state.session_owner = Some(runtime.local_identity());
    state.tag = tag;
    state.units = language.units;
    state.user_data = language
        .user_data
        .map(|value| super::callbacks::retain_value_in_context(Some(runtime), value, NAME))
        .transpose()?;
    if let Some(callback) = language.theme_changed {
        callback.install(&mut state);
    }
    #[cfg(any(test, feature = "app-ui"))]
    {
        retirement.arm();
        state.retain_app_figure_value(runtime, Some(rooted.value()), NAME)?;
    }
    let scene = ProvisionalFigure::scene_for_state(&state);
    let reservation = prepare_app_surface(runtime, service, &scene, work, NAME).await?;
    let pending = ProvisionalFigure::stage(runtime, service, scene, state, NAME, || work.check())?;
    pending.present_first_app_scene().await?;
    if let Some(reservation) = &reservation {
        work.check()?;
        reservation.check_presented(runtime, pending.scene().receiver())?;
    }
    pending.publish_if(
        || work.check(),
        |_| true,
        || {
            if let Some(reservation) = reservation {
                reservation.commit();
            }
        },
    )?;
    #[cfg(any(all(feature = "gui", not(target_arch = "wasm32")), runmat_surface_host))]
    super::figure_theme_callback::host::sync_theme_host_request(runtime, handle, NAME)?;
    Ok(rooted)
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
    let mut state = FigureState::new_unowned(
        handle,
        Some(receiver),
        FigureState::blank(super::FigureKind::Plot),
    );
    state.session_owner = Some(runtime.local_identity());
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
