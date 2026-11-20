//! Admit and present an implicit parent together with its first Label.

use super::*;

pub(super) async fn create(
    runtime: &RuntimeContext,
    work: &CoordinateWork<'_>,
    prepared: PreparedControl,
    name: &'static str,
) -> BuiltinResult<RootedValue> {
    let PreparedControl {
        mut frame,
        label_values,
        action,
        ..
    } = prepared;
    if frame.kind != AppControlKind::Label || action.is_some() {
        return Err(failure(name, "fresh app Figure requires a prepared Label"));
    }
    if runtime.graphics_callback_mutation().is_some() {
        return Err(failure(
            name,
            "cannot open a fresh app Figure from a selected callback",
        ));
    }
    work.check()?;
    let service = runtime
        .service_ports()
        .require_graphics_presentation(name)
        .map_err(crate::context::RuntimeCapabilityError::into_runtime_error)?
        .clone();
    let (mut figure, tag) = super::super::super::properties::prepare_app_figure(
        crate::call::FunctionArgumentView::from_slice(&[]),
        name,
    )?;
    let slot = 0;
    frame.slot = slot;
    figure
        .replace_app_control_frames(vec![frame])
        .map_err(|detail| failure(name, detail))?;

    let (handle, receiver) = reserve_app_figure(name)?;
    let mut retirement = callbacks::retire_revoked_values_on_exit(Some(runtime));
    retirement.arm();
    let (rooted, entry) = prepare_control_entry(
        runtime,
        handle,
        AppControlKind::Label,
        slot,
        false,
        label_values,
        name,
    )?;
    let mut state = FigureState::new_unowned(handle, Some(receiver.clone()), figure);
    state.tag = tag;
    let child = entry.receiver.clone();
    state.app_controls.insert(slot, entry);
    let scene = RuntimeGraphicsScene {
        receiver: receiver.clone(),
        snapshot: FigureSnapshotEntry {
            handle,
            revision: state.revision,
            scene_lease: state.scene_lease.clone(),
            figure: state.figure.snapshot(),
        },
    };
    let bound = scene
        .retained_byte_upper_bound()
        .ok_or_else(|| failure(name, "fresh Figure retention overflowed"))?;
    {
        let _scope = runtime.enter();
        service.admit_fresh_app_figure(runtime, bound)?;
    }
    {
        let mut guard = registry();
        work.check()?;
        // The renderer needs an exact live receiver for the first frame.
        // Insert the complete scene without selecting or announcing it yet.
        insert_reserved_app_figure(&mut guard, handle, state, name)?;
    }
    let mut cleanup = UnreturnedFigure {
        runtime,
        service: service.as_ref(),
        receiver: Some(receiver),
        name,
    };
    present(runtime, service.as_ref(), &scene).await?;
    work.check()?;
    {
        let mut guard = registry();
        if !guard.figures.get(&handle).is_some_and(|state| {
            state.scene_lease.shares_lease(scene.scene())
                && state
                    .figure_receiver
                    .as_ref()
                    .is_some_and(|selected| selected.shares_lease(scene.receiver()))
                && state
                    .app_controls
                    .get(&slot)
                    .is_some_and(|entry| entry.receiver.shares_lease(&child))
        }) {
            return Err(failure(
                name,
                "fresh Figure or Label retired during presentation",
            ));
        }
        guard.current = handle;
    }
    let _ = cleanup.receiver.take();
    notify_current_with_kind(&scene, FigureEventKind::Created);
    Ok(rooted)
}

struct UnreturnedFigure<'a> {
    runtime: &'a RuntimeContext,
    service: &'a dyn RuntimeGraphicsPresentationService,
    receiver: Option<GraphicsReceiverRef>,
    name: &'static str,
}

impl Drop for UnreturnedFigure<'_> {
    fn drop(&mut self) {
        if let Some(receiver) = &self.receiver {
            let _scope = self.runtime.enter();
            // No Created event was published. Retire only the original Figure
            // and its host attachment, without advertising an unmatched close.
            let _ = close_figure_receiver_with_notice(self.name, receiver, false);
            self.service.retire_scene(receiver);
        }
    }
}
