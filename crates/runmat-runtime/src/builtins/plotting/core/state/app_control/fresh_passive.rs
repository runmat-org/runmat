//! Admit and publish an implicit app Figure with its first control as one scene.

use super::*;
use crate::builtins::plotting::state::provisional_figure::ProvisionalFigure;

pub(super) async fn create(
    runtime: &RuntimeContext,
    work: &CoordinateWork<'_>,
    prepared: PreparedControl,
    name: &'static str,
) -> BuiltinResult<RootedValue> {
    let PreparedControl {
        mut frame,
        properties,
        action,
        ..
    } = prepared;
    let kind = frame.kind;
    if !(kind.has_styled_text() || kind == AppControlKind::GridLayout)
        || (action.is_some() && !matches!(kind, AppControlKind::CheckBox { .. }))
        || frame.parent_slot.is_some()
        || frame.grid_cell.is_some()
        || !frame.is_valid()
    {
        return Err(failure(
            name,
            "fresh app Figure requires a valid unparented Label, CheckBox or GridLayout",
        ));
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

    let (handle, receiver) = reserve_figure(name)?;
    let mut retirement = callbacks::retire_revoked_values_on_exit(Some(runtime));
    retirement.arm();
    let (rooted, entry) =
        prepare_control_entry(runtime, handle, kind, slot, false, properties, name)?;
    let mut state = FigureState::new_unowned(handle, Some(receiver), figure);
    state.tag = tag;
    let child = entry.receiver.clone();
    state.app_controls.insert(slot, entry);
    let scene = ProvisionalFigure::scene_for_state(&state);
    let bound = scene
        .retained_byte_upper_bound()
        .ok_or_else(|| failure(name, "fresh Figure retention overflowed"))?;
    {
        let _scope = runtime.enter();
        service.admit_fresh_app_figure(runtime, bound)?;
    }
    let pending = ProvisionalFigure::stage(runtime, service.as_ref(), scene, state, name, || {
        work.check()
    })?;
    if let Some(action) = action {
        activation::install(runtime, child.clone(), action, name)?;
        work.check()?;
    }
    present(runtime, service.as_ref(), pending.scene()).await?;
    pending.publish_if(
        || work.check(),
        |state| {
            state
                .app_controls
                .get(&slot)
                .is_some_and(|entry| entry.receiver.shares_lease(&child))
        },
    )?;
    Ok(rooted)
}
