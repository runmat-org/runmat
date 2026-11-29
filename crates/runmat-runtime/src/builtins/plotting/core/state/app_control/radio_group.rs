//! Classic radio selection follows the live ButtonGroup edge on one Figure.

use super::*;
pub(super) use runmat_plot::plots::app_control::classic_radio_parent as group_slot;
use runmat_plot::plots::app_control::direct_radios;

pub(super) fn select_default(
    frames: &[AppControlFrame],
    frame: &mut AppControlFrame,
) -> Option<u32> {
    let group = group_slot(frames, frame.kind, frame.parent_slot)?;
    frame.kind = AppControlKind::RadioButton {
        value: direct_radios(frames, group).next().is_none(),
    };
    Some(group)
}

pub(super) fn changed_selection(
    frames: &[AppControlFrame],
    before: &AppControlFrame,
    after: &AppControlFrame,
    name: &'static str,
) -> BuiltinResult<Option<u32>> {
    let Some(group) = group_slot(frames, before.kind, before.parent_slot) else {
        return Ok(None);
    };
    match (before.kind.value(), after.kind.value()) {
        (Some(false), Some(true)) => Ok(Some(group)),
        (Some(true), Some(false)) => Err(failure(
            name,
            "select another direct radio to change SelectedObject",
        )),
        _ => Ok(None),
    }
}

pub(super) fn clear_siblings(frames: &mut [AppControlFrame], group: u32, selected: u32) {
    for frame in frames {
        if frame.parent_slot == Some(group)
            && frame.slot != selected
            && matches!(frame.kind, AppControlKind::RadioButton { .. })
        {
            frame.kind = AppControlKind::RadioButton { value: false };
        }
    }
}

pub(super) fn restore_failed_insert(frames: &mut [AppControlFrame], group: u32) {
    // Rollback can have surviving siblings if presentation re-entered the
    // Runtime. Keep an existing selection; otherwise restore the invariant.
    if !direct_radios(frames, group).any(|frame| frame.kind.value() == Some(true)) {
        if let Some(first) = frames.iter_mut().find(|frame| {
            frame.parent_slot == Some(group)
                && matches!(frame.kind, AppControlKind::RadioButton { .. })
        }) {
            first.kind = AppControlKind::RadioButton { value: true };
        }
    }
}

fn group<'a>(
    state: &'a FigureState,
    runtime: &RuntimeContext,
    selection: &GraphicsPropertySelection,
    name: &'static str,
) -> BuiltinResult<&'a AppControlFrame> {
    let GraphicsReceiverKind::AppControl { slot, .. } = selection.receiver().kind() else {
        return Err(failure(name, "SelectedObject requires a live ButtonGroup"));
    };
    let control = HierarchyControl::at(state, runtime.local_identity(), slot, name)?;
    if control.frame.kind != AppControlKind::ButtonGroup
        || control.entry.class != runmat_types::standard::UI_BUTTON_GROUP
        || !control.entry.is_live_receiver(selection.receiver())
    {
        return Err(failure(name, "SelectedObject requires a live ButtonGroup"));
    }
    Ok(control.frame)
}

/// Recheck the entire affected live member set at the selected Figure's
/// publication fence. The renderer's slot numbers alone confer no authority.
pub(super) fn validate_members(
    state: &FigureState,
    runtime: &RuntimeContext,
    group_slot: u32,
    name: &'static str,
) -> BuiltinResult<()> {
    let owner = runtime.local_identity();
    let group = HierarchyControl::at(state, owner, group_slot, name)?;
    if group.frame.kind != AppControlKind::ButtonGroup
        || group.entry.class != runmat_types::standard::UI_BUTTON_GROUP
        || !group.entry.is_live_receiver(&group.entry.receiver)
    {
        return Err(failure(name, "classic radio group retired"));
    }
    for frame in direct_radios(state.figure.app_control_frames(), group_slot) {
        member(state, owner, frame, name)?;
    }
    Ok(())
}

fn member<'a>(
    state: &'a FigureState,
    owner: RuntimeContextLocalId,
    frame: &'a AppControlFrame,
    name: &'static str,
) -> BuiltinResult<HierarchyControl<'a>> {
    let member = HierarchyControl::from_frame(state, owner, frame, name)?;
    if member.entry.class != runmat_types::standard::UI_CONTROL
        || !member.entry.is_live_receiver(&member.entry.receiver)
    {
        return Err(failure(name, "classic radio group member retired"));
    }
    Ok(member)
}

pub(super) fn read(
    runtime: &RuntimeContext,
    work: &CoordinateWork<'_>,
    selection: &GraphicsPropertySelection,
    name: &'static str,
) -> BuiltinResult<Value> {
    let retained = {
        let guard = registry();
        let state = selection
            .validate(&guard)
            .map_err(|cause| map_figure_error(name, cause))?;
        let group = group(state, runtime, selection, name)?;
        let retained = direct_radios(state.figure.app_control_frames(), group.slot)
            .find(|frame| frame.kind.value() == Some(true))
            .map(|frame| {
                let member = member(state, runtime.local_identity(), frame, name)?;
                Ok::<_, RuntimeError>(member.entry.receiver_value.clone())
            })
            .transpose()?;
        retained
    };
    work.check()?;
    selection
        .ensure_current()
        .map_err(|cause| map_figure_error(name, cause))?;
    work.check_invocation()?;
    match retained {
        Some(token) => token
            .resolve_in_context(Some(runtime))
            .ok_or_else(|| failure(name, "selected classic radio retired")),
        None => discovery::empty_handles(name),
    }
}

pub(super) async fn assign(
    runtime: &RuntimeContext,
    work: &CoordinateWork<'_>,
    selection: &GraphicsPropertySelection,
    value: &Value,
    name: &'static str,
) -> BuiltinResult<()> {
    let invalid = || {
        failure(
            name,
            "SelectedObject requires a live direct classic radio in this ButtonGroup",
        )
    };
    let member = super::super::super::properties::select_graphics_property(value, name)?
        .ok_or_else(invalid)?;
    let GraphicsReceiverKind::AppControl { slot, .. } = member.receiver().kind() else {
        return Err(invalid());
    };
    if !selection
        .figure_receiver()
        .shares_lease(member.figure_receiver())
        || !selection.scene_lease().shares_lease(member.scene_lease())
    {
        return Err(invalid());
    }
    let group_slot = {
        let guard = registry();
        let state = selection
            .validate(&guard)
            .map_err(|cause| map_figure_error(name, cause))?;
        member
            .validate(&guard)
            .map_err(|cause| map_figure_error(name, cause))?;
        let group = group(state, runtime, selection, name)?;
        let radio = HierarchyControl::at(state, runtime.local_identity(), slot, name)?;
        if radio.frame.parent_slot != Some(group.slot)
            || !matches!(radio.frame.kind, AppControlKind::RadioButton { .. })
            || radio.entry.class != runmat_types::standard::UI_CONTROL
            || !radio.entry.is_live_receiver(member.receiver())
        {
            return Err(invalid());
        }
        group.slot
    };
    let defer = runtime.graphics_callback_mutation().is_some();
    let ((), updated) = update_frame(
        runtime,
        work,
        &member,
        name,
        |frame| {
            if frame.parent_slot != Some(group_slot)
                || !matches!(frame.kind, AppControlKind::RadioButton { .. })
            {
                return Err(invalid());
            }
            frame.kind = AppControlKind::RadioButton { value: true };
            Ok(())
        },
        defer,
    )?;
    complete_update(runtime, work, updated, defer).await
}
