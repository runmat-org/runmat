//! Admit and publish an implicit Figure and its first controls as one scene.

use super::*;
use crate::builtins::plotting::state::provisional_figure::{
    prepare_app_surface, ProvisionalFigure,
};

#[cfg_attr(not(feature = "app-ui"), allow(dead_code))] // used by the app-ui constructors
pub(super) async fn create(
    runtime: &RuntimeContext,
    work: &CoordinateWork<'_>,
    prepared: PreparedControl,
    name: &'static str,
) -> BuiltinResult<RootedValue> {
    let PreparedControl {
        class,
        mut frame,
        properties,
        action,
        draft_action,
        input_actions,
        ..
    } = prepared;
    let kind = frame.kind;
    let ordinary_tabs = kind.has_tab_header() || kind == AppControlKind::Tab;
    let container = matches!(kind, AppControlKind::Panel | AppControlKind::ButtonGroup);
    let ordinary_figure = ordinary_tabs || container || class == runmat_types::standard::UI_CONTROL;
    let editor = kind.is_edit_field();
    if !(kind.has_styled_text()
        || kind.is_pressable()
        || kind == AppControlKind::GridLayout
        || ordinary_tabs
        || container
        || editor)
        // A classic text control keeps its Callback without a gesture.
        || (action.is_some()
            && !(kind.is_pressable()
                || kind.has_tab_header()
                || editor
                || class == runmat_types::standard::UI_CONTROL))
        || (draft_action.is_some() && kind != AppControlKind::TextEditField)
        || frame.parent_slot.is_some()
        || frame.grid_cell.is_some()
        || !frame.is_valid()
    {
        return Err(failure(
            name,
            "fresh Figure requires an admitted control or tab hierarchy",
        ));
    }
    if runtime.graphics_callback_mutation().is_some() {
        return Err(failure(
            name,
            "cannot open a fresh app Figure from a selected callback",
        ));
    }
    if ordinary_figure && runtime.execution_assignment().is_some() {
        return Err(failure(name, "requires a foreground ordinary Figure owner"));
    }
    work.check()?;
    let service = runtime
        .service_ports()
        .require_fresh_app_figure_presentation(name)
        .map_err(crate::context::RuntimeCapabilityError::into_runtime_error)?
        .clone();
    let (mut figure, tag) = if ordinary_figure {
        // Stage figure and its first child together before presenting them.
        (FigureState::blank(FigureKind::Plot), String::new())
    } else {
        super::super::super::properties::prepare_app_figure(
            crate::call::FunctionArgumentView::from_slice(&[]),
            name,
        )?
    };
    let group = (kind == AppControlKind::Tab).then(tabs::default_group_kind);
    let mut frames = Vec::with_capacity(1 + usize::from(group.is_some()));
    if let Some(group) = group {
        frames.push(AppControlFrame::defaults(0, group));
        frame.parent_slot = Some(0);
    }
    let slot = u32::from(group.is_some());
    frame.slot = slot;
    frames.push(frame);
    reconcile_tab_selection(&mut frames);
    figure
        .replace_app_control_frames(frames)
        .map_err(|detail| failure(name, detail))?;

    let (handle, receiver) = reserve_figure(name)?;
    let mut retirement = callbacks::retire_revoked_values_on_exit(Some(runtime));
    retirement.arm();
    let (rooted, entry) =
        prepare_control_entry(runtime, handle, class, slot, false, properties, name)?;
    let mut state = FigureState::new_unowned(handle, Some(receiver), figure);
    state.tag = tag;
    state.control_owner = FigureState::control_owner_for(runtime);
    #[cfg(any(test, feature = "app-ui"))]
    state.retain_app_figure_value(runtime, None, name)?;
    let group = if let Some(group) = group {
        let action = activation::prepare(runtime, group, None, name)?;
        let (_rooted_group, entry) = prepare_control_entry(
            runtime,
            handle,
            modern_class(group),
            0,
            false,
            ControlProperties::default(),
            name,
        )?;
        let receiver = entry.receiver.clone();
        state.app_controls.insert(0, entry);
        Some((receiver, action))
    } else {
        None
    };
    let child = entry.receiver.clone();
    state.app_controls.insert(slot, entry);
    let scene = ProvisionalFigure::scene_for_state(&state);
    let reservation = prepare_app_surface(runtime, service.as_ref(), &scene, work, name).await?;
    work.check()?;
    let pending = ProvisionalFigure::stage(runtime, service.as_ref(), scene, state, name, || {
        work.check()
    })?;
    let group_receiver = group
        .map(|(receiver, action)| {
            if let Some(action) = action {
                activation::install(runtime, receiver.clone(), action, name)?;
                work.check()?;
            }
            Ok::<_, RuntimeError>(receiver)
        })
        .transpose()?;
    for action in [action, draft_action]
        .into_iter()
        .flatten()
        .chain(input_actions)
    {
        activation::install(runtime, child.clone(), action, name)?;
        work.check()?;
    }
    pending.present_first_app_scene().await?;
    if let Some(reservation) = &reservation {
        work.check()?;
        reservation.check_presented(runtime, pending.scene().receiver())?;
    }
    pending.publish_if(
        || work.check(),
        |state| {
            state
                .app_controls
                .get(&slot)
                .is_some_and(|entry| entry.receiver.shares_lease(&child))
                && group_receiver.as_ref().is_none_or(|group| {
                    state
                        .app_controls
                        .get(&0)
                        .is_some_and(|entry| entry.receiver.shares_lease(group))
                })
        },
        || {
            if let Some(reservation) = reservation {
                reservation.commit();
            }
        },
    )?;
    Ok(rooted)
}
