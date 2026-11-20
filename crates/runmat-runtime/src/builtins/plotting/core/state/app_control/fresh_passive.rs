//! Admit and publish an implicit Figure and its first controls as one scene.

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
    let ordinary_tabs = kind.has_tab_header() || kind == AppControlKind::Tab;
    if !(kind.has_styled_text()
        || kind.is_pressable()
        || kind == AppControlKind::GridLayout
        || ordinary_tabs)
        || (action.is_some() && !(kind.is_pressable() || kind.has_tab_header()))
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
    if ordinary_tabs && runtime.execution_assignment().is_some() {
        return Err(failure(name, "requires a foreground ordinary Figure owner"));
    }
    work.check()?;
    let service = runtime
        .service_ports()
        .require_fresh_app_figure_presentation(name)
        .map_err(crate::context::RuntimeCapabilityError::into_runtime_error)?
        .clone();
    let (mut figure, tag) = if ordinary_tabs {
        // The default tab containers use figure, not uifigure; stage the
        // ordinary plot state before asking the host to present the scene.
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
        prepare_control_entry(runtime, handle, kind, slot, false, properties, name)?;
    let mut state = FigureState::new_unowned(handle, Some(receiver), figure);
    state.tag = tag;
    if ordinary_tabs {
        state.ordinary_control_owner = Some(runtime.local_identity());
    }
    let group = if let Some(group) = group {
        let action = activation::prepare(runtime, group, None, name)?;
        let (_rooted_group, entry) = prepare_control_entry(
            runtime,
            handle,
            group,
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
    let bound = scene
        .retained_byte_upper_bound()
        .ok_or_else(|| failure(name, "fresh Figure retention overflowed"))?;
    let preparation = {
        let _scope = runtime.enter();
        service.prepare_fresh_app_figure(runtime, bound)?
    };
    let reservation = if let Some(mut preparation) = preparation {
        let reservation = runtime
            .cpu_cooperation()
            .await_cancellable(runtime.scope(std::future::poll_fn(|cx| {
                if let Err(error) = work.check() {
                    return std::task::Poll::Ready(Err(error));
                }
                preparation.as_mut().poll(cx)
            })))
            .await
            .map_err(|error| {
                failure(
                    name,
                    &format!("opening an app Figure was interrupted: {error}"),
                )
            })??;
        Some(reservation)
    } else {
        None
    };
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
    if let Some(action) = action {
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
