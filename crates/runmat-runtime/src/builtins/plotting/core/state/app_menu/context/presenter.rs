//! Read-only selected host projection; no RuntimeContext or callable crosses
//! to the native window thread.

use super::*;
use crate::context::{
    GraphicsCallbackHostEvent, GraphicsCallbackKind, GraphicsCallbackResult,
    GraphicsCallbackRolePayload, RuntimeGraphicsCallbackQueue,
};
#[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
use runmat_plot::plots::app_geometry::ContextPopupResolver;
use runmat_plot::plots::app_geometry::{
    AppEditorReceipt, ContextPopup, ContextPopupAttachment, ContextPopupOpening,
    ContextPopupProjection, ContextPopupRequest, SecondaryTarget,
};
use std::sync::atomic::{AtomicBool, Ordering};

#[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
pub(crate) fn popup_resolver(queue: &RuntimeGraphicsCallbackQueue) -> Option<ContextPopupResolver> {
    let owner = queue.selected_owner()?;
    let closed = queue.host_admission_token();
    Some(Arc::new(move |click| {
        resolve_popup(owner, &closed, click, None, None)
    }))
}

#[cfg(all(feature = "plot-web", target_arch = "wasm32"))]
pub(crate) fn resolve_web_popup(
    queue: &RuntimeGraphicsCallbackQueue,
    click: runmat_plot::plots::app_geometry::PresentedContextTrigger,
    execution: Option<&crate::context::GraphicsCallbackExecutionIngress>,
    editor: Option<&AppEditorReceipt>,
) -> Option<ContextPopupRequest> {
    resolve_popup(
        queue.selected_owner()?,
        &queue.host_admission_token(),
        click,
        execution,
        editor,
    )
}

/// Input eligibility for the exact focused editor. This is only a display
/// hint; request and presentation still resolve the original painted hit.
#[cfg(all(feature = "plot-web", target_arch = "wasm32"))]
pub(crate) fn editor_context_available(
    runtime: &RuntimeContext,
    focus: &runmat_plot::plots::app_geometry::AppEditorFocus,
) -> bool {
    let owner = runtime.local_identity();
    let guard = registry();
    let Some(state) = live_frame(&guard, owner, focus.figure(), &focus.scene()) else {
        return false;
    };
    let Some(menu) = context_owner(&guard.plot_children, state, owner, focus.control())
        .ok()
        .and_then(|target| attached_menu(&guard.plot_children, state, target))
    else {
        return false;
    };
    state.app_menus.entry(menu).is_some_and(|entry| {
        entry.accepts_input()
            && entry.callback.as_ref().is_none_or(|action| {
                action.accepts_context_hit(state.figure.kind(), Some(focus.control()))
            })
            && state.app_menus.entries.iter().any(|item| {
                item.role == Role::Item
                    && item.fields.visible
                    && item.value.is_live()
                    && item.parent.shares_lease(menu)
            })
    })
}

fn resolve_popup(
    owner: RuntimeContextLocalId,
    closed: &Arc<AtomicBool>,
    click: runmat_plot::plots::app_geometry::PresentedContextTrigger,
    execution: Option<&crate::context::GraphicsCallbackExecutionIngress>,
    editor: Option<&AppEditorReceipt>,
) -> Option<ContextPopupRequest> {
    if closed.load(Ordering::Acquire)
        || !click.is_live()
        || editor.is_some_and(|editor| !click.matches_open_editor(editor))
    {
        return None;
    }
    let figure = click.figure().clone();
    let scene = click.scene().clone();
    let physical_axes = match click.target() {
        SecondaryTarget::Axes(index) => Some(index),
        _ => None,
    };
    let (attachment, ingress) = {
        let guard = registry();
        let state = live_frame(&guard, owner, &figure, &scene)?;
        let receiver = match click.target() {
            SecondaryTarget::Figure => figure.clone(),
            SecondaryTarget::Axes(index) => axes_context_recipient(state, index)?,
            SecondaryTarget::LineAxes(index) => {
                line_context_recipient(&guard.plot_children, state, index, click.painted_lines()?)?
            }
            SecondaryTarget::AppControl(slot) => state.app_controls.get(&slot)?.receiver.clone(),
            SecondaryTarget::AppEditor(control) => control,
            SecondaryTarget::UiTable(id) => state.ui_table_receivers.get(&id)?.receiver.clone(),
        };
        let target = GraphicsPropertySelection::capture_in_registry(receiver, &guard).ok()?;
        if !target.figure_receiver().shares_lease(&figure)
            || !target.scene_lease().shares_lease(&scene)
        {
            return None;
        }
        let menu = attached_menu(
            &guard.plot_children,
            state,
            context_owner(&guard.plot_children, state, owner, target.receiver()).ok()?,
        )?;
        let entry = state.app_menus.entry(menu)?;
        let ingress = match &entry.callback {
            Some(action)
                if action.accepts_opening_hit(
                    state,
                    target.receiver(),
                    click.interaction_coordinates(),
                ) =>
            {
                Some(action.ingress.clone())
            }
            Some(_) => return None, // No typed UI event for this exact host hit.
            None => None,
        };
        (
            ContextPopupAttachment {
                figure: figure.clone(),
                target: target.receiver().clone(),
                menu: menu.clone(),
                menu_slot: entry.slot,
            },
            ingress,
        )
    };
    if let Some(ingress) = ingress {
        let (anchor, gesture) = click.prepare_opening_for(attachment.clone(), editor)?;
        let ticket = ingress
            .request_app_gesture(
                GraphicsCallbackHostEvent {
                    figure: scene.figure(),
                    kind: GraphicsCallbackKind::ContextMenuOpening,
                    position: None,
                },
                GraphicsCallbackRolePayload::ContextMenuOpening {
                    figure: figure.clone(),
                    scene,
                    target: attachment.target.clone(),
                    context: attachment.menu.clone(),
                    interaction: gesture.context_interaction(),
                },
                gesture,
                closed,
                execution,
            )
            .map_err(|cause| {
                log::warn!("selected context opening refused: {:?}", cause.failure);
            })
            .ok()?;
        let closed = closed.clone();
        let retire_queued = ticket.queued_retirement();
        return Some(ContextPopupRequest::Opening(ContextPopupOpening::new(
            anchor,
            async move {
                let Ok(GraphicsCallbackResult::ContextMenuOpened(scene)) = ticket.await else {
                    return None;
                };
                current_projection(owner, figure, scene, attachment, physical_axes, closed)
            },
            retire_queued,
        )));
    }
    let projection = current_projection(
        owner,
        figure,
        scene,
        attachment.clone(),
        physical_axes,
        closed.clone(),
    )?;
    ContextPopup::from_presented_trigger(
        click,
        attachment,
        projection.rows,
        projection.attachment_matches,
    )
    .map(ContextPopupRequest::Ready)
}

fn current_projection(
    owner: RuntimeContextLocalId,
    figure: GraphicsReceiverRef,
    scene: GraphicsSceneLease,
    attachment: ContextPopupAttachment,
    physical_axes: Option<usize>,
    closed: Arc<AtomicBool>,
) -> Option<ContextPopupProjection> {
    if closed.load(Ordering::Acquire) {
        return None;
    }
    let rows = {
        let guard = registry();
        let state = live_frame(&guard, owner, &figure, &scene)?;
        if !same_axes_recipient(state, physical_axes, &attachment.target) {
            return None;
        }
        let target =
            GraphicsPropertySelection::capture_in_registry(attachment.target.clone(), &guard)
                .ok()?;
        if !opening_attachment_matches(
            &guard.plot_children,
            state,
            target.receiver(),
            &attachment.menu,
            true,
        ) {
            return None;
        }
        let projection = project_attachment(&guard.plot_children, state, owner, target).ok()??;
        if !projection.menu.shares_lease(&attachment.menu) {
            return None;
        }
        projection.rows
    };
    let exact_scene = scene.clone();
    Some(ContextPopupProjection {
        scene,
        rows,
        attachment_matches: Box::new(move || {
            if closed.load(Ordering::Acquire) {
                return false;
            }
            let guard = registry();
            live_frame(&guard, owner, &figure, &exact_scene)
                .filter(|state| same_axes_recipient(state, physical_axes, &attachment.target))
                .is_some_and(|state| {
                    opening_attachment_matches(
                        &guard.plot_children,
                        state,
                        &attachment.target,
                        &attachment.menu,
                        true,
                    )
                })
        }),
    })
}

fn same_axes_recipient(
    state: &FigureState,
    physical_axes: Option<usize>,
    receiver: &GraphicsReceiverRef,
) -> bool {
    physical_axes.is_none_or(|index| {
        axes_context_recipient(state, index).is_some_and(|current| current.shares_lease(receiver))
    })
}

fn live_frame<'a>(
    registry: &'a PlotRegistry,
    owner: RuntimeContextLocalId,
    figure: &GraphicsReceiverRef,
    scene: &GraphicsSceneLease,
) -> Option<&'a FigureState> {
    let GraphicsReceiverKind::Figure { figure: number } = figure.kind() else {
        return None;
    };
    registry
        .figures
        .get(&FigureHandle::from(number))
        .filter(|current| {
            current.control_owner == Some(owner)
                && current
                    .figure_receiver
                    .as_ref()
                    .is_some_and(|receiver| receiver.shares_lease(figure))
                && current.scene_lease.shares_lease(scene)
                && current.figure.visible
                && current.figure.geometry_source().is_none()
        })
}
