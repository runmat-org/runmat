//! Tab selection belongs to the same Figure mutation as its visible contents.

use super::*;

#[cfg_attr(not(feature = "app-ui"), allow(dead_code))] // used by the app-ui constructors
pub(super) fn default_group_kind() -> AppControlKind {
    AppControlKind::TabGroup {
        location: runmat_plot::plots::app_control::TabLocation::Top,
        selected_slot: None,
    }
}

/// Capture a real parent from the current hierarchy. The reference does not
/// specify the precedence of several candidate groups; never select one by
/// HashMap order or use a hidden, foreign, or replay-only group as authority.
#[cfg_attr(not(feature = "app-ui"), allow(dead_code))] // used by the app-ui constructors
pub(super) fn implicit_parent(
    runtime: &RuntimeContext,
    kind: AppControlKind,
    name: &'static str,
) -> BuiltinResult<Option<SelectedAppFigure>> {
    let selection = {
        let guard = registry();
        let receiver = if kind.has_tab_header() {
            guard
                .figures
                .get(&guard.current)
                .map(|state| {
                    state
                        .figure_receiver
                        .clone()
                        .ok_or_else(|| failure(name, "current Figure has no admitted receiver"))
                })
                .transpose()?
        } else {
            let mut groups = guard.figures.iter().flat_map(|(figure, state)| {
                state
                    .figure
                    .app_control_frames()
                    .iter()
                    .filter(|frame| frame.kind.has_tab_header())
                    .map(move |frame| (*figure, state, frame))
            });
            if let Some((figure, state, frame)) = groups.next() {
                if groups.next().is_some() || figure != guard.current || frame.parent_slot.is_some()
                {
                    return Err(failure(name, "provide an explicit live tab group"));
                }
                let group =
                    HierarchyControl::from_frame(state, runtime.local_identity(), frame, name)?;
                if !discovery::HandleDiscovery::selected(&guard, runtime).includes(group.entry) {
                    return Err(failure(name, "provide an explicit live tab group"));
                }
                Some(group.entry.receiver.clone())
            } else {
                None
            }
        };
        receiver
            .map(|receiver| GraphicsPropertySelection::capture_in_registry(receiver, &guard))
            .transpose()
            .map_err(|error| map_figure_error(name, error))?
    };
    selection
        .map(|selection| SelectedAppFigure::capture_child_parent(selection, runtime, kind, name))
        .transpose()
}

pub(super) fn read(
    selection: &GraphicsPropertySelection,
    frame: &AppControlFrame,
    property: &str,
    name: &'static str,
) -> BuiltinResult<Value> {
    match frame.kind {
        AppControlKind::TabGroup {
            location,
            selected_slot,
        } => match property {
            "type" => Ok(Value::CharArray(runmat_value::CharArray::new_row(
                "uitabgroup",
            ))),
            "tablocation" => Ok(Value::CharArray(runmat_value::CharArray::new_row(
                location.as_str(),
            ))),
            "innerposition" => position(location.regions(frame.position).body, name),
            "selectedtab" => {
                let receiver = {
                    let guard = registry();
                    let state = selection
                        .validate(&guard)
                        .map_err(|error| map_figure_error(name, error))?;
                    selected_slot
                        .map(|slot| {
                            state
                                .app_controls
                                .get(&slot)
                                .map(|entry| entry.receiver.clone())
                                .ok_or_else(|| failure(name, "selected tab retired"))
                        })
                        .transpose()?
                };
                tab_value(receiver.as_ref(), name)
            }
            _ => Err(failure(name, "unsupported tab group property")),
        },
        AppControlKind::Tab if property == "type" => {
            Ok(Value::CharArray(runmat_value::CharArray::new_row("uitab")))
        }
        AppControlKind::Tab
            if matches!(property, "position" | "innerposition" | "outerposition") =>
        {
            let guard = registry();
            let state = selection
                .validate(&guard)
                .map_err(|error| map_figure_error(name, error))?;
            let group = frame
                .parent_slot
                .and_then(|slot| {
                    state
                        .figure
                        .app_control_frames()
                        .iter()
                        .find(|frame| frame.slot == slot)
                })
                .ok_or_else(|| failure(name, "tab group retired"))?;
            if group.grid_cell.is_some() {
                return Err(failure(
                    name,
                    "grid-managed geometry needs a measured selected viewport",
                ));
            }
            let AppControlKind::TabGroup { location, .. } = group.kind else {
                return Err(failure(name, "tab parent is not a tab group"));
            };
            let [_, _, width, height] = location.regions(group.position).body;
            drop(guard);
            position([0.0, 0.0, width, height], name)
        }
        _ => Err(failure(name, "unsupported tab property")),
    }
}

/// A tab's Position, InnerPosition and OuterPosition, and a tab group's
/// InnerPosition, in the control's Units (R2026a Tab and TabGroup pages).
/// A tab's normalized position is relative to its group's body. `None` for
/// other properties and for pixel Units (read by [`read`]).
pub(super) fn read_in_units(
    selection: &GraphicsPropertySelection,
    frame: &AppControlFrame,
    units: super::classic::Units,
    parent_size: [f64; 2],
    property: &str,
    name: &'static str,
) -> BuiltinResult<Option<Value>> {
    let property = property.to_ascii_lowercase();
    let applies = match frame.kind {
        AppControlKind::Tab => {
            matches!(
                property.as_str(),
                "position" | "innerposition" | "outerposition"
            )
        }
        AppControlKind::TabGroup { .. } => property == "innerposition",
        _ => false,
    };
    if !applies || units == super::classic::Units::Pixels {
        return Ok(None);
    }
    let rect: [f64; 4] =
        super::language::numeric_row(&read(selection, frame, &property, name)?, name)?;
    let reference = if frame.kind == AppControlKind::Tab {
        [rect[2], rect[3]]
    } else {
        parent_size
    };
    position(units.pixels_in_units(rect, reference), name).map(Some)
}

fn position(value: [f64; 4], name: &'static str) -> BuiltinResult<Value> {
    Tensor::new(value.to_vec(), vec![1, 4])
        .map(Value::Tensor)
        .map_err(|_| failure(name, "cannot read tab position"))
}

pub(super) fn tab_value(
    receiver: Option<&GraphicsReceiverRef>,
    name: &'static str,
) -> BuiltinResult<Value> {
    if let Some(receiver) = receiver {
        graphics_receiver::graphics_receiver_object(receiver.clone())
            .map_err(|source| plotting_error_with_source(name, source.to_string(), source))?
            .ok_or_else(|| failure(name, "tab retired before readback"))
    } else {
        Tensor::new(Vec::new(), vec![0, 0])
            .map(Value::Tensor)
            .map_err(|_| failure(name, "cannot read empty tab selection"))
    }
}

pub(super) struct TabChange {
    pub(super) old: Option<GraphicsReceiverRef>,
    pub(super) new: GraphicsReceiverRef,
}

pub(super) async fn assign(
    runtime: &RuntimeContext,
    work: &CoordinateWork<'_>,
    group: &GraphicsPropertySelection,
    value: &Value,
    name: &'static str,
) -> BuiltinResult<()> {
    let tab = super::super::super::properties::select_graphics_property(value, name)?
        .ok_or_else(|| failure(name, "SelectedTab must be a live tab in this group"))?;
    let defer = runtime.graphics_callback_mutation().is_some();
    if let Some((_, (service, scene))) = select(runtime, work, group, tab.receiver(), defer, name)?
    {
        let mut correction = RepaintOnDrop {
            runtime,
            parent: Some(scene.receiver.clone()),
        };
        if !defer {
            present(runtime, service.as_ref(), &scene).await?;
            work.check()?;
        }
        let _ = correction.parent.take();
        notify_current(&scene);
    }
    Ok(())
}

/// Authenticate the group and requested tab together on one selected scene.
/// Numeric coordinates from a host click are never used to mint either lease.
pub(super) fn select(
    runtime: &RuntimeContext,
    work: &CoordinateWork<'_>,
    group: &GraphicsPropertySelection,
    tab: &GraphicsReceiverRef,
    defer: bool,
    name: &'static str,
) -> BuiltinResult<Option<(TabChange, UpdatedFrame)>> {
    let (requested, previous, group_kind) = {
        let guard = registry();
        let state = group
            .validate(&guard)
            .map_err(|error| map_figure_error(name, error))?;
        let group_slot = owned_slot(runtime, group, state, name)?;
        let (group_frame, tab_frame) =
            pair(state, group.figure_handle().as_u32(), group.receiver(), tab)
                .ok_or_else(|| failure(name, "SelectedTab must be a live tab in this group"))?;
        if state.app_controls[&tab_frame.slot].owner != runtime.local_identity()
            || group_frame.slot != group_slot
        {
            return Err(failure(name, "tab belongs to another runtime"));
        }
        let previous = group_frame
            .kind
            .selected_tab()
            .map(|slot| {
                state
                    .app_controls
                    .get(&slot)
                    .map(|entry| entry.receiver.clone())
                    .ok_or_else(|| failure(name, "previous tab retired"))
            })
            .transpose()?;
        (tab_frame.slot, previous, group_frame.kind)
    };
    if group_kind.selected_tab() == Some(requested) {
        work.check()?;
        return Ok(None);
    }
    let (_, update) = update_frame(
        runtime,
        work,
        group,
        name,
        |frame| {
            if frame.kind != group_kind {
                return Err(failure(name, "tab group changed during selection"));
            }
            let AppControlKind::TabGroup { location, .. } = frame.kind else {
                return Err(failure(
                    name,
                    "SelectedTab is only available on a tab group",
                ));
            };
            frame.kind = AppControlKind::TabGroup {
                location,
                selected_slot: Some(requested),
            };
            Ok(())
        },
        defer,
    )?;
    Ok(update.map(|update| {
        (
            TabChange {
                old: previous,
                new: tab.clone(),
            },
            update,
        )
    }))
}

pub(super) fn pair<'a>(
    state: &'a FigureState,
    figure_id: u32,
    group: &GraphicsReceiverRef,
    tab: &GraphicsReceiverRef,
) -> Option<(&'a AppControlFrame, &'a AppControlFrame)> {
    let slot = |receiver: &GraphicsReceiverRef| {
        let GraphicsReceiverKind::AppControl { figure, slot } = receiver.kind() else {
            return None;
        };
        (figure == figure_id
            && state
                .app_controls
                .get(&slot)
                .is_some_and(|entry| entry.receiver.shares_lease(receiver)))
        .then_some(slot)
    };
    let group_slot = slot(group)?;
    let tab_slot = slot(tab)?;
    if state.app_controls[&group_slot].owner != state.app_controls[&tab_slot].owner {
        return None;
    }
    let frames = state.figure.app_control_frames();
    let group = frames
        .iter()
        .find(|frame| frame.slot == group_slot && frame.kind.has_tab_header())?;
    let tab = frames.iter().find(|frame| {
        frame.slot == tab_slot
            && frame.parent_slot == Some(group_slot)
            && frame.kind == AppControlKind::Tab
    })?;
    Some((group, tab))
}
