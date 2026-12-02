//! Publish a prepared app axes in the exact parent scene.

use super::*;
use crate::builtins::plotting::coordinate_admission::CoordinateWork;
use crate::builtins::plotting::properties::AppAxesEdits;
use crate::context::{RuntimeContext, RuntimeGraphicsSceneProposal};
use crate::execution::RootedValue;
use runmat_value::Value;

pub(super) fn issue_axes(
    handle: FigureHandle,
    index: usize,
    builtin: &'static str,
) -> BuiltinResult<(GraphicsReceiverRef, runmat_value::GraphicsReceiverOwner)> {
    graphics_receiver::issue_axes_receiver(handle, index)
        .map_err(|error| map_figure_error(builtin, FigureError::from(error)))
}

pub(crate) fn create_app_axes(
    runtime: Option<&RuntimeContext>,
    parent: Option<SelectedAppFigure>,
    edits: AppAxesEdits,
    check: impl FnOnce() -> BuiltinResult<()>,
) -> BuiltinResult<RootedValue> {
    const BUILTIN: &str = "uiaxes";
    let Some(parent) = parent else {
        let mut figure = Figure::new_with_kind(FigureKind::Ui);
        let layout = edits.resolve_layout(figure.position)?;
        let index = figure.add_ui_axes();
        edits.apply(&mut figure, index, layout);
        figure.set_active_axes_index(index);
        return publish_app_figure(
            figure,
            String::new(),
            Default::default(),
            Some(index),
            runtime,
            BUILTIN,
            check,
        );
    };
    let handle = parent.selection().figure_handle();
    if parent.figure().app_grid_axes().next().is_some() {
        return Err(grid_axes_error(
            BUILTIN,
            "the selected grid axes scene cannot mix direct Figure axes",
        ));
    }
    let index = parent.figure().next_ui_axes_slot();
    let layout = edits.resolve_layout(parent.figure().position)?;

    let mut retirement = callbacks::retire_revoked_values_on_exit(runtime);
    let (receiver, owner) = issue_axes(handle, index, BUILTIN)?;
    let value = graphics_receiver::materialize_receiver_object(
        runmat_types::standard::UI_AXES,
        receiver.clone(),
    )
    .map_err(|error| plotting_error_with_source(BUILTIN, error.to_string(), error))?;
    let rooted = RootedValue::in_optional_context(value, runtime)?;
    let retained = callbacks::retain_value_in_context(runtime, rooted.value().clone(), BUILTIN)?;
    retirement.arm();

    let (figure, scene, revision, parent_receiver, replaced) = {
        let mut guard = registry();
        check()?;
        // Revalidate the original scene after rooting the output. A closed,
        // replaced or changed parent cannot receive this prepared child.
        let parent = parent.into_current(&guard, BUILTIN)?;
        let state = get_state_mut(&mut guard, handle);
        let allocated = state.figure.add_ui_axes();
        debug_assert_eq!(allocated, index);
        edits.apply(&mut state.figure, index, layout);
        state.figure.set_active_axes_index(index);
        let replaced = state.axes_receivers.insert(
            index,
            AxesReceiverEntry::with_value(receiver, owner, retained),
        );
        state.active_axes = index;
        state.reset_cycle(index);
        state.revision = state.revision.wrapping_add(1);
        let publication = (
            state.figure.clone(),
            state.scene_lease.clone(),
            state.revision,
            parent.figure_receiver().clone(),
            replaced,
        );
        guard.current = handle;
        publication
    };
    drop(replaced);
    notify_event(FigureEventView {
        handle,
        kind: FigureEventKind::Updated,
        revision: Some(revision),
        figure: Some(&figure),
        receiver: Some(&parent_receiver),
        scene: Some(&scene),
    });
    Ok(rooted)
}

/// Grid-backed axes use the real axes slot and stage the admitted scene on
/// the existing host. The following graphics flush measures its viewport.
pub(crate) fn create_grid_app_axes(
    runtime: &RuntimeContext,
    work: &CoordinateWork<'_>,
    parent: SelectedAppFigure,
    edits: AppAxesEdits,
) -> BuiltinResult<RootedValue> {
    use runmat_plot::plots::app_grid::AppGridPlacement;
    const NAME: &str = "uiaxes";
    let failure = |detail| grid_axes_error(NAME, detail);
    let parent_slot = parent
        .parent_slot()
        .ok_or_else(|| failure("requires an exact live grid parent"))?;
    let layout = edits.resolve_grid_layout()?;
    work.check()?;
    let handle = parent.selection().figure_handle();
    let source = parent.figure();
    let index = source.next_ui_axes_slot();
    let mut frames = source.app_control_frames().to_vec();
    let grid = frames
        .iter_mut()
        .find(|frame| frame.slot == parent_slot)
        .and_then(|frame| frame.grid.as_mut())
        .ok_or_else(|| failure("selected grid lost its layout"))?;
    let cell = grid
        .auto_place(app_control::grid::occupied_cells(source, parent_slot))
        .ok_or_else(|| failure("grid has no remaining track capacity"))?;
    let fresh = Figure::new_with_kind(FigureKind::Ui);
    // Quote the scene and spare growth of its existing axes storage before
    // making a full clone. The fresh Figure bounds the new default payload.
    let budget = (|| {
        source
            .app_control_proposal_bytes(&frames, frames.capacity())?
            .checked_add(source.retained_snapshot_bytes()?)?
            .checked_add(fresh.retained_snapshot_bytes()?)
    })()
    .ok_or_else(|| failure("grid axes scene retention overflowed"))?;
    let service = runtime
        .service_ports()
        .require_graphics_presentation(NAME)
        .map_err(crate::context::RuntimeCapabilityError::into_runtime_error)?;
    let proposal = RuntimeGraphicsSceneProposal::from_property(parent.selection(), source, budget)?;
    {
        let _entered = runtime.enter();
        service.admit_scene_update(&proposal)?;
    }
    work.check()?;
    let mut candidate = source.as_ref().clone();
    candidate
        .replace_app_control_frames(frames)
        .map_err(failure)?;
    let placed = candidate.add_ui_axes();
    debug_assert_eq!(placed, index);
    edits.apply(&mut candidate, index, layout);
    candidate
        .place_ui_axes_in_app_grid(index, AppGridPlacement { parent_slot, cell })
        .map_err(failure)?;
    candidate.set_active_axes_index(index);
    if candidate
        .retained_snapshot_bytes()
        .is_none_or(|actual| actual > budget)
    {
        return Err(failure(
            "materialized grid axes scene exceeds the admitted bound",
        ));
    }
    let (receiver, owner) = issue_axes(handle, index, NAME)?;
    let value = graphics_receiver::materialize_receiver_object(
        runmat_types::standard::UI_AXES,
        receiver.clone(),
    )
    .map_err(|error| plotting_error_with_source(NAME, error.to_string(), error))?;
    let rooted = RootedValue::in_optional_context(value, Some(runtime))?;
    let mut retirement = callbacks::retire_revoked_values_on_exit(Some(runtime));
    retirement.arm();
    let retained = callbacks::retain_value_in_context(Some(runtime), rooted.value().clone(), NAME)?;
    let layout = app_control::new_layout_entry(
        runtime,
        handle,
        runmat_value::GraphicsGridChild::UiAxes(index),
        NAME,
    )?;
    app_control::stage_successor_for_flush(
        runtime,
        work,
        service.as_ref(),
        parent.selection(),
        NAME,
    )?;
    work.check()?;
    let (scene, replaced) = {
        let mut guard = registry();
        let selection = parent.into_current(&guard, NAME)?;
        let state = selection
            .validate(&guard)
            .map_err(|cause| map_figure_error(NAME, cause))?;
        let mutation = app_control::admitted_mutation(runtime, &selection, state, NAME)?;
        let predecessor = state.scene_lease.clone();
        work.check_invocation()?;
        let state = get_state_mut(&mut guard, handle);
        let mut entry = AxesReceiverEntry::with_value(receiver, owner, retained);
        entry.layout = Some(layout);
        let replaced = state.axes_receivers.insert(index, entry);
        state.active_axes = index;
        state.reset_cycle(index);
        let scene = app_control::publish_with_successor(
            state,
            candidate,
            handle,
            selection.figure_receiver(),
            mutation,
            &predecessor,
        );
        guard.current = handle;
        (scene, replaced)
    };
    drop(replaced);
    app_control::notify_current(&scene);
    Ok(rooted)
}

fn grid_axes_error(name: &'static str, detail: &'static str) -> RuntimeError {
    crate::builtins::plotting::plotting_error(name, format!("{name}: {detail}"))
}

pub(super) fn grid_child_value<'a>(
    state: &'a FigureState,
    index: usize,
    runtime: &RuntimeContext,
    name: &'static str,
) -> BuiltinResult<(&'a GraphicsReceiverRef, &'a callbacks::GraphicsValueToken)> {
    let receiver = state
        .axes_receivers
        .get(&index)
        .filter(|entry| {
            entry.layout.is_some() && state.figure.axes_app_grid_placement(index).is_some()
        })
        .ok_or_else(|| grid_axes_error(name, "selected app grid axes retired"))?;
    let value = receiver
        .value
        .as_ref()
        .filter(|value| value.is_visible_to(Some(runtime)))
        .ok_or_else(|| grid_axes_error(name, "grid axes belongs to another or retired Runtime"))?;
    Ok((&receiver.receiver, value))
}

/// A UIAxes placed directly in its figure (not in a grid), visible to this
/// Runtime.
fn placed_child_value(
    state: &FigureState,
    index: usize,
    runtime: &RuntimeContext,
    name: &'static str,
) -> BuiltinResult<()> {
    state
        .axes_receivers
        .get(&index)
        .filter(|entry| state.figure.axes_metadata(index).is_some() && entry.layout.is_none())
        .and_then(|entry| entry.value.as_ref())
        .filter(|value| value.is_visible_to(Some(runtime)))
        .map(|_| ())
        .ok_or_else(|| grid_axes_error(name, "UIAxes belongs to another or retired Runtime"))
}

pub(super) fn layout_cell_in_state(
    state: &FigureState,
    index: usize,
    receiver: &GraphicsReceiverRef,
) -> Option<runmat_plot::plots::app_grid::GridCell> {
    let child = state.axes_receivers.get(&index)?;
    let layout = child.layout.as_ref()?;
    if !layout.receiver.shares_lease(receiver) || !layout.value.is_live() {
        return None;
    }
    let placement = state.figure.axes_app_grid_placement(index)?;
    let parent = state.app_controls.get(&placement.parent_slot)?;
    if !parent.is_live_receiver(&parent.receiver)
        || !child.value.as_ref()?.belongs_to_owner(parent.owner)
    {
        return None;
    }
    let grid = state
        .figure
        .app_control_frames()
        .iter()
        .find(|frame| frame.slot == placement.parent_slot)?
        .grid
        .as_ref()?;
    grid.contains(placement.cell).then_some(placement.cell)
}

pub(crate) fn owns_grid_layout(
    selection: &GraphicsPropertySelection,
    name: &'static str,
) -> BuiltinResult<bool> {
    let GraphicsReceiverKind::Axes { index, .. } = selection.receiver().kind() else {
        return Ok(false);
    };
    let guard = registry();
    let state = selection
        .validate(&guard)
        .map_err(|cause| map_figure_error(name, cause))?;
    Ok(state.figure.axes_app_grid_placement(index).is_some())
}

pub(crate) fn read_grid_property(
    runtime: Option<&RuntimeContext>,
    selection: &GraphicsPropertySelection,
    property: &str,
    name: &'static str,
) -> BuiltinResult<Value> {
    let fail = |detail| grid_axes_error(name, detail);
    let runtime = runtime.ok_or_else(|| fail("requires the original grid axes runtime"))?;
    let work = CoordinateWork::admit(Some(runtime), name)?;
    let GraphicsReceiverKind::Axes { index, .. } = selection.receiver().kind() else {
        return Err(fail("requires exact grid axes"));
    };
    let (value, units) = {
        let guard = registry();
        let state = selection
            .validate(&guard)
            .map_err(|cause| map_figure_error(name, cause))?;
        grid_child_value(state, index, runtime, name)?;
        let placement = state
            .figure
            .axes_app_grid_placement(index)
            .expect("selected grid");
        let layout = state.axes_receivers[&index]
            .layout
            .as_ref()
            .filter(|entry| layout_cell_in_state(state, index, &entry.receiver).is_some())
            .ok_or_else(|| fail("grid axes layout retired"))?;
        let value = match property {
            "layout" => Some(layout.value.clone()),
            "parent" => Some(
                state.app_controls[&placement.parent_slot]
                    .receiver_value
                    .clone(),
            ),
            _ => None,
        };
        let units = runmat_plot::plots::figure::AxesPositionUnits::parse(
            &state
                .figure
                .axes_metadata(index)
                .expect("selected grid axes")
                .units,
        );
        (value, units)
    };
    let value = if let Some(token) = value {
        token
            .resolve_in_context(Some(runtime))
            .ok_or_else(|| fail("grid axes property retired"))?
    } else {
        work.check()?;
        let geometry = runtime
            .service_ports()
            .require_graphics_presentation(name)
            .map_err(crate::context::RuntimeCapabilityError::into_runtime_error)?
            .presented_grid_axes_geometry(
                runtime,
                selection.figure_receiver(),
                selection.scene_lease(),
                index,
            )?
            .ok_or_else(|| fail("grid axes geometry needs a measured selected viewport"))?;
        let bounds = if property == "innerposition" {
            geometry.inner_position
        } else {
            geometry.position
        };
        let units =
            units.ok_or_else(|| fail("character units require host control-font metrics"))?;
        let bounds = runmat_plot::plots::figure::AxesPositionUnits::Pixels
            .convert(bounds, units, geometry.parent_size)
            .ok_or_else(|| {
                fail("grid axes geometry cannot be represented in the requested Units")
            })?;
        Tensor::new(bounds.to_vec(), vec![1, 4])
            .map(Value::Tensor)
            .map_err(|_| fail("grid axes position could not be materialized"))?
    };
    work.check()?;
    selection
        .ensure_current()
        .map_err(|cause| map_figure_error(name, cause))?;
    Ok(value)
}

/// InnerPosition (or, under PositionConstraint 'innerposition', OuterPosition)
/// of a UIAxes outside a grid, measured by the host in the axes Units. When
/// the current scene has no measured frame yet, the scene is presented first
/// (without running callbacks) and the read is taken from that frame.
pub(crate) async fn read_measured_position(
    runtime: Option<&RuntimeContext>,
    selection: &GraphicsPropertySelection,
    inner: bool,
    name: &'static str,
) -> BuiltinResult<Value> {
    let fail = |detail| grid_axes_error(name, detail);
    let runtime = runtime.ok_or_else(|| fail("requires the original axes runtime"))?;
    if let Some(value) = measured_position(runtime, selection, inner, name)? {
        return Ok(value);
    }
    crate::builtins::plotting::drawnow::present_without_callbacks(runtime, name).await?;
    measured_position(runtime, selection, inner, name)?
        .ok_or_else(|| fail("axes geometry needs a measured selected viewport"))
}

fn measured_position(
    runtime: &RuntimeContext,
    selection: &GraphicsPropertySelection,
    inner: bool,
    name: &'static str,
) -> BuiltinResult<Option<Value>> {
    let fail = |detail| grid_axes_error(name, detail);
    let work = CoordinateWork::admit(Some(runtime), name)?;
    let GraphicsReceiverKind::Axes { index, .. } = selection.receiver().kind() else {
        return Err(fail("requires exact axes"));
    };
    let units = {
        let guard = registry();
        let state = selection
            .validate(&guard)
            .map_err(|cause| map_figure_error(name, cause))?;
        let meta = state.figure.axes_metadata(index).expect("selected axes");
        runmat_plot::plots::figure::AxesPositionUnits::parse(&meta.units)
    };
    work.check()?;
    let geometry = runtime
        .service_ports()
        .require_graphics_presentation(name)
        .map_err(crate::context::RuntimeCapabilityError::into_runtime_error)?
        .presented_grid_axes_geometry(
            runtime,
            selection.figure_receiver(),
            selection.scene_lease(),
            index,
        )?;
    let Some(geometry) = geometry else {
        return Ok(None);
    };
    let bounds = if inner {
        geometry.inner_position
    } else {
        geometry.position
    };
    let units = units.ok_or_else(|| fail("character units require host control-font metrics"))?;
    let bounds = runmat_plot::plots::figure::AxesPositionUnits::Pixels
        .convert(bounds, units, geometry.parent_size)
        .ok_or_else(|| fail("axes geometry cannot be represented in the requested Units"))?;
    work.check()?;
    selection
        .ensure_current()
        .map_err(|cause| map_figure_error(name, cause))?;
    Tensor::new(bounds.to_vec(), vec![1, 4])
        .map(|tensor| Some(Value::Tensor(tensor)))
        .map_err(|_| fail("axes position could not be materialized"))
}

pub(crate) fn reaccept_layout(
    runtime: Option<&RuntimeContext>,
    axes: &GraphicsPropertySelection,
    value: &Value,
    name: &'static str,
) -> BuiltinResult<()> {
    let fail = || grid_axes_error(name, "requires this axes' exact layout-options receiver");
    let runtime = runtime.ok_or_else(fail)?;
    let work = CoordinateWork::admit(Some(runtime), name)?;
    let GraphicsReceiverKind::Axes { index, .. } = axes.receiver().kind() else {
        return Err(fail());
    };
    let layout =
        super::super::properties::select_graphics_property(value, name)?.ok_or_else(fail)?;
    {
        let guard = registry();
        let state = axes
            .validate(&guard)
            .map_err(|cause| map_figure_error(name, cause))?;
        grid_child_value(state, index, runtime, name)?;
        if !axes
            .figure_receiver()
            .shares_lease(layout.figure_receiver())
            || layout_cell_in_state(state, index, layout.receiver()).is_none()
        {
            return Err(fail());
        }
        layout
            .validate(&guard)
            .map_err(|cause| map_figure_error(name, cause))?;
    }
    work.check()?;
    axes.ensure_current()
        .map_err(|cause| map_figure_error(name, cause))
}

pub(super) async fn assign_grid_axes(
    runtime: &RuntimeContext,
    work: &CoordinateWork<'_>,
    selection: &GraphicsPropertySelection,
    index: usize,
    row: Option<[u8; 2]>,
    column: Option<[u8; 2]>,
    name: &'static str,
) -> BuiltinResult<()> {
    update_grid_placement(runtime, work, selection, index, None, row, column, name).await
}

pub(crate) async fn reparent_grid_axes(
    runtime: Option<&RuntimeContext>,
    selection: &GraphicsPropertySelection,
    index: usize,
    parent: &Value,
    name: &'static str,
) -> BuiltinResult<()> {
    let fail = |detail| grid_axes_error(name, detail);
    let runtime = runtime.ok_or_else(|| fail("requires the original grid axes Runtime"))?;
    let work = CoordinateWork::admit(Some(runtime), name)?;
    let parent = super::super::properties::select_graphics_property(parent, name)?
        .ok_or_else(|| fail("Parent requires a live GridLayout in this Figure"))?;
    let parent = SelectedAppFigure::capture_grid_child(parent, runtime, name)?;
    if !selection
        .figure_receiver()
        .shares_lease(parent.selection().figure_receiver())
    {
        return Err(fail("Parent cannot move grid axes to another Figure"));
    }
    update_grid_placement(
        runtime,
        &work,
        selection,
        index,
        Some(parent),
        None,
        None,
        name,
    )
    .await
}

async fn update_grid_placement(
    runtime: &RuntimeContext,
    work: &CoordinateWork<'_>,
    selection: &GraphicsPropertySelection,
    index: usize,
    parent: Option<SelectedAppFigure>,
    row: Option<[u8; 2]>,
    column: Option<[u8; 2]>,
    name: &'static str,
) -> BuiltinResult<()> {
    let fail = |detail| grid_axes_error(name, detail);
    let (source, before) = {
        let guard = registry();
        let state = selection
            .validate(&guard)
            .map_err(|cause| map_figure_error(name, cause))?;
        grid_child_value(state, index, runtime, name)?;
        (
            state.figure.snapshot(),
            state
                .figure
                .axes_app_grid_placement(index)
                .expect("live grid axes"),
        )
    };
    let mut placement = before;
    work.check()?;
    let mut frames = None;
    if let Some(parent) = &parent {
        if !FigureOwner::ptr_eq(&source, parent.figure()) {
            return Err(fail("selected grid axes scene changed"));
        }
        let slot = parent
            .parent_slot()
            .ok_or_else(|| fail("Parent requires a live GridLayout in this Figure"))?;
        if slot != before.parent_slot {
            use runmat_value::GraphicsGridChild::UiAxes;
            let mut proposed = source.app_control_frames().to_vec();
            for frame in &mut proposed {
                if frame.slot == before.parent_slot {
                    frame
                        .grid_child_order
                        .retain(|child| *child != UiAxes(index));
                } else if frame.slot == slot {
                    let grid = frame
                        .grid
                        .as_mut()
                        .ok_or_else(|| fail("selected grid lost its layout"))?;
                    placement.cell = grid
                        .auto_place(app_control::grid::occupied_cells(&source, slot))
                        .ok_or_else(|| fail("grid has no remaining track capacity"))?;
                    frame.grid_child_order =
                        runmat_plot::plots::app_control::grid_children_in_paint_order(
                            source.app_control_frames(),
                            source.ui_tables(),
                            source.app_grid_axes(),
                            slot,
                        );
                    frame.grid_child_order.push(UiAxes(index));
                }
            }
            placement.parent_slot = slot;
            frames = Some(proposed);
        }
    }
    if let Some(row) = row {
        placement.cell.row = row;
    }
    if let Some(column) = column {
        placement.cell.column = column;
    }
    work.check()?;
    if before == placement {
        let guard = registry();
        if let Some(parent) = parent {
            parent.into_current(&guard, name)?;
        }
        selection
            .validate(&guard)
            .map_err(|cause| map_figure_error(name, cause))?;
        return work.check_invocation();
    }
    let service = runtime
        .service_ports()
        .require_graphics_presentation(name)
        .map_err(crate::context::RuntimeCapabilityError::into_runtime_error)?
        .clone();
    let budget = match &frames {
        Some(frames) => source.app_control_proposal_bytes(frames, frames.capacity()),
        None => source.retained_snapshot_bytes(),
    }
    .ok_or_else(|| fail("scene retention overflowed"))?;
    let proposal = RuntimeGraphicsSceneProposal::from_property(selection, &source, budget)?;
    {
        let _entered = runtime.enter();
        service.admit_scene_update(&proposal)?;
    }
    work.check()?;
    let mut candidate = source.as_ref().clone();
    if let Some(frames) = frames {
        candidate.replace_app_control_frames(frames).map_err(fail)?;
    }
    candidate
        .place_ui_axes_in_app_grid(index, placement)
        .map_err(fail)?;
    if candidate
        .retained_snapshot_bytes()
        .is_none_or(|actual| actual > budget)
    {
        return Err(fail(
            "materialized grid axes scene exceeds the admitted bound",
        ));
    }
    let mut retirement = callbacks::retire_revoked_values_on_exit(Some(runtime));
    let layout = if placement.parent_slot != before.parent_slot {
        retirement.arm();
        Some(app_control::new_layout_entry(
            runtime,
            selection.figure_handle(),
            runmat_value::GraphicsGridChild::UiAxes(index),
            name,
        )?)
    } else {
        None
    };
    let defer = runtime.graphics_callback_mutation().is_some();
    if defer {
        app_control::stage_successor_for_flush(runtime, work, service.as_ref(), selection, name)?;
    }
    work.check()?;
    let (scene, retired_layout) = {
        let mut guard = registry();
        if let Some(parent) = parent {
            parent.into_current(&guard, name)?;
        }
        let state = selection
            .validate(&guard)
            .map_err(|cause| map_figure_error(name, cause))?;
        grid_child_value(state, index, runtime, name)?;
        if !FigureOwner::ptr_eq(&source, &state.figure.snapshot()) {
            return Err(fail("selected grid axes scene changed"));
        }
        #[cfg(any(test, feature = "app-ui"))]
        if !app_control::lifecycle::admits_live_control_mutation(state, placement.parent_slot)
            || !app_control::lifecycle::admits_live_control_mutation(state, before.parent_slot)
        {
            return Err(fail("grid axes parent is reserved for deletion"));
        }
        let predecessor = state.scene_lease.clone();
        let mutation = app_control::admitted_mutation(runtime, selection, state, name)?;
        let handle = selection.figure_handle();
        work.check_invocation()?;
        let state = get_state_mut(&mut guard, handle);
        let retired_layout = layout.and_then(|layout| {
            state
                .axes_receivers
                .get_mut(&index)
                .expect("validated retained grid axes")
                .layout
                .replace(layout)
        });
        let scene = app_control::publish_with_successor(
            state,
            candidate,
            handle,
            selection.figure_receiver(),
            mutation,
            &predecessor,
        );
        (scene, retired_layout)
    };
    drop(retired_layout);
    app_control::complete_update(runtime, work, Some((service, scene)), defer).await
}

pub(super) fn grid_children_to_retire(figure: &Figure, controls: &[u32]) -> Vec<usize> {
    figure
        .app_grid_axes()
        .filter_map(|(index, placement)| controls.contains(&placement.parent_slot).then_some(index))
        .collect()
}

pub(crate) async fn try_delete(
    runtime: Option<&RuntimeContext>,
    value: &Value,
) -> BuiltinResult<bool> {
    const NAME: &str = "delete";
    let Value::HandleObject(handle) = value else {
        return Ok(false);
    };
    if handle.class_name != runmat_types::standard::UI_AXES {
        return Ok(false);
    }
    let Some(selection) = super::super::properties::select_graphics_property(value, NAME)? else {
        return Ok(false);
    };
    let GraphicsReceiverKind::Axes { index, .. } = selection.receiver().kind() else {
        return Ok(false);
    };
    if let Some(runtime) = runtime {
        super::axes_language::run_lifecycle(runtime, &selection, false, NAME).await?;
    }
    // A UIAxes in a grid or placed directly in the figure: both retire the
    // axes from the scene so the host stops drawing it.
    let grid = owns_grid_layout(&selection, NAME)?;
    let fail = |detail| grid_axes_error(NAME, detail);
    let runtime = runtime.ok_or_else(|| fail("requires the original UIAxes Runtime"))?;
    let owned = |state: &FigureState| -> BuiltinResult<()> {
        if grid {
            grid_child_value(state, index, runtime, NAME).map(|_| ())
        } else {
            placed_child_value(state, index, runtime, NAME)
        }
    };
    let work = CoordinateWork::admit(Some(runtime), NAME)?;
    let source = {
        let guard = registry();
        let state = selection
            .validate(&guard)
            .map_err(|cause| map_figure_error(NAME, cause))?;
        owned(state)?;
        state.figure.snapshot()
    };
    let service = runtime
        .service_ports()
        .require_graphics_presentation(NAME)
        .map_err(crate::context::RuntimeCapabilityError::into_runtime_error)?
        .clone();
    let budget = source
        .retained_snapshot_bytes()
        .ok_or_else(|| fail("scene retention overflowed"))?;
    let proposal = RuntimeGraphicsSceneProposal::from_property(&selection, &source, budget)?;
    {
        let _entered = runtime.enter();
        service.admit_scene_update(&proposal)?;
    }
    work.check()?;
    let mut candidate = source.as_ref().clone();
    candidate.retire_axes(index);
    let defer = runtime.graphics_callback_mutation().is_some();
    if defer {
        app_control::stage_successor_for_flush(runtime, &work, service.as_ref(), &selection, NAME)?;
    }
    work.check()?;
    let mut retirement = callbacks::retire_revoked_values_on_exit(Some(runtime));
    let scene = {
        let mut guard = registry();
        let state = selection
            .validate(&guard)
            .map_err(|cause| map_figure_error(NAME, cause))?;
        owned(state)?;
        if !FigureOwner::ptr_eq(&source, &state.figure.snapshot()) {
            return Err(fail("selected UIAxes scene changed"));
        }
        let predecessor = state.scene_lease.clone();
        let mutation = app_control::admitted_mutation(runtime, &selection, state, NAME)?;
        let figure = selection.figure_handle();
        work.check_invocation()?;
        retirement.arm();
        super::clear_axes::retire_registered_axes(&mut guard, figure, &[index]);
        let state = get_state_mut(&mut guard, figure);
        state.active_axes = candidate.active_axes_index;
        app_control::publish_with_successor(
            state,
            candidate,
            figure,
            selection.figure_receiver(),
            mutation,
            &predecessor,
        )
    };
    app_control::complete_update(runtime, &work, Some((service, scene)), defer).await?;
    Ok(true)
}
