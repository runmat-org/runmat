//! Live app-table child; the renderer retains only its bounded display frame.

use super::callbacks::{
    retain_value_in_context, retire_revoked_values_on_exit, GraphicsValueToken,
};
use super::*;
use crate::builtins::plotting::coordinate_admission::terminal;
pub(crate) use crate::builtins::plotting::coordinate_admission::CoordinateWork;
use crate::context::{
    RuntimeContext, RuntimeGraphicsPresentationService, RuntimeGraphicsScene,
    RuntimeGraphicsSceneProposal,
};
use crate::execution::RootedValue;
use runmat_plot::plots::app_grid::GridCell;
use runmat_plot::plots::figure::{UiTableGridPlacement, UiTablePresentation};
use runmat_value::Value;

const BUILTIN: &str = "uitable";

// The live table owns the style transaction; language registration waits for
// the complete Style property, target and renderer contract.
#[allow(dead_code)]
#[path = "app_table/styles.rs"]
pub(crate) mod styles;

pub(super) struct AppTableEntry {
    pub(super) receiver: GraphicsReceiverRef,
    pub(super) receiver_value: GraphicsValueToken,
    pub(super) data: GraphicsValueToken,
    pub(super) layout: Option<app_control::LayoutEntry>,
    pub(super) app_data: AppData,
    #[cfg(any(
        test,
        all(feature = "gui", not(target_arch = "wasm32")),
        all(feature = "plot-web", target_arch = "wasm32")
    ))]
    pub(super) context_menu: Option<GraphicsReceiverRef>,
    styles: Arc<[styles::AppliedStyle]>,
}

/// Withdraw an unpublished result on rejection or drop of its presenting
/// future. Retire only the exact issued child; preserve any sibling edits.
struct TablePublication<'a> {
    runtime: &'a RuntimeContext,
    child: Option<GraphicsReceiverRef>,
    rollback: Option<(FigureOwner, FigureOwner)>,
}

impl Drop for TablePublication<'_> {
    fn drop(&mut self) {
        let Some(receiver) = self.child.take() else {
            return;
        };
        let GraphicsReceiverKind::UiTable { figure, id } = receiver.kind() else {
            return;
        };
        let mut retirement = retire_revoked_values_on_exit(Some(self.runtime));
        retirement.arm();
        let handle = FigureHandle::from(figure);
        let (removed, snapshot, revision, scene, parent) = {
            let mut guard = registry();
            let Some(state) = guard.figures.get(&handle) else {
                return;
            };
            if !state
                .ui_table_receivers
                .get(&id)
                .is_some_and(|entry| entry.receiver.shares_lease(&receiver))
            {
                return;
            }
            let rollback = self.rollback.take().and_then(|(before, candidate)| {
                FigureOwner::ptr_eq(&state.figure.snapshot(), &candidate).then_some(before)
            });
            let state = get_state_mut(&mut guard, handle);
            if let Some(before) = rollback {
                state.figure = before.into();
            } else {
                state.figure.remove_ui_table(id);
            }
            state.revision = state.revision.wrapping_add(1);
            (
                state.ui_table_receivers.remove(&id),
                state.figure.snapshot(),
                state.revision,
                state.scene_lease.clone(),
                state.figure_receiver.clone(),
            )
        };
        drop(removed);
        // The registry correction is final even if a cancelled host cannot
        // repaint immediately. Stage the successor when the same host can.
        let _scope = self.runtime.enter();
        if let (Some(parent), Ok(service)) = (
            &parent,
            self.runtime
                .service_ports()
                .require_graphics_presentation(BUILTIN),
        ) {
            let _ = service.stage_scene(parent.clone());
        }
        notify_event(FigureEventView {
            handle,
            kind: FigureEventKind::Updated,
            revision: Some(revision),
            figure: Some(snapshot.as_ref()),
            receiver: parent.as_ref(),
            scene: Some(&scene),
        });
    }
}

pub(crate) fn accepts_parent_kind(kind: GraphicsReceiverKind) -> bool {
    matches!(kind, GraphicsReceiverKind::Figure { .. })
        || (cfg!(any(test, feature = "menu-qualification"))
            && matches!(kind, GraphicsReceiverKind::AppControl { .. }))
}

pub(crate) fn capture_parent(
    runtime: Option<&RuntimeContext>,
    selection: GraphicsPropertySelection,
) -> BuiltinResult<Option<SelectedAppFigure>> {
    match selection.receiver().kind() {
        GraphicsReceiverKind::Figure { .. } => SelectedAppFigure::try_capture(selection, BUILTIN),
        GraphicsReceiverKind::AppControl { .. }
            if accepts_parent_kind(selection.receiver().kind()) =>
        {
            let runtime =
                runtime.ok_or_else(|| error("selected grid needs its originating Runtime"))?;
            SelectedAppFigure::capture_grid_child(selection, runtime, BUILTIN).map(Some)
        }
        _ => Err(error("Parent must be an admitted live app figure or grid")),
    }
}

pub(crate) fn is_grid_parent(parent: &SelectedAppFigure) -> bool {
    parent.parent_slot().is_some()
}

pub(super) fn require_owner(
    state: &FigureState,
    id: u32,
    runtime: &RuntimeContext,
    name: &'static str,
) -> BuiltinResult<()> {
    state
        .ui_table_receivers
        .get(&id)
        .is_some_and(|entry| entry.data.is_visible_to(Some(runtime)))
        .then_some(())
        .ok_or_else(|| table_property_error(name, "table belongs to another or retired Runtime"))
}

pub(super) fn layout_cell_in_state(
    state: &FigureState,
    id: u32,
    receiver: &GraphicsReceiverRef,
) -> Option<GridCell> {
    let entry = state.ui_table_receivers.get(&id)?;
    if !entry.data.is_live()
        || !entry
            .layout
            .as_ref()
            .is_some_and(|layout| layout.receiver.shares_lease(receiver) && layout.value.is_live())
    {
        return None;
    }
    let placement = state
        .figure
        .ui_tables()
        .iter()
        .find(|table| table.id() == id)?
        .grid_placement()?;
    let parent = state.app_controls.get(&placement.parent_slot)?;
    if !parent.is_live_receiver(&parent.receiver) || !entry.data.belongs_to_owner(parent.owner) {
        return None;
    }
    let parent_frame = state
        .figure
        .app_control_frames()
        .iter()
        .find(|frame| frame.slot == placement.parent_slot)?;
    parent_frame
        .grid
        .as_ref()?
        .contains(placement.cell)
        .then_some(placement.cell)
}

pub(crate) fn read_grid_property(
    runtime: Option<&RuntimeContext>,
    selection: &GraphicsPropertySelection,
    property: &str,
    name: &'static str,
) -> BuiltinResult<Value> {
    let runtime =
        runtime.ok_or_else(|| table_property_error(name, "requires the original Runtime"))?;
    let work = CoordinateWork::admit(Some(runtime), name)?;
    let GraphicsReceiverKind::UiTable { id, .. } = selection.receiver().kind() else {
        return Err(table_property_error(name, "requires the exact live table"));
    };
    if property.eq_ignore_ascii_case("Position") {
        {
            let guard = registry();
            let state = selection
                .validate(&guard)
                .map_err(|cause| map_figure_error(name, cause))?;
            require_owner(state, id, runtime, name)?;
            if state.ui_table_receivers[&id].layout.is_none() {
                return Err(table_property_error(name, "table has no live grid parent"));
            }
        }
        work.check()?;
        let position = runtime
            .service_ports()
            .require_graphics_presentation(name)
            .map_err(crate::context::RuntimeCapabilityError::into_runtime_error)?
            .presented_table_position(
                runtime,
                selection.figure_receiver(),
                selection.scene_lease(),
                id,
            )?;
        work.check()?;
        selection
            .ensure_current()
            .map_err(|cause| map_figure_error(name, cause))?;
        let position = position.ok_or_else(|| {
            table_property_error(
                name,
                "grid-managed table Position needs a measured selected viewport",
            )
        })?;
        return Tensor::new(position.to_vec(), vec![1, 4])
            .map(Value::Tensor)
            .map_err(|_| table_property_error(name, "table position could not be materialized"));
    }
    let token = {
        let guard = registry();
        let state = selection
            .validate(&guard)
            .map_err(|cause| map_figure_error(name, cause))?;
        require_owner(state, id, runtime, name)?;
        let entry = &state.ui_table_receivers[&id];
        let parent = state
            .figure
            .ui_tables()
            .iter()
            .find(|table| table.id() == id)
            .and_then(UiTablePresentation::grid_placement)
            .ok_or_else(|| table_property_error(name, "table has no live grid parent"))?;
        let layout = entry
            .layout
            .as_ref()
            .filter(|layout| layout_cell_in_state(state, id, &layout.receiver).is_some())
            .ok_or_else(|| table_property_error(name, "table placement has retired"))?;
        if property.eq_ignore_ascii_case("Layout") {
            layout.value.clone()
        } else {
            state.app_controls[&parent.parent_slot]
                .receiver_value
                .clone()
        }
    };
    let value = token
        .resolve_in_context(Some(runtime))
        .ok_or_else(|| table_property_error(name, "table placement has retired"))?;
    work.check()?;
    selection
        .ensure_current()
        .map_err(|cause| map_figure_error(name, cause))?;
    Ok(value)
}

/// VM dotted assignment writes the exact layout-options object back to the
/// same child after setting Row/Column. A foreign layout is never assignable.
pub(crate) fn reaccept_layout(
    runtime: Option<&RuntimeContext>,
    table: &GraphicsPropertySelection,
    value: &Value,
    name: &'static str,
) -> BuiltinResult<()> {
    let runtime =
        runtime.ok_or_else(|| table_property_error(name, "requires the original Runtime"))?;
    let work = CoordinateWork::admit(Some(runtime), name)?;
    let invalid = || table_property_error(name, "requires this table's owned layout options");
    let GraphicsReceiverKind::UiTable { id, .. } = table.receiver().kind() else {
        return Err(invalid());
    };
    let options =
        super::super::properties::select_graphics_property(value, name)?.ok_or_else(invalid)?;
    {
        let guard = registry();
        let state = table
            .validate(&guard)
            .map_err(|cause| map_figure_error(name, cause))?;
        require_owner(state, id, runtime, name)?;
        if !table
            .figure_receiver()
            .shares_lease(options.figure_receiver())
            || layout_cell_in_state(state, id, options.receiver()).is_none()
        {
            return Err(invalid());
        }
        options
            .validate(&guard)
            .map_err(|cause| map_figure_error(name, cause))?;
    }
    work.check()?;
    table
        .ensure_current()
        .map_err(|cause| map_figure_error(name, cause))
}

pub(super) async fn assign_grid_axes(
    runtime: &RuntimeContext,
    work: &CoordinateWork<'_>,
    selection: &GraphicsPropertySelection,
    id: u32,
    row: Option<[u8; 2]>,
    column: Option<[u8; 2]>,
    name: &'static str,
) -> BuiltinResult<()> {
    let fail = |detail| table_property_error(name, detail);
    let (source, mut placement) = {
        let guard = registry();
        let state = selection
            .validate(&guard)
            .map_err(|cause| map_figure_error(name, cause))?;
        require_owner(state, id, runtime, name)?;
        let placement = state
            .figure
            .ui_tables()
            .iter()
            .find(|table| table.id() == id)
            .and_then(UiTablePresentation::grid_placement)
            .ok_or_else(|| fail("table is not placed in a live grid"))?;
        (state.figure.snapshot(), placement)
    };
    let before = placement;
    if let Some(row) = row {
        placement.cell.row = row;
    }
    if let Some(column) = column {
        placement.cell.column = column;
    }
    if placement == before {
        work.check()?;
        selection
            .ensure_current()
            .map_err(|cause| map_figure_error(name, cause))?;
        return Ok(());
    }
    let service = runtime
        .service_ports()
        .require_graphics_presentation(name)
        .map_err(crate::context::RuntimeCapabilityError::into_runtime_error)?
        .clone();
    let edit = source
        .prepare_ui_table_placement_replacement(id, placement)
        .map_err(fail)?;
    let bytes = edit.retained_snapshot_bytes();
    let proposal = RuntimeGraphicsSceneProposal::from_property(selection, &source, bytes)?;
    {
        let _scope = runtime.enter();
        service.admit_scene_update(&proposal)?;
    }
    work.check()?;
    let candidate = source.clone_with_ui_table_projection(edit);
    if candidate
        .retained_snapshot_bytes()
        .is_none_or(|actual| actual > bytes)
    {
        return Err(fail("materialized table scene exceeds the admitted bound"));
    }
    let defer = runtime.graphics_callback_mutation().is_some();
    if defer {
        app_control::stage_successor_for_flush(runtime, work, service.as_ref(), selection, name)?;
    }
    work.check()?;
    let scene = {
        let mut guard = registry();
        let state = selection
            .validate(&guard)
            .map_err(|cause| map_figure_error(name, cause))?;
        require_owner(state, id, runtime, name)?;
        if !FigureOwner::ptr_eq(&source, &state.figure.snapshot()) {
            return Err(fail("table scene changed before placement"));
        }
        #[cfg(any(test, feature = "menu-qualification"))]
        if !app_control::lifecycle::admits_live_control_mutation(state, placement.parent_slot) {
            return Err(fail("table parent has been reserved for deletion"));
        }
        let mutation = app_control::admitted_mutation(runtime, selection, state, name)?;
        let predecessor = state.scene_lease.clone();
        let figure = selection.figure_handle();
        work.check_invocation()?;
        app_control::publish_with_successor(
            get_state_mut(&mut guard, figure),
            candidate,
            figure,
            selection.figure_receiver(),
            mutation,
            &predecessor,
        )
    };
    app_control::complete_update(runtime, work, Some((service, scene)), defer).await
}

pub(crate) async fn create(
    runtime: &RuntimeContext,
    work: &CoordinateWork<'_>,
    parent: SelectedAppFigure,
    data: Value,
    project: impl FnOnce(u32, &Value) -> BuiltinResult<UiTablePresentation>,
) -> BuiltinResult<RootedValue> {
    work.check()?;
    let service = runtime
        .service_ports()
        .require_graphics_presentation(BUILTIN)
        .map_err(crate::context::RuntimeCapabilityError::into_runtime_error)?
        .clone();
    let owner = parent.selection().figure_handle();
    let source = parent.figure();
    let id = (0..UiTablePresentation::MAX_COMPONENTS as u32)
        .find(|id| !source.ui_tables().iter().any(|entry| entry.id() == *id))
        .ok_or_else(|| error("app figure reached its admitted table limit"))?;
    let mut display = project(id, &data)?;
    let parent_slot = parent.parent_slot();
    let insertion = if let Some(parent_slot) = parent_slot {
        let mut frames = source.app_control_frames().to_vec();
        let frame = frames
            .iter_mut()
            .find(|frame| frame.slot == parent_slot)
            .ok_or_else(|| error("selected grid retired during table placement"))?;
        let grid = frame
            .grid
            .as_mut()
            .ok_or_else(|| error("selected grid lost its layout"))?;
        let cells = app_control::grid::occupied_cells(source, parent_slot);
        let cell = grid
            .auto_place(cells)
            .ok_or_else(|| error("grid has no remaining track capacity"))?;
        display.place_in_grid(UiTableGridPlacement { parent_slot, cell });
        frame.grid_child_order = runmat_plot::plots::app_control::grid_children_in_paint_order(
            source.app_control_frames(),
            source.ui_tables(),
            source.app_grid_axes(),
            parent_slot,
        );
        frame
            .grid_child_order
            .push(runmat_value::GraphicsGridChild::UiTable(id));
        source.prepare_grid_ui_table_insertion(display, frames)
    } else {
        source.prepare_ui_table_insertion(display)
    }
    .map_err(error)?;
    let bytes = insertion.retained_snapshot_bytes();
    let proposal = RuntimeGraphicsSceneProposal::from_property(parent.selection(), source, bytes)?;
    {
        let _scope = runtime.enter();
        service.admit_scene_update(&proposal)?;
    }
    work.check()?;
    let candidate = source.clone_with_ui_table_projection(insertion);
    if candidate
        .retained_snapshot_bytes()
        .is_none_or(|actual| actual > bytes)
    {
        return Err(error("materialized table scene exceeds the admitted bound"));
    }
    let receiver = issue_graphics_receiver(GraphicsReceiverKind::UiTable {
        figure: owner.as_u32(),
        id,
    })
    .map_err(|source| map_figure_error(BUILTIN, source.into()))?;
    let root = {
        let _scope = runtime.enter();
        let value = graphics_receiver::materialize_receiver_object(
            runmat_types::standard::UI_TABLE,
            receiver.clone(),
        )
        .map_err(|cause| plotting_error_with_source(BUILTIN, cause.to_string(), cause))?;
        RootedValue::new(value).map_err(|source| source.into_runtime_error())?
    };
    let mut retirement = retire_revoked_values_on_exit(Some(runtime));
    let mut publication = TablePublication {
        runtime,
        child: None,
        rollback: None,
    };
    retirement.arm();
    let layout = parent_slot
        .map(|_| {
            app_control::new_layout_entry(
                runtime,
                owner,
                runmat_value::GraphicsGridChild::UiTable(id),
                BUILTIN,
            )
        })
        .transpose()?;
    let (retained, receiver_value) = {
        let _scope = runtime.enter();
        (
            retain_value_in_context(Some(runtime), data, BUILTIN)?,
            retain_value_in_context(Some(runtime), root.value().clone(), BUILTIN)?,
        )
    };
    let defer = parent_slot.is_some() && runtime.graphics_callback_mutation().is_some();
    if defer {
        app_control::stage_successor_for_flush(
            runtime,
            work,
            service.as_ref(),
            parent.selection(),
            BUILTIN,
        )?;
    }
    let before = parent_slot.map(|_| source.clone());
    work.check()?;
    let (entry, parent_receiver) = {
        let mut guard = registry();
        let selection = parent.into_current(&guard, BUILTIN)?;
        let mutation = if parent_slot.is_some() {
            let state = selection
                .validate(&guard)
                .map_err(|cause| map_figure_error(BUILTIN, cause))?;
            let mutation = app_control::admitted_mutation(runtime, &selection, state, BUILTIN)?;
            mutation.map(|scope| (scope, state.scene_lease.clone()))
        } else {
            None
        };
        // All host callbacks finished before the commit lock.
        work.check_invocation()?;
        let state = get_state_mut(&mut guard, owner);
        state.figure = candidate.into();
        state.ui_table_receivers.insert(
            id,
            AppTableEntry {
                receiver: receiver.clone(),
                receiver_value,
                data: retained,
                layout,
                app_data: AppData::default(),
                #[cfg(any(
                    test,
                    all(feature = "gui", not(target_arch = "wasm32")),
                    all(feature = "plot-web", target_arch = "wasm32")
                ))]
                context_menu: None,
                styles: Arc::default(),
            },
        );
        state.revision = state.revision.wrapping_add(1);
        let entry = FigureSnapshotEntry {
            handle: owner,
            revision: state.revision,
            scene_lease: state.scene_lease.clone(),
            figure: state.figure.snapshot(),
        };
        if let Some((scope, predecessor)) = mutation {
            let recorded = scope.record_successor(
                selection.figure_receiver(),
                &predecessor,
                &entry.scene_lease,
            );
            debug_assert!(recorded);
        }
        publication.child = Some(receiver.clone());
        publication.rollback = before.map(|before| (before, entry.figure.clone()));
        (entry, selection.figure_receiver().clone())
    };
    if !defer {
        present(runtime, service.as_ref(), &entry, &parent_receiver).await?;
    }
    work.check()?;
    if !graphics_receiver_valid(&receiver) {
        return Err(error("app table retired during presentation"));
    }
    let _ = publication.child.take();
    notify_current(&entry, &parent_receiver);
    Ok(root)
}

const DELETE: &str = "delete";

/// Refuse generic flag-only deletion of an actual table receiver. The exact
/// lease, session-owned Data and original Figure must all still agree.
pub(crate) async fn try_delete(
    runtime: Option<&RuntimeContext>,
    value: &Value,
) -> BuiltinResult<bool> {
    let Value::HandleObject(handle) = value else {
        return Ok(false);
    };
    if handle.class_name != runmat_types::standard::UI_TABLE {
        return Ok(false);
    }
    let actual = runmat_gc::gc_with_value(&handle.target, |object| {
        matches!(object, Value::Object(object) if object.graphics_receiver().is_some_and(|receiver|
            matches!(receiver.kind(), GraphicsReceiverKind::UiTable { .. })))
    })
    .ok();
    // A project class with the same display name retains regular dispatch.
    if actual == Some(false) {
        return Ok(false);
    }
    let retired = || deletion_error("app table handle is retired");
    let selection = crate::builtins::plotting::properties::select_graphics_property(value, DELETE)?
        .ok_or_else(retired)?;
    let GraphicsReceiverKind::UiTable { id, .. } = selection.receiver().kind() else {
        return Err(retired());
    };
    let runtime =
        runtime.ok_or_else(|| deletion_error("app table deletion needs its selected runtime"))?;
    let work = CoordinateWork::admit(Some(runtime), DELETE)?;
    let service = runtime
        .service_ports()
        .require_graphics_presentation(DELETE)
        .map_err(crate::context::RuntimeCapabilityError::into_runtime_error)?
        .clone();
    let owner = selection.figure_handle();
    let (source, revision) = {
        let guard = registry();
        let state = selection
            .validate(&guard)
            .map_err(|source| map_figure_error(DELETE, source))?;
        if !state
            .ui_table_receivers
            .get(&id)
            .is_some_and(|entry| entry.data.is_visible_to(Some(runtime)))
        {
            return Err(deletion_error("app table data belongs to another runtime"));
        }
        (state.figure.snapshot(), state.revision)
    };
    let budget = source
        .retained_snapshot_bytes()
        .ok_or_else(|| deletion_error("removal scene retention overflowed"))?;
    let proposal = RuntimeGraphicsSceneProposal::from_property(&selection, &source, budget)?;
    {
        let _scope = runtime.enter();
        service.admit_scene_update(&proposal)?;
    }
    work.check()?;
    let mut candidate = source.as_ref().clone();
    if !candidate.remove_ui_table(id)
        || candidate
            .retained_snapshot_bytes()
            .is_none_or(|bytes| bytes > budget)
    {
        return Err(deletion_error(
            "app table removal does not fit the admitted scene",
        ));
    }
    let grid_child = source
        .ui_tables()
        .iter()
        .find(|table| table.id() == id)
        .is_some_and(|table| table.grid_placement().is_some());
    let defer = grid_child && runtime.graphics_callback_mutation().is_some();
    if defer {
        app_control::stage_successor_for_flush(
            runtime,
            &work,
            service.as_ref(),
            &selection,
            DELETE,
        )?;
    }
    work.check()?;
    let mut retirement = retire_revoked_values_on_exit(Some(runtime));
    let (removed, entry) = {
        let mut guard = registry();
        let state = selection
            .validate(&guard)
            .map_err(|source| map_figure_error(DELETE, source))?;
        if state.revision != revision || !FigureOwner::ptr_eq(&source, &state.figure.snapshot()) {
            return Err(deletion_error("app figure changed during table removal"));
        }
        let mutation = if grid_child {
            app_control::admitted_mutation(runtime, &selection, state, DELETE)?
                .map(|scope| (scope, state.scene_lease.clone()))
        } else {
            None
        };
        work.check_invocation()?;
        let state = get_state_mut(&mut guard, owner);
        state.figure = candidate.into();
        let removed = state.ui_table_receivers.remove(&id);
        state.revision = state.revision.wrapping_add(1);
        if let Some((scope, predecessor)) = mutation {
            let recorded = scope.record_successor(
                selection.figure_receiver(),
                &predecessor,
                &state.scene_lease,
            );
            debug_assert!(recorded);
        }
        (
            removed,
            FigureSnapshotEntry {
                handle: owner,
                revision: state.revision,
                scene_lease: state.scene_lease.clone(),
                figure: state.figure.snapshot(),
            },
        )
    };
    retirement.arm();
    drop(removed);
    drop(retirement);
    drop(source);
    let mut repaint = CommittedTableRepaint {
        runtime,
        entry,
        parent: selection.figure_receiver().clone(),
        acknowledged: false,
        builtin: DELETE,
    };
    if !defer {
        present(runtime, service.as_ref(), &repaint.entry, &repaint.parent).await?;
    }
    repaint.acknowledged = true;
    Ok(true)
}

/// Repaint the authoritative committed table scene after a failed or cancelled
/// presentation. Return success only after the selected renderer's receipt.
struct CommittedTableRepaint<'a> {
    runtime: &'a RuntimeContext,
    entry: FigureSnapshotEntry,
    parent: GraphicsReceiverRef,
    acknowledged: bool,
    builtin: &'static str,
}

impl Drop for CommittedTableRepaint<'_> {
    fn drop(&mut self) {
        let _scope = self.runtime.enter();
        if !self.acknowledged {
            if let Ok(service) = self
                .runtime
                .service_ports()
                .require_graphics_presentation(self.builtin)
            {
                let _ = service.stage_scene(self.parent.clone());
            }
        }
        notify_current(&self.entry, &self.parent);
    }
}

fn notify_current(entry: &FigureSnapshotEntry, parent: &GraphicsReceiverRef) {
    let still_current = {
        let guard = registry();
        guard.figures.get(&entry.handle).is_some_and(|state| {
            state.scene_lease.shares_lease(&entry.scene_lease)
                && state
                    .figure_receiver
                    .as_ref()
                    .is_some_and(|receiver| receiver.shares_lease(parent))
        })
    };
    if still_current {
        notify_event(FigureEventView {
            handle: entry.handle,
            kind: FigureEventKind::Updated,
            revision: Some(entry.revision),
            figure: Some(entry.figure.as_ref()),
            receiver: Some(parent),
            scene: Some(&entry.scene_lease),
        });
    }
}

async fn present(
    runtime: &RuntimeContext,
    service: &dyn RuntimeGraphicsPresentationService,
    entry: &FigureSnapshotEntry,
    parent: &GraphicsReceiverRef,
) -> BuiltinResult<()> {
    let scene = RuntimeGraphicsScene {
        receiver: parent.clone(),
        snapshot: entry.clone(),
    };
    let mut presentation = std::pin::pin!(crate::context::complete_selected_graphics(
        runtime, service, scene
    ));
    std::future::poll_fn(|cx| {
        let _scope = runtime.enter();
        core::future::Future::poll(presentation.as_mut(), cx)
    })
    .await
}

fn deletion_error(detail: &'static str) -> RuntimeError {
    terminal(
        crate::build_runtime_error(format!("{DELETE}: {detail}"))
            .with_builtin(DELETE)
            .with_identifier("RunMat:graphics:AppTableDelete")
            .build(),
    )
}

pub(crate) fn read_data(
    selection: &GraphicsPropertySelection,
    runtime: Option<&RuntimeContext>,
    builtin: &'static str,
) -> BuiltinResult<Value> {
    let work = CoordinateWork::admit(runtime, builtin)?;
    let GraphicsReceiverKind::UiTable { id, .. } = selection.receiver().kind() else {
        return Err(error("selected receiver is not an app table"));
    };
    let token = {
        let guard = registry();
        let state = selection
            .validate(&guard)
            .map_err(|source| map_figure_error(builtin, source))?;
        state
            .ui_table_receivers
            .get(&id)
            .ok_or_else(|| error("selected app table has retired"))?
            .data
            .clone()
    };
    let value = token
        .resolve_in_context(runtime)
        .ok_or_else(|| error("app table data belongs to another runtime"))?;
    work.check()?;
    selection
        .ensure_current()
        .map_err(|source| map_figure_error(builtin, source))?;
    Ok(value)
}

fn error(detail: &'static str) -> RuntimeError {
    table_property_error(BUILTIN, detail)
}

fn table_property_error(name: &'static str, detail: &'static str) -> RuntimeError {
    terminal(
        crate::build_runtime_error(format!("{name}: {detail}"))
            .with_builtin(name)
            .with_identifier("RunMat:graphics:AppTable")
            .build(),
    )
}

#[cfg(test)]
#[path = "app_table/tests.rs"]
mod tests;
