//! Grid declaration, placement and property access on the selected app scene.

use super::*;
use crate::call::FunctionArgumentView;
use runmat_plot::plots::app_grid::{GridCell, GridSpec, GridTrack, MAX_GRID_TRACKS};
use runmat_value::GraphicsGridChild;

pub(super) struct GridChild<'a> {
    pub(super) key: GraphicsGridChild,
    pub(super) receiver: &'a GraphicsReceiverRef,
    pub(super) value: &'a callbacks::GraphicsValueToken,
}

pub(super) fn visible_grid_children<'a>(
    state: &'a FigureState,
    parent: u32,
    runtime: &RuntimeContext,
    visibility: discovery::HandleDiscovery,
    name: &'static str,
) -> BuiltinResult<Vec<GridChild<'a>>> {
    let owner = runtime.local_identity();
    let mut visible = Vec::new();
    for key in runmat_plot::plots::app_control::grid_children_in_paint_order(
        state.figure.app_control_frames(),
        state.figure.ui_tables(),
        state.figure.app_grid_axes(),
        parent,
    ) {
        match key {
            GraphicsGridChild::AppControl(slot) => {
                let child = HierarchyControl::at(state, owner, slot, name)?;
                if visibility.includes(child.entry) {
                    visible.push(GridChild {
                        key,
                        receiver: &child.entry.receiver,
                        value: &child.entry.receiver_value,
                    });
                }
            }
            GraphicsGridChild::UiTable(id) => {
                super::super::app_table::require_owner(state, id, runtime, name)?;
                let child = &state.ui_table_receivers[&id];
                visible.push(GridChild {
                    key,
                    receiver: &child.receiver,
                    value: &child.receiver_value,
                });
            }
            GraphicsGridChild::UiAxes(index) => {
                let (receiver, value) =
                    super::super::app_axes::grid_child_value(state, index, runtime, name)?;
                visible.push(GridChild {
                    key,
                    receiver,
                    value,
                });
            }
        }
    }
    Ok(visible)
}

/// Set front-to-back stacking order using only the handles returned by the
/// existing Children reader. Grid placement belongs to each unchanged frame.
pub(super) async fn reorder_children(
    runtime: &RuntimeContext,
    work: &CoordinateWork<'_>,
    selection: &GraphicsPropertySelection,
    value: &Value,
    name: &'static str,
) -> BuiltinResult<()> {
    let children = match value {
        Value::HandleObject(_) => std::slice::from_ref(value),
        Value::ObjectArray(array)
            if array.len() <= runmat_plot::plots::app_control::MAX_APP_GRID_CHILDREN
                && (!array.is_empty()
                    || array
                        .class_name()
                        .is(runmat_types::standard::GRAPHICS_PLACEHOLDER))
                && matches!(array.shape(), [1, _] | [_, 1] | [0, 0]) =>
        {
            array.data()
        }
        _ => {
            return Err(failure(
                name,
                "Children requires a vector of exact app handles",
            ))
        }
    };
    let mut requested = Vec::with_capacity(children.len());
    for child in children.iter().rev() {
        work.check()?;
        if !matches!(child, Value::HandleObject(_)) {
            return Err(failure(name, "Children requires exact app handles"));
        }
        let child = super::super::super::properties::select_graphics_property(child, name)?
            .ok_or_else(|| failure(name, "Children requires live app handles"))?;
        if !child
            .figure_receiver()
            .shares_lease(selection.figure_receiver())
            || !matches!(
                child.receiver().kind(),
                GraphicsReceiverKind::AppControl { .. }
                    | GraphicsReceiverKind::UiTable { .. }
                    | GraphicsReceiverKind::Axes { .. }
            )
        {
            return Err(failure(name, "Children contains an unrelated app handle"));
        }
        // Scene painting and the topology below use back-to-front order.
        requested.push(child.receiver().clone());
    }
    let (source, slot, before, after) = {
        let guard = registry();
        let state = selection
            .validate(&guard)
            .map_err(|cause| map_figure_error(name, cause))?;
        let slot = owned_slot(runtime, selection, state, name)?;
        if HierarchyControl::at(state, runtime.local_identity(), slot, name)?
            .frame
            .grid
            .is_none()
        {
            return Err(failure(name, "Children reassignment requires a GridLayout"));
        }
        let visible = visible_grid_children(
            state,
            slot,
            runtime,
            discovery::HandleDiscovery::selected(&guard, runtime),
            name,
        )?;
        if visible.len() != requested.len() {
            return Err(failure(
                name,
                "Children must permute exactly the visible children",
            ));
        }
        let mut after = Vec::with_capacity(visible.len());
        for request in &requested {
            let child = visible
                .iter()
                .find(|child| child.receiver.shares_lease(request))
                .filter(|child| !after.contains(&child.key))
                .ok_or_else(|| {
                    failure(
                        name,
                        "Children repeats or contains an unrelated or hidden handle",
                    )
                })?;
            after.push(child.key);
        }
        let before = visible.iter().map(|child| child.key).collect::<Vec<_>>();
        (state.figure.snapshot(), slot, before, after)
    };
    work.check()?;
    if before == after {
        selection
            .ensure_current()
            .map_err(|cause| map_figure_error(name, cause))?;
        return Ok(());
    }
    let mut order = runmat_plot::plots::app_control::grid_children_in_paint_order(
        source.app_control_frames(),
        source.ui_tables(),
        source.app_grid_axes(),
        slot,
    );
    let mut replacements = after.iter().copied();
    for key in order.iter_mut() {
        if before.contains(key) {
            *key = replacements
                .next()
                .expect("one replacement per visible key");
        }
    }
    let mut frames = source.app_control_frames().to_vec();
    frames
        .iter_mut()
        .find(|frame| frame.slot == slot)
        .expect("selected grid")
        .grid_child_order = order;
    let (service, candidate) = admit(runtime, work, selection, &source, frames, name)?;
    let defer = runtime.graphics_callback_mutation().is_some();
    if defer {
        stage_successor_for_flush(runtime, work, service.as_ref(), selection, name)?;
    }
    work.check()?;
    let (scene, ()) = commit_control_update(
        runtime,
        work,
        selection,
        &source,
        candidate,
        |guard, state, slot| {
            let visible = visible_grid_children(
                state,
                slot,
                runtime,
                discovery::HandleDiscovery::selected(guard, runtime),
                name,
            )?;
            if !visible
                .iter()
                .map(|child| child.key)
                .eq(before.iter().copied())
                || after.iter().zip(&requested).any(|(key, request)| {
                    !visible
                        .iter()
                        .any(|child| child.key == *key && child.receiver.shares_lease(request))
                })
            {
                return Err(failure(name, "grid Children changed during reorder"));
            }
            #[cfg(any(test, feature = "app-ui"))]
            if before.iter().zip(&after).any(|(before, after)| {
                before != after
                    && matches!(after, GraphicsGridChild::AppControl(slot)
                    if !lifecycle::admits_live_control_mutation(state, *slot))
            }) {
                return Err(failure(
                    name,
                    "cannot reorder Children reserved for deletion",
                ));
            }
            Ok(())
        },
        name,
        |_| (),
    )?;
    complete_update(runtime, work, Some((service, scene)), defer).await
}

pub(super) fn attach(
    source: &Figure,
    frames: &mut [AppControlFrame],
    child: &mut AppControlFrame,
    position_supplied: bool,
    name: &'static str,
) -> BuiltinResult<()> {
    let parent = child
        .parent_slot
        .and_then(|slot| frames.iter().position(|frame| frame.slot == slot));
    let Some(parent) = parent.filter(|index| frames[*index].grid.is_some()) else {
        if child.grid_cell.is_some() {
            return Err(failure(
                name,
                "grid placement requires a selected GridLayout parent",
            ));
        }
        return Ok(());
    };
    if position_supplied {
        return Err(failure(name, "grid layout controls the child's Position"));
    }
    let slot = frames[parent].slot;
    let cells = frames
        .iter()
        .filter(|frame| frame.parent_slot == Some(slot))
        .filter_map(|frame| frame.grid_cell)
        .chain(table_cells(source, slot))
        .chain(axes_cells(source, slot))
        .collect::<Vec<_>>();
    let spec = frames[parent].grid.as_mut().expect("checked grid spec");
    child.grid_cell = match child.grid_cell {
        Some(cell) if spec.contains(cell) => Some(cell),
        Some(_) => return Err(failure(name, "grid placement exceeds the parent tracks")),
        None => Some(
            spec.auto_place(cells.into_iter())
                .ok_or_else(|| failure(name, "grid has no remaining track capacity"))?,
        ),
    };
    Ok(())
}

fn table_cells(source: &Figure, parent: u32) -> impl Iterator<Item = GridCell> + '_ {
    source.ui_tables().iter().filter_map(move |table| {
        table
            .grid_placement()
            .filter(|placement| placement.parent_slot == parent)
            .map(|placement| placement.cell)
    })
}

fn axes_cells(source: &Figure, parent: u32) -> impl Iterator<Item = GridCell> + '_ {
    source.app_grid_axes().filter_map(move |(_, placement)| {
        (placement.parent_slot == parent).then_some(placement.cell)
    })
}

pub(in super::super) fn occupied_cells(
    source: &Figure,
    parent: u32,
) -> impl Iterator<Item = GridCell> + '_ {
    source
        .app_control_frames()
        .iter()
        .filter(move |frame| frame.parent_slot == Some(parent))
        .filter_map(|frame| frame.grid_cell)
        .chain(table_cells(source, parent))
        .chain(axes_cells(source, parent))
}

/// A request cannot delete tracks still occupied by a child. Leave that
/// axis intact instead of moving the children or silently dropping them.
pub(super) fn preserve_occupied_tracks(
    source: &Figure,
    edited: &mut AppControlFrame,
    old: &AppControlFrame,
) {
    let Some(old_spec) = &old.grid else { return };
    let (last_row, last_column) =
        occupied_cells(source, old.slot).fold((0, 0), |(row, column), cell| {
            (
                row.max(usize::from(cell.row[1])),
                column.max(usize::from(cell.column[1])),
            )
        });
    if let Some(spec) = &mut edited.grid {
        if spec.rows.len() < last_row {
            spec.rows.clone_from(&old_spec.rows);
        }
        if spec.columns.len() < last_column {
            spec.columns.clone_from(&old_spec.columns);
        }
    }
}

pub(super) fn validate_placement(
    frames: &[AppControlFrame],
    child: &AppControlFrame,
    name: &'static str,
) -> BuiltinResult<()> {
    if let Some(cell) = child.grid_cell {
        let admitted = child
            .parent_slot
            .and_then(|slot| frames.iter().find(|frame| frame.slot == slot))
            .and_then(|parent| parent.grid.as_ref())
            .is_some_and(|spec| spec.contains(cell));
        if !admitted {
            return Err(failure(
                name,
                "grid placement exceeds the selected parent's tracks",
            ));
        }
    }
    Ok(())
}

pub(super) fn layout_value(
    runtime: &RuntimeContext,
    selection: &GraphicsPropertySelection,
    name: &'static str,
) -> BuiltinResult<Value> {
    let layout = {
        let guard = registry();
        let state = selection
            .validate(&guard)
            .map_err(|error| map_figure_error(name, error))?;
        let slot = owned_slot(runtime, selection, state, name)?;
        state.app_controls[&slot]
            .layout
            .as_ref()
            .map(|layout| layout.value.clone())
    };
    match layout {
        Some(layout) => layout
            .resolve_in_context(Some(runtime))
            .ok_or_else(|| failure(name, "layout options retired")),
        None => {
            runmat_value::ObjectArray::empty(runmat_types::standard::UI_LAYOUT_OPTIONS, vec![0, 0])
                .map(Value::ObjectArray)
                .map_err(|_| failure(name, "empty layout options could not be materialized"))
        }
    }
}

pub(crate) fn read_layout_member(
    runtime: Option<&RuntimeContext>,
    selection: &GraphicsPropertySelection,
    property: Option<&str>,
    name: &'static str,
) -> BuiltinResult<Value> {
    let runtime = runtime.ok_or_else(|| failure(name, "requires the original layout runtime"))?;
    let work = CoordinateWork::admit(Some(runtime), name)?;
    let cell = {
        let guard = registry();
        let state = selection
            .validate(&guard)
            .map_err(|error| map_figure_error(name, error))?;
        let GraphicsReceiverKind::GridLayoutOptions { child, .. } = selection.receiver().kind()
        else {
            return Err(failure(name, "requires exact GridLayout options"));
        };
        match child {
            GraphicsGridChild::AppControl(_) => {
                owned_slot(runtime, selection, state, name)?;
            }
            GraphicsGridChild::UiTable(id) => {
                super::super::app_table::require_owner(state, id, runtime, name)?;
            }
            GraphicsGridChild::UiAxes(index) => {
                super::super::app_axes::grid_child_value(state, index, runtime, name)?;
            }
        }
        layout_cell_in_state(state, child, selection.receiver())
            .ok_or_else(|| failure(name, "layout options retired"))?
    };
    let span = match property {
        Some(property) if property.eq_ignore_ascii_case("Row") => cell.row,
        Some(property) if property.eq_ignore_ascii_case("Column") => cell.column,
        _ => return Err(failure(name, "select the layout Row or Column property")),
    };
    let value = if span[0] == span[1] {
        Value::Num(f64::from(span[0]))
    } else {
        Value::Tensor(
            Tensor::new(span.map(f64::from).to_vec(), vec![1, 2])
                .map_err(|_| failure(name, "layout span could not be materialized"))?,
        )
    };
    work.check()?;
    selection
        .ensure_current()
        .map_err(|error| map_figure_error(name, error))?;
    Ok(value)
}

pub(crate) async fn set_layout_members(
    runtime: Option<&RuntimeContext>,
    selection: &GraphicsPropertySelection,
    args: FunctionArgumentView<'_>,
    name: &'static str,
) -> BuiltinResult<()> {
    let runtime = runtime.ok_or_else(|| failure(name, "requires the original layout runtime"))?;
    let work = CoordinateWork::admit(Some(runtime), name)?;
    if args.is_empty() || args.len() > 64 || !args.len().is_multiple_of(2) {
        return Err(failure(
            name,
            "layout properties require Row or Column name-value pairs",
        ));
    }
    let (mut row, mut column) = (None, None);
    for pair in args.chunks_exact(2) {
        match language::text(&pair[0], 6, name)?
            .to_ascii_lowercase()
            .as_str()
        {
            "row" => row = Some(span(&pair[1], name)?),
            "column" => column = Some(span(&pair[1], name)?),
            _ => return Err(failure(name, "select the layout Row or Column property")),
        }
    }
    if let GraphicsReceiverKind::GridLayoutOptions {
        child: GraphicsGridChild::UiTable(id),
        ..
    } = selection.receiver().kind()
    {
        return super::super::app_table::assign_grid_axes(
            runtime, &work, selection, id, row, column, name,
        )
        .await;
    }
    if let GraphicsReceiverKind::GridLayoutOptions {
        child: GraphicsGridChild::UiAxes(index),
        ..
    } = selection.receiver().kind()
    {
        return super::super::app_axes::assign_grid_axes(
            runtime, &work, selection, index, row, column, name,
        )
        .await;
    }
    assign_axes(runtime, &work, selection, row, column, name).await
}

/// Dotted assignment writes its intermediate receiver back to the child
/// after the Row/Column setter has run. That exact owned view is already
/// installed; accepting it never changes the child or admits a foreign view.
fn graphics_value_is_empty(value: &Value) -> bool {
    match value {
        Value::Tensor(tensor) => tensor.is_empty(),
        Value::ObjectArray(array) => array.is_empty(),
        _ => false,
    }
}

pub(super) fn reaccept_layout(
    runtime: &RuntimeContext,
    work: &CoordinateWork<'_>,
    child: &GraphicsPropertySelection,
    options: &Value,
    name: &'static str,
) -> BuiltinResult<()> {
    // Outside a grid, Layout reads as an empty LayoutOptions array; setting
    // that empty value back changes nothing.
    if graphics_value_is_empty(options) {
        let guard = registry();
        let state = child
            .validate(&guard)
            .map_err(|error| map_figure_error(name, error))?;
        let slot = owned_slot(runtime, child, state, name)?;
        if state
            .figure
            .app_control_frames()
            .iter()
            .any(|frame| frame.slot == slot && frame.grid_cell.is_none())
        {
            drop(guard);
            return work.check();
        }
    }
    let options = super::super::super::properties::select_graphics_property(options, name)?
        .ok_or_else(|| {
            failure(
                name,
                "Layout assignment requires this child's owned layout options",
            )
        })?;
    {
        let guard = registry();
        let state = child
            .validate(&guard)
            .map_err(|error| map_figure_error(name, error))?;
        let slot = owned_slot(runtime, child, state, name)?;
        if !child
            .figure_receiver()
            .shares_lease(options.figure_receiver())
            || layout_cell_in_state(
                state,
                GraphicsGridChild::AppControl(slot),
                options.receiver(),
            )
            .is_none()
        {
            return Err(failure(
                name,
                "Layout assignment requires this child's owned layout options",
            ));
        }
        options
            .validate(&guard)
            .map_err(|error| map_figure_error(name, error))?;
    }
    work.check()
}

#[cfg_attr(not(feature = "app-ui"), allow(dead_code))] // used by the app-ui constructors
pub(super) fn apply_size(
    spec: &mut GridSpec,
    value: &Value,
    name: &'static str,
) -> BuiltinResult<()> {
    if !matches!(value, Value::Tensor(tensor) if matches!(tensor.shape(), [1, 2] | [2, 1])) {
        return Err(failure(
            name,
            "grid size must be the two-element vector [rows columns]",
        ));
    }
    let dimensions = indices(value, name)?;
    // Dimension vectors are ordered [rows columns], not a span. The
    // numeric parser is shared, but rows and columns can be in either order.
    spec.rows = vec![GridTrack::Weighted(1.0); usize::from(dimensions[0])];
    spec.columns = vec![GridTrack::Weighted(1.0); usize::from(dimensions[1])];
    Ok(())
}

pub(super) fn edit(
    grid: &mut GridSpec,
    property: &str,
    value: &Value,
    name: &'static str,
) -> BuiltinResult<bool> {
    match property {
        "rowheight" => grid.rows = tracks(value, name)?,
        "columnwidth" => grid.columns = tracks(value, name)?,
        "rowspacing" => grid.row_spacing = language::number(value, name)?,
        "columnspacing" => grid.column_spacing = language::number(value, name)?,
        "padding" => grid.padding = language::numeric_row(value, name)?,
        "scrollable" => grid.scrollable = language::on_off(value, name)?,
        _ => return Ok(false),
    }
    Ok(true)
}

pub(super) fn read(
    frame: &AppControlFrame,
    property: &str,
    name: &'static str,
) -> BuiltinResult<Value> {
    let grid = frame
        .grid
        .as_ref()
        .ok_or_else(|| failure(name, "grid declaration retired"))?;
    match property {
        "type" => Ok(Value::CharArray(runmat_value::CharArray::new_row(
            "uigridlayout",
        ))),
        "rowheight" => track_value(&grid.rows, name),
        "columnwidth" => track_value(&grid.columns, name),
        "rowspacing" => Ok(Value::Num(grid.row_spacing)),
        "columnspacing" => Ok(Value::Num(grid.column_spacing)),
        "scrollable" => Ok(Value::Bool(grid.scrollable)),
        "padding" => Tensor::new(grid.padding.to_vec(), vec![1, 4])
            .map(Value::Tensor)
            .map_err(|_| failure(name, "grid padding could not be materialized")),
        _ => Err(failure(name, "unsupported grid property")),
    }
}

fn track_value(values: &[GridTrack], name: &'static str) -> BuiltinResult<Value> {
    let values = values
        .iter()
        .map(|track| match track {
            GridTrack::Fit => Value::CharArray(runmat_value::CharArray::new_row("fit")),
            GridTrack::Fixed(length) => Value::Num(*length),
            GridTrack::Weighted(weight) => {
                Value::CharArray(runmat_value::CharArray::new_row(&format!("{weight}x")))
            }
        })
        .collect::<Vec<_>>();
    let count = values.len();
    runmat_value::CellArray::new(values, 1, count)
        .map(Value::Cell)
        .map_err(|_| failure(name, "grid tracks could not be materialized"))
}

fn tracks(value: &Value, name: &'static str) -> BuiltinResult<Vec<GridTrack>> {
    let parse_text = |text: &str| -> BuiltinResult<GridTrack> {
        if text.trim().eq_ignore_ascii_case("fit") {
            return Ok(GridTrack::Fit);
        }
        text.trim()
            .strip_suffix('x')
            .and_then(|weight| weight.parse::<f64>().ok())
            .map(GridTrack::Weighted)
            .ok_or_else(|| {
                failure(
                    name,
                    "weighted grid tracks use a positive number followed by 'x'",
                )
            })
    };
    let parse = |value: &Value| -> BuiltinResult<GridTrack> {
        match value {
            Value::CharArray(_) | Value::String(_) => parse_text(&language::text(value, 64, name)?),
            _ => language::number(value, name).map(GridTrack::Fixed),
        }
    };
    let vector = |shape: &[usize], len| {
        matches!(shape, [1, _] | [_, 1]) && (1..=MAX_GRID_TRACKS).contains(&len)
    };
    match value {
        Value::Cell(cell) if vector(&cell.shape, cell.data().len()) => {
            cell.data().iter().map(parse).collect()
        }
        Value::StringArray(values) if vector(values.shape(), values.data().len()) => values
            .data()
            .iter()
            .map(|element| {
                element
                    .as_str()
                    .filter(|text| text.len() <= 64)
                    .ok_or_else(|| failure(name, "grid track text must be present and bounded"))
                    .and_then(parse_text)
            })
            .collect(),
        Value::Tensor(tensor) if vector(tensor.shape(), tensor.len()) => (0..tensor.len())
            .map(|index| {
                tensor
                    .numeric_value_at(index)
                    .map(|value| GridTrack::Fixed(value.materialize_f64()))
                    .ok_or_else(|| failure(name, "expected real numeric grid tracks"))
            })
            .collect(),
        _ => parse(value).map(|track| vec![track]),
    }
}

fn indices(value: &Value, name: &'static str) -> BuiltinResult<[u8; 2]> {
    let index = |value: f64| {
        if value.fract() != 0.0 || !(1.0..=MAX_GRID_TRACKS as f64).contains(&value) {
            return Err(failure(
                name,
                "expected positive integer grid indices within the track limit",
            ));
        }
        Ok(value as u8)
    };
    if let Value::Tensor(tensor) = value {
        if matches!(tensor.shape(), [1, 2] | [2, 1]) {
            let at = |offset| {
                tensor
                    .numeric_value_at(offset)
                    .ok_or_else(|| failure(name, "expected real grid indices"))
                    .and_then(|value| index(value.materialize_f64()))
            };
            return Ok([at(0)?, at(1)?]);
        }
    }
    let i = index(language::number(value, name)?)?;
    Ok([i, i])
}

fn span(value: &Value, name: &'static str) -> BuiltinResult<[u8; 2]> {
    let [first, last] = indices(value, name)?;
    if first > last {
        return Err(failure(
            name,
            "grid span endpoints must be in increasing order",
        ));
    }
    Ok([first, last])
}

/// Read the selected child's typed Layout.Row/Column owner; this is not a
/// detached synthetic MATLAB handle with independently editable state.
#[cfg(test)]
pub(super) fn grid_layout_cell(runtime: &RuntimeContext, child: &Value) -> BuiltinResult<GridCell> {
    const NAME: &str = "Layout";
    let work = CoordinateWork::admit(Some(runtime), NAME)?;
    let _entered = runtime.enter();
    let selection = super::super::super::properties::select_graphics_property(child, NAME)?
        .ok_or_else(|| failure(NAME, "requires an exact live grid child"))?;
    let cell = {
        let guard = registry();
        let state = selection
            .validate(&guard)
            .map_err(|error| map_figure_error(NAME, error))?;
        let slot = owned_slot(runtime, &selection, state, NAME)?;
        state
            .figure
            .app_control_frames()
            .iter()
            .find(|frame| frame.slot == slot)
            .and_then(|frame| frame.grid_cell)
            .ok_or_else(|| failure(NAME, "child is not placed in a grid"))?
    };
    work.check()?;
    Ok(cell)
}

/// Update either Layout axis on the existing live child and publish the
/// complete replacement scene once. The caller supplies rooted arguments.
#[cfg(test)]
pub(super) async fn assign_grid_layout_axes(
    runtime: &RuntimeContext,
    child: &Value,
    row: Option<&Value>,
    column: Option<&Value>,
) -> BuiltinResult<()> {
    const NAME: &str = "Layout";
    runtime
        .scope(async {
            let work = CoordinateWork::admit(Some(runtime), NAME)?;
            let row = row.map(|value| span(value, NAME)).transpose()?;
            let column = column.map(|value| span(value, NAME)).transpose()?;
            let selection = super::super::super::properties::select_graphics_property(child, NAME)?
                .ok_or_else(|| failure(NAME, "requires an exact live grid child"))?;
            assign_axes(runtime, &work, &selection, row, column, NAME).await
        })
        .await
}

async fn assign_axes(
    runtime: &RuntimeContext,
    work: &CoordinateWork<'_>,
    selection: &GraphicsPropertySelection,
    row: Option<[u8; 2]>,
    column: Option<[u8; 2]>,
    name: &'static str,
) -> BuiltinResult<()> {
    let defer = runtime.graphics_callback_mutation().is_some();
    let ((), updated) = update_frame(
        runtime,
        work,
        selection,
        name,
        |frame| {
            let cell = frame
                .grid_cell
                .as_mut()
                .ok_or_else(|| failure(name, "child is not placed in a grid"))?;
            if let Some(row) = row {
                cell.row = row;
            }
            if let Some(column) = column {
                cell.column = column;
            }
            Ok(())
        },
        defer,
    )?;
    complete_update(runtime, work, updated, defer).await
}
