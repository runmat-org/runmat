//! Grid declaration, placement and property access on the selected app scene.

use super::*;
use crate::call::FunctionArgumentView;
use runmat_plot::plots::app_control::MAX_APP_CONTROLS_PER_FIGURE;
#[cfg(test)]
use runmat_plot::plots::app_grid::GridCell;
use runmat_plot::plots::app_grid::{GridSpec, GridTrack, MAX_GRID_TRACKS};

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
            if array.len() <= MAX_APP_CONTROLS_PER_FIGURE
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
            )
        {
            return Err(failure(name, "Children contains an unrelated app handle"));
        }
        // Scene painting and the topology below use back-to-front order.
        requested.push(child.receiver().clone());
    }
    let (source, roots, order) = {
        let guard = registry();
        let state = selection
            .validate(&guard)
            .map_err(|error| map_figure_error(name, error))?;
        let slot = owned_slot(runtime, selection, state, name)?;
        let visible = visible_children(&guard, state, runtime, slot, name)?;
        if visible.len() != requested.len() {
            return Err(failure(
                name,
                "Children must permute exactly the visible children",
            ));
        }
        let mut seen = [false; MAX_APP_CONTROLS_PER_FIGURE];
        let mut order = Vec::with_capacity(visible.len());
        for child in &requested {
            let index = visible
                .iter()
                .position(|entry| entry.entry.receiver.shares_lease(child))
                .ok_or_else(|| {
                    failure(name, "Children contains an unrelated or hidden app handle")
                })?;
            if std::mem::replace(&mut seen[index], true) {
                return Err(failure(
                    name,
                    "Children contains the same app handle more than once",
                ));
            }
            order.push(index);
        }
        work.check()?;
        if order.iter().copied().eq(0..order.len()) {
            return Ok(());
        }
        let roots = visible
            .iter()
            .map(|entry| entry.frame.slot)
            .collect::<Vec<_>>();
        (state.figure.snapshot(), roots, order)
    };
    let frames = reorder_visible_subtrees(source.app_control_frames(), &roots, &order);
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
            // HandleVisibility is nonvisual and can change during host
            // preflight without replacing the Figure snapshot.
            let visible = visible_children(guard, state, runtime, slot, name)?;
            if !visible
                .iter()
                .map(|entry| entry.frame.slot)
                .eq(roots.iter().copied())
                || order
                    .iter()
                    .zip(&requested)
                    .any(|(&index, child)| !visible[index].entry.receiver.shares_lease(child))
            {
                return Err(failure(name, "grid Children changed during reorder"));
            }
            #[cfg(any(test, feature = "menu-qualification"))]
            if order.iter().enumerate().any(|(destination, &source)| {
                source != destination
                    && !lifecycle::admits_live_control_mutation(state, roots[source])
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

fn visible_children<'a>(
    guard: &PlotRegistry,
    state: &'a FigureState,
    runtime: &RuntimeContext,
    slot: u32,
    name: &'static str,
) -> BuiltinResult<Vec<HierarchyControl<'a>>> {
    let owner = runtime.local_identity();
    let parent = HierarchyControl::at(state, owner, slot, name)?;
    if parent.frame.kind != AppControlKind::GridLayout {
        return Err(failure(name, "Children reassignment requires a GridLayout"));
    }
    let mut visible = discovery::direct_children(
        state,
        Some(&parent),
        owner,
        discovery::HandleDiscovery::selected(guard, runtime),
        name,
    )?;
    visible.reverse();
    Ok(visible)
}

fn reorder_visible_subtrees(
    frames: &[AppControlFrame],
    roots: &[u32],
    order: &[usize],
) -> Vec<AppControlFrame> {
    let mut group_of = [None; MAX_APP_CONTROLS_PER_FIGURE];
    for (group, &slot) in roots.iter().enumerate() {
        group_of[slot as usize] = Some(group);
    }
    let mut subtrees = vec![Vec::new(); roots.len()];
    // Parent-before-child order lets a descendant inherit its group in one
    // pass. Combining whole subtrees preserves that order even for a nested
    // grid whose descendants were added after other siblings.
    for frame in frames {
        let slot = frame.slot as usize;
        let group = group_of[slot].or_else(|| {
            frame
                .parent_slot
                .and_then(|parent| group_of[parent as usize])
        });
        group_of[slot] = group;
        if let Some(group) = group {
            subtrees[group].push(frame);
        }
    }
    let mut reordered = Vec::with_capacity(frames.len());
    for frame in frames {
        match group_of[frame.slot as usize] {
            None => reordered.push(frame.clone()),
            Some(group) if roots[group] == frame.slot => {
                reordered.extend(subtrees[order[group]].iter().map(|frame| (**frame).clone()));
            }
            Some(_) => {}
        }
    }
    reordered
}

pub(super) fn attach(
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

/// A request cannot delete tracks still occupied by a child. Leave that
/// axis intact instead of moving the children or silently dropping them.
pub(super) fn preserve_occupied_tracks(
    frames: &[AppControlFrame],
    edited: &mut AppControlFrame,
    old: &AppControlFrame,
) {
    let Some(old_spec) = &old.grid else { return };
    let (last_row, last_column) = frames
        .iter()
        .filter(|frame| frame.parent_slot == Some(old.slot))
        .filter_map(|frame| frame.grid_cell)
        .fold((0, 0), |(row, column), cell| {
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
        let slot = owned_slot(runtime, selection, state, name)?;
        layout_cell_in_state(state, slot, selection.receiver())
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
    assign_axes(runtime, &work, selection, row, column, name).await
}

/// Dotted assignment writes its intermediate receiver back to the child
/// after the Row/Column setter has run. That exact owned view is already
/// installed; accepting it never changes the child or admits a foreign view.
pub(super) fn reaccept_layout(
    runtime: &RuntimeContext,
    work: &CoordinateWork<'_>,
    child: &GraphicsPropertySelection,
    options: &Value,
    name: &'static str,
) -> BuiltinResult<()> {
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
            || layout_cell_in_state(state, slot, options.receiver()).is_none()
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
        "scrollable" => {
            if language::on_off(value, name)? {
                return Err(failure(
                    name,
                    "selected grid presenters do not support scrolling",
                ));
            }
        }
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
        "scrollable" => Ok(Value::Bool(false)),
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
