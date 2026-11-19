//! Grid declaration, placement and property access on the selected app scene.

use super::*;
use runmat_plot::plots::app_grid::{GridCell, GridSpec, GridTrack, MAX_GRID_TRACKS};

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
    if child.grid_cell.is_some_and(|cell| spec.measures(cell)) && !child.has_intrinsic_grid_size() {
        return Err(failure(
            name,
            "nested grid fit requires an intrinsic container size",
        ));
    }
    Ok(())
}

/// A request cannot delete tracks still occupied by a child. Leave that
/// axis intact instead of moving the children or silently dropping them.
pub(super) fn preserve_occupied_tracks(
    frames: &mut [AppControlFrame],
    index: usize,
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
    if let Some(spec) = &mut frames[index].grid {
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
        let spec = child
            .parent_slot
            .and_then(|slot| frames.iter().find(|frame| frame.slot == slot))
            .and_then(|parent| parent.grid.as_ref())
            .filter(|spec| spec.contains(cell))
            .ok_or_else(|| failure(name, "grid placement exceeds the selected parent's tracks"))?;
        if spec.measures(cell) && !child.has_intrinsic_grid_size() {
            return Err(failure(
                name,
                "nested grid fit requires an intrinsic container size",
            ));
        }
    }
    if let Some(spec) = &child.grid {
        if frames.iter().any(|frame| {
            frame.parent_slot == Some(child.slot)
                && frame.grid_cell.is_some_and(|cell| spec.measures(cell))
                && !frame.has_intrinsic_grid_size()
        }) {
            return Err(failure(
                name,
                "nested grid fit requires an intrinsic container size",
            ));
        }
    }
    Ok(())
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
pub fn grid_layout_cell(runtime: &RuntimeContext, child: &Value) -> BuiltinResult<GridCell> {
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
pub async fn assign_grid_layout_axes(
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
            let defer = runtime.graphics_callback_mutation().is_some();
            let ((), updated) = update_frame(
                runtime,
                &work,
                &selection,
                NAME,
                |frame| {
                    let cell = frame
                        .grid_cell
                        .as_mut()
                        .ok_or_else(|| failure(NAME, "child is not placed in a grid"))?;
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
            complete_update(runtime, &work, updated, defer).await
        })
        .await
}
