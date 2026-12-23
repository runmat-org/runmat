//! Applied style configurations belong to the exact live table. A renderer
//! only receives the bounded visual projection of this ordered list.

use super::*;
use crate::builtins::plotting::properties::{select_graphics_property, ui_style};
use crate::builtins::table::builtins::live_table_columns;
use runmat_plot::plots::figure::{UiTableCellStyle, UiTableStyleLayer, UiTableStyleTarget};
use runmat_types::standard::UI_STYLE;
use runmat_value::{CellArray, CharArray, ObjectArray, StringArray, Tensor};
use std::{borrow::Cow, collections::HashMap};

const ADD: &str = "addStyle";
const REMOVE: &str = "removeStyle";
const READ: &str = "StyleConfigurations";
const MAX_SELECTORS: usize = UiTablePresentation::MAX_ROWS * UiTablePresentation::MAX_COLUMNS;
const MAX_EXACT_INDEX: u64 = 1 << 53;

/// Staged target arguments; numeric coordinates are one-based.
#[derive(Clone, Copy)]
pub(crate) enum Target<'a> {
    Table,
    Rows(&'a [usize]),
    Columns(&'a [usize]),
    ColumnNames(&'a Value),
    Cells(&'a [[usize; 2]]),
}

#[derive(Clone)]
pub(crate) struct AppliedStyle {
    /// Each application is one order number, regardless of the list length.
    /// Selectors retain their input order, including entries beyond preview.
    pub(crate) targets: Box<[UiTableStyleTarget]>,
    pub(crate) style: UiTableCellStyle,
    object: GraphicsValueToken,
    // Preserve the authored selector's type and shape. The renderer only
    // needs resolved positions, and MATLAB's named readback is unverified.
    column_names: Option<GraphicsValueToken>,
}

struct SelectedTable {
    selection: GraphicsPropertySelection,
    source: FigureOwner,
    revision: u64,
    id: u32,
    ordered: Arc<[AppliedStyle]>,
}

impl SelectedTable {
    fn capture(
        runtime: &RuntimeContext,
        table: &Value,
        builtin: &'static str,
    ) -> BuiltinResult<Self> {
        let selection = {
            let _scope = runtime.enter();
            select_graphics_property(table, builtin)?
                .ok_or_else(|| style_error(builtin, "expected a live app table handle"))?
        };
        Self::from_selection(runtime, selection, builtin)
    }

    fn from_selection(
        runtime: &RuntimeContext,
        selection: GraphicsPropertySelection,
        builtin: &'static str,
    ) -> BuiltinResult<Self> {
        let GraphicsReceiverKind::UiTable { id, .. } = selection.receiver().kind() else {
            return Err(style_error(builtin, "expected a live app table handle"));
        };
        let (source, revision, ordered) = {
            let guard = registry();
            let state = selection
                .validate(&guard)
                .map_err(|cause| map_figure_error(builtin, cause))?;
            let entry = owned_entry(state, id, selection.receiver(), runtime, builtin)?;
            (
                state.figure.snapshot(),
                state.revision,
                entry.styles.clone(),
            )
        };
        Ok(Self {
            selection,
            source,
            revision,
            id,
            ordered,
        })
    }

    fn preview(&self, builtin: &'static str) -> BuiltinResult<&UiTablePresentation> {
        self.source
            .as_ref()
            .ui_tables()
            .iter()
            .find(|table| table.id() == self.id)
            .ok_or_else(|| style_error(builtin, "selected table has no retained presentation"))
    }

    fn validate_original(
        &self,
        guard: &PlotRegistry,
        runtime: &RuntimeContext,
        builtin: &'static str,
    ) -> BuiltinResult<()> {
        let current = self
            .selection
            .validate(guard)
            .map_err(|cause| map_figure_error(builtin, cause))?;
        owned_entry(
            current,
            self.id,
            self.selection.receiver(),
            runtime,
            builtin,
        )?;
        if current.revision != self.revision
            || !FigureOwner::ptr_eq(&current.figure.snapshot(), &self.source)
        {
            return Err(style_error(
                builtin,
                "table scene changed before style commit",
            ));
        }
        Ok(())
    }
}

fn owned_entry<'a>(
    state: &'a FigureState,
    id: u32,
    receiver: &GraphicsReceiverRef,
    runtime: &RuntimeContext,
    builtin: &'static str,
) -> BuiltinResult<&'a AppTableEntry> {
    state
        .ui_table_receivers
        .get(&id)
        .filter(|entry| {
            entry.receiver.shares_lease(receiver) && entry.data.is_visible_to(Some(runtime))
        })
        .ok_or_else(|| {
            style_error(
                builtin,
                "app table belongs to another runtime or has retired",
            )
        })
}

#[cfg(test)]
pub(crate) fn read(runtime: &RuntimeContext, table: &Value) -> BuiltinResult<Arc<[AppliedStyle]>> {
    let work = CoordinateWork::admit(Some(runtime), READ)?;
    let selected = SelectedTable::capture(runtime, table, READ)?;
    work.check()?;
    selected
        .selection
        .ensure_current()
        .map_err(|cause| map_figure_error(READ, cause))?;
    Ok(selected.ordered)
}

/// The staged readback preserves application order and includes a typed Style
/// for every row, including rows outside the bounded renderer preview.
pub(crate) fn configurations(
    runtime: &RuntimeContext,
    table: &Value,
) -> BuiltinResult<RootedValue> {
    let work = CoordinateWork::admit(Some(runtime), READ)?;
    let selected = SelectedTable::capture(runtime, table, READ)?;
    let _scope = runtime.enter();
    let count = selected.ordered.len();
    let shape = [count, 1];
    let mut targets = Vec::with_capacity(count);
    let mut indices = Vec::with_capacity(count);
    let mut objects = Vec::with_capacity(count);
    for entry in selected.ordered.iter() {
        work.check()?;
        let (target, index) = match &entry.column_names {
            Some(names) => (
                "column",
                names
                    .resolve_in_context(Some(runtime))
                    .ok_or_else(|| style_error(READ, "applied column selector has retired"))?,
            ),
            None => index_value(&entry.targets)?,
        };
        targets.push(target.to_owned());
        indices.push(index);
        let stored = entry
            .object
            .resolve_in_context(Some(runtime))
            .ok_or_else(|| style_error(READ, "applied Style has retired"))?;
        objects.push(ui_style::style_object(runtime, &stored, READ)?.clone());
    }
    // R2026a Table, StyleConfigurations: Target is categorical (displayed
    // bare) and the rows are named by application order ('1', '2', ...),
    // the order removeStyle takes.
    let target_labels =
        Value::StringArray(StringArray::new(targets, shape.to_vec()).map_err(read_error)?);
    let target_column = crate::builtins::table::categorical_from_args(
        crate::call::FunctionArgumentView::from_slice(&[target_labels]),
    )?;
    let result = crate::builtins::table::table_from_columns_with_properties(
        vec!["Target".into(), "TargetIndex".into(), "Style".into()],
        vec![
            target_column,
            Value::Cell(CellArray::new(indices, count, 1).map_err(read_error)?),
            Value::ObjectArray(
                ObjectArray::from_objects(UI_STYLE, objects, shape.to_vec()).map_err(read_error)?,
            ),
        ],
        Some((1..=count).map(|order| order.to_string()).collect()),
    )?;
    let result = RootedValue::in_context(result, runtime)?;
    work.check()?;
    selected
        .selection
        .ensure_current()
        .map_err(|cause| map_figure_error(READ, cause))?;
    Ok(result)
}

fn index_value(targets: &[UiTableStyleTarget]) -> BuiltinResult<(&'static str, Value)> {
    use UiTableStyleTarget::*;

    let one_based = |n: usize| (n + 1) as f64;
    let unexpected = || style_error(READ, "applied style contains inconsistent selectors");
    let Some(first) = targets.first() else {
        return Err(unexpected());
    };
    if matches!(first, Table) && targets.len() == 1 {
        // No positional index is retained for whole-table mode. Its MATLAB
        // readback spelling still needs a reference check before publication.
        return Ok(("table", Value::from("")));
    }
    let mut values = Vec::with_capacity(targets.len());
    let (name, shape) = match first {
        Row { .. } => {
            for &target in targets {
                let Row { row } = target else {
                    return Err(unexpected());
                };
                values.push(one_based(row));
            }
            ("row", vec![1, targets.len()])
        }
        Column { .. } => {
            for &target in targets {
                let Column { column } = target else {
                    return Err(unexpected());
                };
                values.push(one_based(column));
            }
            ("column", vec![1, targets.len()])
        }
        Cell { .. } => {
            for &target in targets {
                let Cell { row, .. } = target else {
                    return Err(unexpected());
                };
                values.push(one_based(row));
            }
            for &target in targets {
                let Cell { column, .. } = target else {
                    return Err(unexpected());
                };
                values.push(one_based(column));
            }
            ("cell", vec![targets.len(), 2])
        }
        Table => return Err(unexpected()),
    };
    Ok((
        name,
        Value::Tensor(Tensor::new(values, shape).map_err(read_error)?),
    ))
}

fn read_error(detail: String) -> crate::RuntimeError {
    style_error(READ, &detail)
}

/// Staged language boundary for the documented UI table call forms. Named
/// columns are still resolved only after the table's actual Data is selected.
pub(crate) async fn add_arguments(
    runtime: &RuntimeContext,
    args: crate::call::FunctionArgumentView<'_>,
) -> BuiltinResult<()> {
    let work = CoordinateWork::admit(Some(runtime), ADD)?;
    let invalid = || {
        style_error(
            ADD,
            "expected a table and Style, with optional target and index",
        )
    };
    if !runmat_builtins::ADDSTYLE_DESCRIPTOR.accepts_input_count(args.len()) {
        return Err(invalid());
    }
    let (table, args) = args.split_first().ok_or_else(invalid)?;
    let (style, args) = args.split_first().ok_or_else(invalid)?;
    let positions;
    let cells;
    let target = match args.len() {
        0 => Target::Table,
        2 => {
            let selector = ui_style::text("table target", &args[0])
                .map_err(|_| style_error(ADD, "expected 'table', 'row', 'column' or 'cell'"))?;
            let index = &args[1];
            if selector.eq_ignore_ascii_case("table") {
                if !ui_style::text("table index", index).is_ok_and(|index| index.is_empty()) {
                    return Err(style_error(ADD, "a whole-table index must be empty text"));
                }
                Target::Table
            } else if selector.eq_ignore_ascii_case("row") {
                positions = position_vector(index)?;
                Target::Rows(&positions)
            } else if selector.eq_ignore_ascii_case("column") {
                if matches!(
                    index,
                    Value::String(_) | Value::StringArray(_) | Value::CharArray(_) | Value::Cell(_)
                ) {
                    Target::ColumnNames(index)
                } else {
                    positions = position_vector(index)?;
                    Target::Columns(&positions)
                }
            } else if selector.eq_ignore_ascii_case("cell") {
                cells = cell_coordinates(index)?;
                Target::Cells(&cells)
            } else {
                return Err(style_error(
                    ADD,
                    "expected 'table', 'row', 'column' or 'cell'",
                ));
            }
        }
        _ => return Err(invalid()),
    };
    add_selected(runtime, &work, table, target, style).await
}

fn numeric_coordinate(value: runmat_value::NumericScalar) -> Option<usize> {
    // Keep exact integers exact, and use the same representable ceiling as
    // ordered readback. No conversion rounds a fractional or wide index.
    if let Some(integer) = value.into_int_value() {
        return integer
            .try_to_usize()
            .filter(|&index| index != 0 && (index as u64) <= MAX_EXACT_INDEX);
    }
    let number = value.materialize_f64();
    (number >= 1.0
        && number <= MAX_EXACT_INDEX.min(usize::MAX as u64) as f64
        && number.fract() == 0.0)
        .then_some(number as usize)
}

fn position_vector(value: &Value) -> BuiltinResult<Vec<usize>> {
    let mut positions = Vec::new();
    visit_positions(value, ADD, MAX_SELECTORS, |position| {
        positions.push(position);
        Ok(())
    })?;
    Ok(positions)
}

fn visit_positions(
    value: &Value,
    builtin: &'static str,
    limit: usize,
    mut visit: impl FnMut(usize) -> BuiltinResult<()>,
) -> BuiltinResult<()> {
    let invalid = || {
        style_error(
            builtin,
            "expected a bounded nonempty vector of positive integer indices",
        )
    };
    match value {
        Value::Num(number) => visit(
            numeric_coordinate(runmat_value::NumericScalar::F64(*number)).ok_or_else(invalid)?,
        ),
        Value::Int(integer) => {
            visit(numeric_coordinate(integer.clone().into()).ok_or_else(invalid)?)
        }
        Value::Tensor(indices)
            if (1..=limit).contains(&indices.len()) && is_vector_shape(indices.shape()) =>
        {
            for index in 0..indices.len() {
                visit(
                    indices
                        .numeric_value_at(index)
                        .and_then(numeric_coordinate)
                        .ok_or_else(invalid)?,
                )?;
            }
            Ok(())
        }
        _ => Err(invalid()),
    }
}

fn cell_coordinates(value: &Value) -> BuiltinResult<Vec<[usize; 2]>> {
    let invalid = || {
        style_error(
            ADD,
            "expected a bounded n-by-2 matrix of positive integer indices",
        )
    };
    let Value::Tensor(indices) = value else {
        return Err(invalid());
    };
    let [rows, 2, trailing @ ..] = indices.shape() else {
        return Err(invalid());
    };
    let rows = *rows;
    if !(1..=MAX_SELECTORS).contains(&rows)
        || rows.checked_mul(2) != Some(indices.len())
        || trailing.iter().any(|&extent| extent != 1)
    {
        return Err(invalid());
    }
    let index = |offset| {
        indices
            .numeric_value_at(offset)
            .and_then(numeric_coordinate)
            .ok_or_else(invalid)
    };
    (0..rows)
        .map(|row| Ok([index(row)?, index(row + rows)?]))
        .collect()
}

#[cfg(test)]
pub(crate) async fn add(
    runtime: &RuntimeContext,
    table: &Value,
    target: Target<'_>,
    style: &Value,
) -> BuiltinResult<()> {
    let work = CoordinateWork::admit(Some(runtime), ADD)?;
    add_selected(runtime, &work, table, target, style).await
}

async fn add_selected(
    runtime: &RuntimeContext,
    work: &CoordinateWork<'_>,
    table: &Value,
    target: Target<'_>,
    style: &Value,
) -> BuiltinResult<()> {
    work.check()?;
    let selected = SelectedTable::capture(runtime, table, ADD)?;
    if selected.ordered.len() >= UiTablePresentation::MAX_STYLE_LAYERS {
        return Err(style_error(
            ADD,
            "table has reached its applied style bound",
        ));
    }
    let preview = selected.preview(ADD)?;
    let named = match target {
        Target::ColumnNames(names) => Some(names),
        _ => None,
    };
    let targets = if let Some(names) = named {
        let data = read_data(&selected.selection, Some(runtime), ADD)?;
        checked_named_targets(work, names, &data, preview.total_columns())?
    } else {
        checked_targets(target, preview)?
    };
    let check_table = || selected.validate_original(&registry(), runtime, ADD);
    let paint = ui_style::prepare_table_style(runtime, work, style, check_table).await?;
    work.check()?;
    let mut retirement = retire_revoked_values_on_exit(Some(runtime));
    retirement.arm();
    let (object, column_names) = {
        let _scope = runtime.enter();
        (
            retain_value_in_context(Some(runtime), style.clone(), ADD)?,
            named
                .map(|source| retain_value_in_context(Some(runtime), source.clone(), ADD))
                .transpose()?,
        )
    };
    let mut ordered = selected.ordered.to_vec();
    ordered.push(AppliedStyle {
        targets,
        style: paint,
        object,
        column_names,
    });
    commit(runtime, work, selected, ordered, None, ADD).await
}

/// Remove by the original one-based position in this table's ordered
/// configurations. Omit the order to clear the selected table.
pub(crate) async fn remove_arguments(
    runtime: &RuntimeContext,
    args: crate::call::FunctionArgumentView<'_>,
) -> BuiltinResult<()> {
    let work = CoordinateWork::admit(Some(runtime), REMOVE)?;
    let invalid = || style_error(REMOVE, "expected a table with an optional style order");
    if !runmat_builtins::REMOVESTYLE_DESCRIPTOR.accepts_input_count(args.len()) {
        return Err(invalid());
    }
    let (table, args) = args.split_first().ok_or_else(invalid)?;
    work.check()?;
    let mut retirement = retire_revoked_values_on_exit(Some(runtime));
    retirement.arm();
    let selected = SelectedTable::capture(runtime, table, REMOVE)?;
    let ordered = match args.first() {
        None if selected.ordered.is_empty() => {
            selected.validate_original(&registry(), runtime, REMOVE)?;
            return work.check();
        }
        None => Vec::new(),
        Some(order) => {
            const LIMIT: usize = UiTablePresentation::MAX_STYLE_LAYERS;
            let mut removed = [false; LIMIT];
            visit_positions(order, REMOVE, LIMIT, |position| {
                let index = position - 1;
                if index >= selected.ordered.len() {
                    return Err(style_error(REMOVE, "invalid applied style order number"));
                }
                removed[index] = true;
                Ok(())
            })?;
            selected
                .ordered
                .iter()
                .enumerate()
                .filter(|(index, _)| !removed[*index])
                .map(|(_, entry)| entry.clone())
                .collect()
        }
    };
    commit(runtime, &work, selected, ordered, None, REMOVE).await
}

fn checked_targets(
    target: Target<'_>,
    preview: &UiTablePresentation,
) -> BuiltinResult<Box<[UiTableStyleTarget]>> {
    let rows = preview.total_rows();
    let columns = preview.total_columns();
    let invalid = || {
        style_error(
            ADD,
            "style target lies outside the table dimensions or bound",
        )
    };
    let count = match target {
        Target::Table => return Ok(Box::new([UiTableStyleTarget::Table])),
        Target::Rows(rows) => rows.len(),
        Target::Columns(columns) => columns.len(),
        Target::ColumnNames(_) => unreachable!("names require access to selected Data"),
        Target::Cells(cells) => cells.len(),
    };
    if count == 0 || count > MAX_SELECTORS {
        return Err(invalid());
    }
    let mut targets = Vec::with_capacity(count);
    let index = |value: usize, bound: usize| {
        if (1..=bound).contains(&value) && (value as u64) <= MAX_EXACT_INDEX {
            Ok(value - 1)
        } else {
            Err(invalid())
        }
    };
    match target {
        Target::Table | Target::ColumnNames(_) => unreachable!("target handled before coordinates"),
        Target::Rows(values) => {
            for &value in values {
                targets.push(UiTableStyleTarget::Row {
                    row: index(value, rows)?,
                });
            }
        }
        Target::Columns(values) => {
            for &value in values {
                targets.push(UiTableStyleTarget::Column {
                    column: index(value, columns)?,
                });
            }
        }
        Target::Cells(values) => {
            for &[row, column] in values {
                targets.push(UiTableStyleTarget::Cell {
                    row: index(row, rows)?,
                    column: index(column, columns)?,
                });
            }
        }
    }
    Ok(targets.into_boxed_slice())
}

fn named_selectors(value: &Value) -> BuiltinResult<Vec<Cow<'_, str>>> {
    let invalid = || style_error(ADD, "expected nonempty Data variable names");
    let chars = |name: &CharArray| -> BuiltinResult<String> {
        if !is_vector_shape(name.shape())
            || name.data().is_empty()
            || name.validate_layout().is_err()
        {
            return Err(invalid());
        }
        char::decode_utf16(name.data().iter().map(|unit| unit.raw()))
            .collect::<Result<String, _>>()
            .map_err(|_| invalid())
    };
    match value {
        Value::String(name) => name
            .as_str()
            .filter(|name| !name.is_empty())
            .map(|name| vec![Cow::Borrowed(name)])
            .ok_or_else(invalid),
        Value::CharArray(name) => Ok(vec![Cow::Owned(chars(name)?)]),
        Value::StringArray(names)
            if (1..=MAX_SELECTORS).contains(&names.data().len())
                && names.validate_layout().is_ok() =>
        {
            names
                .data()
                .iter()
                .map(|name| {
                    name.as_str()
                        .filter(|name| !name.is_empty())
                        .map(Cow::Borrowed)
                        .ok_or_else(invalid)
                })
                .collect()
        }
        Value::Cell(names)
            if (1..=MAX_SELECTORS).contains(&names.data().len())
                && is_vector_shape(names.shape())
                && names.validate_layout().is_ok() =>
        {
            names
                .data()
                .iter()
                .map(|item| {
                    let Value::CharArray(name) = item else {
                        return Err(invalid());
                    };
                    chars(name).map(Cow::Owned)
                })
                .collect()
        }
        _ => Err(invalid()),
    }
}

fn is_vector_shape(shape: &[usize]) -> bool {
    matches!(shape, [_])
        || matches!(shape, [rows, cols, trailing @ ..]
            if (*rows == 1 || *cols == 1) && trailing.iter().all(|&extent| extent == 1))
}

fn checked_named_targets(
    work: &CoordinateWork<'_>,
    selector: &Value,
    data: &Value,
    columns: usize,
) -> BuiltinResult<Box<[UiTableStyleTarget]>> {
    let Some((_, fields)) = live_table_columns(data).map_err(terminal)? else {
        return Err(style_error(
            ADD,
            "named columns require a built-in table as Data",
        ));
    };
    if fields.fields.len() != columns {
        return Err(style_error(
            ADD,
            "Data variable order disagrees with the table scene",
        ));
    }
    let requested = named_selectors(selector)?;
    let mut positions: HashMap<&str, Option<usize>> =
        requested.iter().map(|name| (name.as_ref(), None)).collect();
    for (column, name) in fields.fields.keys().enumerate() {
        work.check()?;
        let Some(position) = positions.get_mut(name) else {
            continue;
        };
        if position.replace(column).is_some() {
            return Err(style_error(ADD, "Data has an inconsistent named variable"));
        }
    }
    requested
        .iter()
        .map(|name| {
            positions
                .get(name.as_ref())
                .and_then(|column| *column)
                .map(|column| UiTableStyleTarget::Column { column })
                .ok_or_else(|| style_error(ADD, "named target is not a Data variable"))
        })
        .collect()
}

/// `set(t, 'Data', value)`: replace the live table's Data and its preview in
/// one scene commit. Position, grid placement and applied styles stay; a
/// style on a cell the new preview no longer shows is not painted.
pub(crate) async fn set_data(
    runtime: Option<&RuntimeContext>,
    table: &GraphicsPropertySelection,
    value: &Value,
    builtin: &'static str,
) -> BuiltinResult<()> {
    let runtime = runtime
        .ok_or_else(|| style_error(builtin, "setting table Data requires the original Runtime"))?;
    let work = CoordinateWork::admit(Some(runtime), builtin)?;
    let selected = SelectedTable::from_selection(runtime, table.clone(), builtin)?;
    let position = selected.preview(builtin)?.position();
    let preview =
        crate::builtins::table::builtins::project_live_table_data(selected.id, position, value)?;
    work.check()?;
    let mut retirement = retire_revoked_values_on_exit(Some(runtime));
    retirement.arm();
    let data = {
        let _scope = runtime.enter();
        retain_value_in_context(Some(runtime), value.clone(), builtin)?
    };
    let ordered = selected.ordered.to_vec();
    commit(
        runtime,
        &work,
        selected,
        ordered,
        Some(DataReplacement { preview, data }),
        builtin,
    )
    .await
}

fn projected_layers(
    ordered: &[AppliedStyle],
    preview: &UiTablePresentation,
    builtin: &'static str,
) -> BuiltinResult<Vec<UiTableStyleLayer>> {
    let rows = preview.rows().len();
    let columns = preview.columns().len();
    let mut layers = Vec::new();
    if rows == 0 || columns == 0 {
        return Ok(layers);
    }
    for applied in ordered {
        for &target in applied.targets.iter() {
            let visible = match target {
                UiTableStyleTarget::Table => true,
                UiTableStyleTarget::Row { row } => row < rows,
                UiTableStyleTarget::Column { column } => column < columns,
                UiTableStyleTarget::Cell { row, column } => row < rows && column < columns,
            };
            if visible {
                if layers.len() == UiTablePresentation::MAX_STYLE_LAYERS {
                    return Err(style_error(
                        builtin,
                        "styled preview exceeds its paint layer bound",
                    ));
                }
                layers.push(UiTableStyleLayer {
                    target,
                    style: applied.style.clone(),
                });
            }
        }
    }
    Ok(layers)
}

/// A replacement Data value with its new preview.
struct DataReplacement {
    preview: UiTablePresentation,
    data: GraphicsValueToken,
}

async fn commit(
    runtime: &RuntimeContext,
    work: &CoordinateWork<'_>,
    selected: SelectedTable,
    ordered: Vec<AppliedStyle>,
    data: Option<DataReplacement>,
    builtin: &'static str,
) -> BuiltinResult<()> {
    work.check()?;
    selected.validate_original(&registry(), runtime, builtin)?;
    let service = runtime
        .service_ports()
        .require_graphics_presentation(builtin)
        .map_err(crate::context::RuntimeCapabilityError::into_runtime_error)?
        .clone();
    let (projection, data) = match data {
        None => {
            let layers = projected_layers(&ordered, selected.preview(builtin)?, builtin)?;
            let projection = selected
                .source
                .prepare_ui_table_style_replacement(selected.id, layers)
                .map_err(|detail| style_error(builtin, detail))?;
            (projection, None)
        }
        Some(DataReplacement { preview, data }) => {
            // Applied styles keep their targets; only cells the new preview
            // shows are painted.
            let layers = projected_layers(&ordered, &preview, builtin)?;
            let projection = selected
                .source
                .prepare_ui_table_data_replacement(preview, layers)
                .map_err(|detail| style_error(builtin, detail))?;
            (projection, Some(data))
        }
    };
    let bytes = projection.retained_snapshot_bytes();
    let proposal =
        RuntimeGraphicsSceneProposal::from_property(&selected.selection, &selected.source, bytes)?;
    {
        let _scope = runtime.enter();
        service.admit_scene_update(&proposal)?;
    }
    work.check()?;
    let candidate = selected.source.clone_with_ui_table_projection(projection);
    if candidate
        .retained_snapshot_bytes()
        .is_none_or(|actual| actual > bytes)
    {
        return Err(style_error(
            builtin,
            "style scene exceeds the admitted bound",
        ));
    }
    let ordered: Arc<[AppliedStyle]> = ordered.into();
    work.check()?;
    let parent = selected.selection.figure_receiver().clone();
    let owner = selected.selection.figure_handle();
    let (entry, replaced) = {
        let mut guard = registry();
        selected.validate_original(&guard, runtime, builtin)?;
        // A table set inside a graphics callback commits that callback's
        // scene successor.
        let mutation = {
            let state = selected
                .selection
                .validate(&guard)
                .map_err(|cause| map_figure_error(builtin, cause))?;
            app_control::admitted_mutation(runtime, &selected.selection, state, builtin)?
                .map(|scope| (scope, state.scene_lease.clone()))
        };
        let state = get_state_mut(&mut guard, owner);
        let table = state
            .ui_table_receivers
            .get_mut(&selected.id)
            .expect("exact table remains in the same Figure transaction");
        table.styles = ordered;
        let replaced = data.map(|data| std::mem::replace(&mut table.data, data));
        state.figure = candidate.into();
        state.revision = state.revision.wrapping_add(1);
        if let Some((scope, predecessor)) = mutation {
            let recorded = scope.record_successor(&parent, &predecessor, &state.scene_lease);
            debug_assert!(recorded);
        }
        (
            FigureSnapshotEntry {
                handle: owner,
                revision: state.revision,
                scene_lease: state.scene_lease.clone(),
                figure: state.figure.snapshot(),
            },
            replaced,
        )
    };
    drop(replaced);
    drop(selected.source);
    let mut repaint = CommittedTableRepaint {
        runtime,
        entry,
        parent,
        acknowledged: false,
        builtin,
    };
    {
        use std::{future::Future, task::Poll};
        let still_current = || -> BuiltinResult<()> {
            work.check()?;
            let guard = registry();
            let current = guard
                .figures
                .get(&owner)
                .filter(|state| state.scene_lease.shares_lease(&repaint.entry.scene_lease))
                .ok_or_else(|| {
                    style_error(builtin, "table style scene retired during presentation")
                })?;
            owned_entry(
                current,
                selected.id,
                selected.selection.receiver(),
                runtime,
                builtin,
            )?;
            Ok(())
        };
        let mut presentation = std::pin::pin!(present(
            runtime,
            service.as_ref(),
            &repaint.entry,
            &repaint.parent,
        ));
        std::future::poll_fn(|cx| {
            if let Err(error) = still_current() {
                return Poll::Ready(Err(error));
            }
            match Future::poll(presentation.as_mut(), cx) {
                Poll::Pending => Poll::Pending,
                Poll::Ready(result) => Poll::Ready(result.and_then(|()| still_current())),
            }
        })
        .await?;
    }
    repaint.acknowledged = true;
    Ok(())
}

fn style_error(builtin: &'static str, detail: &str) -> RuntimeError {
    terminal(
        crate::build_runtime_error(format!("{builtin}: {detail}"))
            .with_builtin(builtin)
            .with_identifier("RunMat:graphics:AppTableStyle")
            .build(),
    )
}
