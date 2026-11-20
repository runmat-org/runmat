//! Applied style configurations belong to the exact live table. A renderer
//! only receives the bounded visual projection of this ordered list.

use super::*;
use crate::builtins::plotting::properties::{select_graphics_property, ui_style};
use crate::builtins::table::table_from_columns;
use runmat_plot::plots::figure::{UiTableCellStyle, UiTableStyleLayer, UiTableStyleTarget};
use runmat_types::standard::UI_STYLE;
use runmat_value::{CellArray, ObjectArray, StringArray, Tensor};

const ADD: &str = "addStyle";
const REMOVE: &str = "removeStyle";
const READ: &str = "StyleConfigurations";
const MAX_SELECTORS: usize = UiTablePresentation::MAX_ROWS * UiTablePresentation::MAX_COLUMNS;

/// One-based target coordinates at the staged runtime boundary.
#[derive(Clone, Copy)]
pub(crate) enum Target<'a> {
    Table,
    Rows(&'a [usize]),
    Columns(&'a [usize]),
    Cells(&'a [[usize; 2]]),
}

#[derive(Clone)]
pub(crate) struct AppliedStyle {
    /// Each application is one order number, regardless of the list length.
    /// Selectors retain their input order, including entries beyond preview.
    pub(crate) targets: Box<[UiTableStyleTarget]>,
    pub(crate) style: UiTableCellStyle,
    object: GraphicsValueToken,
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
        let (target, index) = index_value(&entry.targets)?;
        targets.push(target.to_owned());
        indices.push(index);
        let stored = entry
            .object
            .resolve_in_context(Some(runtime))
            .ok_or_else(|| style_error(READ, "applied Style has retired"))?;
        objects.push(ui_style::style_object(runtime, &stored, READ)?.clone());
    }
    let result = table_from_columns(
        vec!["Target".into(), "TargetIndex".into(), "Style".into()],
        vec![
            Value::StringArray(StringArray::new(targets, shape.to_vec()).map_err(read_error)?),
            Value::Cell(CellArray::new(indices, count, 1).map_err(read_error)?),
            Value::ObjectArray(
                ObjectArray::from_objects(UI_STYLE, objects, shape.to_vec()).map_err(read_error)?,
            ),
        ],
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

pub(crate) async fn add(
    runtime: &RuntimeContext,
    table: &Value,
    target: Target<'_>,
    style: &Value,
) -> BuiltinResult<()> {
    let work = CoordinateWork::admit(Some(runtime), ADD)?;
    let selected = SelectedTable::capture(runtime, table, ADD)?;
    if selected.ordered.len() >= UiTablePresentation::MAX_STYLE_LAYERS {
        return Err(style_error(
            ADD,
            "table has reached its applied style bound",
        ));
    }
    let targets = checked_targets(target, selected.preview(ADD)?)?;
    let paint = ui_style::prepare_table_style(runtime, style)?;
    let mut retirement = retire_revoked_values_on_exit(Some(runtime));
    let object = {
        let _scope = runtime.enter();
        retain_value_in_context(Some(runtime), style.clone(), ADD)?
    };
    retirement.arm();
    let mut ordered = selected.ordered.to_vec();
    ordered.push(AppliedStyle {
        targets,
        style: paint,
        object,
    });
    commit(runtime, &work, selected, ordered, ADD).await
}

pub(crate) async fn remove(
    runtime: &RuntimeContext,
    table: &Value,
    order: Option<&[usize]>,
) -> BuiltinResult<()> {
    let work = CoordinateWork::admit(Some(runtime), REMOVE)?;
    let mut retirement = retire_revoked_values_on_exit(Some(runtime));
    retirement.arm();
    let selected = SelectedTable::capture(runtime, table, REMOVE)?;
    let ordered = match order {
        None if selected.ordered.is_empty() => {
            selected
                .selection
                .ensure_current()
                .map_err(|cause| map_figure_error(REMOVE, cause))?;
            return work.check();
        }
        None => Vec::new(),
        Some(order) => {
            let count = selected.ordered.len();
            if order.is_empty()
                || order.len() > UiTablePresentation::MAX_STYLE_LAYERS
                || order.iter().any(|&index| index == 0 || index > count)
            {
                return Err(style_error(REMOVE, "invalid applied style order number"));
            }
            selected
                .ordered
                .iter()
                .enumerate()
                .filter(|(index, _)| !order.contains(&(index + 1)))
                .map(|(_, entry)| entry.clone())
                .collect()
        }
    };
    commit(runtime, &work, selected, ordered, REMOVE).await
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
        Target::Cells(cells) => cells.len(),
    };
    if count == 0 || count > MAX_SELECTORS {
        return Err(invalid());
    }
    let mut targets = Vec::with_capacity(count);
    let index = |value: usize, bound: usize| {
        if (1..=bound).contains(&value) && (value as u64) <= (1u64 << 53) {
            Ok(value - 1)
        } else {
            Err(invalid())
        }
    };
    match target {
        Target::Table => unreachable!("whole table target has one renderer selector"),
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
                    style: applied.style,
                });
            }
        }
    }
    Ok(layers)
}

async fn commit(
    runtime: &RuntimeContext,
    work: &CoordinateWork<'_>,
    selected: SelectedTable,
    ordered: Vec<AppliedStyle>,
    builtin: &'static str,
) -> BuiltinResult<()> {
    work.check()?;
    let service = runtime
        .service_ports()
        .require_graphics_presentation(builtin)
        .map_err(crate::context::RuntimeCapabilityError::into_runtime_error)?
        .clone();
    let layers = projected_layers(&ordered, selected.preview(builtin)?, builtin)?;
    let projection = selected
        .source
        .prepare_ui_table_style_replacement(selected.id, layers)
        .map_err(|detail| style_error(builtin, detail))?;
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
    let entry = {
        let mut guard = registry();
        let current = selected
            .selection
            .validate(&guard)
            .map_err(|cause| map_figure_error(builtin, cause))?;
        owned_entry(
            current,
            selected.id,
            selected.selection.receiver(),
            runtime,
            builtin,
        )?;
        if current.revision != selected.revision
            || !FigureOwner::ptr_eq(&current.figure.snapshot(), &selected.source)
        {
            return Err(style_error(
                builtin,
                "table scene changed before style commit",
            ));
        }
        let state = get_state_mut(&mut guard, owner);
        state
            .ui_table_receivers
            .get_mut(&selected.id)
            .expect("exact table remains in the same Figure transaction")
            .styles = ordered;
        state.figure = candidate.into();
        state.revision = state.revision.wrapping_add(1);
        FigureSnapshotEntry {
            handle: owner,
            revision: state.revision,
            scene_lease: state.scene_lease.clone(),
            figure: state.figure.snapshot(),
        }
    };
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
