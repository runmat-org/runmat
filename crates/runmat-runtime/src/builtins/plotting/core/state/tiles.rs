use super::*;
/// Track selections by live axes aliases so deletion frees the corresponding tiles.
pub(super) struct TileLayout {
    id: u32,
    rows: u32,
    cols: u32,
    used: Vec<(runmat_plot::plots::AxesGridCell, u64)>,
}

pub(crate) fn start_tile_layout(
    property: &PropertyMutationTarget,
    rows: u32,
    cols: u32,
) -> BuiltinResult<(FigureHandle, u32)> {
    static NEXT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(1);
    let id = NEXT
        .fetch_update(
            std::sync::atomic::Ordering::Relaxed,
            std::sync::atomic::Ordering::Relaxed,
            |n| n.checked_add(1),
        )
        .map_err(|_| {
            crate::builtins::plotting::plotting_error("tiledlayout", "layout identity exhausted")
        })?;
    let locate = || {
        property
            .registry(PropertyLocation::CurrentFigure)
            .map_err(|err| map_figure_error("tiledlayout", err))
    };
    let (handle, exists) = {
        let reg = locate()?;
        (reg.current, reg.figures.contains_key(&reg.current))
    };
    if exists {
        clear_figure_with_builtin("tiledlayout", Some(handle))?;
    } else {
        select_figure(handle);
    }
    let mut reg = locate()?;
    if reg.current != handle {
        return Err(crate::builtins::plotting::plotting_error(
            "tiledlayout",
            "figure selection changed",
        ));
    }
    let state = reg
        .figures
        .get_mut(&handle)
        .ok_or_else(|| crate::builtins::plotting::plotting_error("tiledlayout", "figure closed"))?;
    state.tiles = Some(TileLayout {
        id,
        rows,
        cols,
        used: Vec::new(),
    });
    Ok((handle, id))
}

pub(crate) fn tile_figure(
    property: &PropertyMutationTarget,
    id: u32,
) -> Result<FigureHandle, FigureError> {
    let handle = registry()
        .figures
        .iter()
        .find_map(|(handle, state)| {
            state
                .tiles
                .as_ref()
                .filter(|layout| layout.id == id)
                .map(|_| *handle)
        })
        .ok_or(FigureError::InvalidAxesHandle)?;
    drop(property.registry(PropertyLocation::Figure(handle))?);
    Ok(handle)
}

pub(crate) fn select_tile(
    property: &PropertyMutationTarget,
    layout_id: Option<u32>,
    position: Option<u32>,
    span: [u32; 2],
) -> Result<f64, FigureError> {
    use runmat_plot::plots::AxesGridCell;
    if let Some(id) = layout_id {
        let handle = tile_figure(property, id)?;
        select_current_figure_if_exists_for_property(property, handle)?;
    }
    let (handle, id, mut used, region) = {
        let reg = property.registry(PropertyLocation::CurrentFigure)?;
        let handle = reg.current;
        let layout = reg
            .figures
            .get(&handle)
            .and_then(|s| s.tiles.as_ref())
            .filter(|l| layout_id.is_none_or(|id| id == l.id))
            .ok_or(FigureError::InvalidAxesHandle)?;
        let used = layout
            .used
            .iter()
            .copied()
            .filter(|(_, alias)| graphics_receiver::resolve_axes_alias(&reg, *alias).is_some())
            .collect::<Vec<_>>();
        let empty = || FigureError::InvalidSubplotGrid {
            rows: layout.rows as usize,
            cols: layout.cols as usize,
        };
        let count = layout.rows.checked_mul(layout.cols).ok_or_else(empty)?;
        let make = |index: u32| AxesGridCell {
            row_span: span[0],
            column_span: span[1],
            ..AxesGridCell::single(layout.rows, layout.cols, index)
        };
        let region = if let Some(pos) = position {
            let mut cell = make(pos.checked_sub(1).ok_or_else(empty)?);
            if !cell.is_valid() {
                return Err(empty());
            }
            if span == [1, 1] {
                if let Some((existing, _)) = used.iter().find(|(r, _)| r.index == cell.index) {
                    cell = *existing;
                }
            }
            cell
        } else {
            (0..count)
                .map(make)
                .find(|cell| cell.is_valid() && !used.iter().any(|(r, _)| cell.overlaps(*r)))
                .ok_or_else(empty)?
        };
        (handle, layout.id, used, region)
    };
    let axes = select_subplot_region_for_property(property, region)?;
    let mut reg = property.registry(PropertyLocation::Figure(handle))?;
    let layout = reg
        .figures
        .get_mut(&handle)
        .and_then(|s| s.tiles.as_mut())
        .filter(|l| l.id == id)
        .ok_or(FigureError::InvalidAxesHandle)?;
    used.retain(|(r, _)| !region.overlaps(*r));
    used.push((region, axes as u64));
    layout.used = used;
    Ok(axes)
}

/// Capture the scene under the same registry guard that authenticates
/// the caller's receiver. A reused figure number must never redirect an export.
pub(crate) struct ExportScene {
    pub(crate) handle: FigureHandle,
    pub(crate) axes: Option<usize>,
    pub(crate) scene: Figure,
}
pub(crate) fn export_scene(
    property: &PropertyMutationTarget,
    handle: FigureHandle,
    axes: Option<usize>,
    layout: Option<u32>,
) -> Result<ExportScene, FigureError> {
    let location = axes.map_or(PropertyLocation::Figure(handle), |i| {
        PropertyLocation::Axes(handle, i)
    });
    let reg = property.registry(location)?;
    let state = reg
        .figures
        .get(&handle)
        .ok_or(FigureError::StalePlotSnapshot)?;
    if layout.is_some_and(|id| !state.tiles.as_ref().is_some_and(|t| t.id == id))
        || axes.is_some_and(|i| !state.figure.axes_is_live(i))
    {
        return Err(FigureError::InvalidAxesHandle);
    }
    Ok(ExportScene {
        handle,
        axes,
        scene: state.figure.owned_clone(),
    })
}

/// Bind the exact alias selected by nexttile to a single GC object. Resolve
/// tokens outside the registry borrow and recheck the lease before publication.
pub(crate) fn tile_axes_object(
    alias: u64,
    runtime: Option<&crate::context::RuntimeContext>,
) -> BuiltinResult<runmat_value::Value> {
    let receiver = axes_receiver_for_alias(alias).ok_or_else(|| {
        crate::runtime_error::semantic_error(
            "graphics:ReceiverRetired",
            "Tile axes are no longer available in this session",
        )
    })?;
    retain_axes_object(receiver, runtime, "nexttile")
}

pub(super) fn retain_axes_object(
    receiver: GraphicsReceiverRef,
    runtime: Option<&crate::context::RuntimeContext>,
    builtin: &'static str,
) -> BuiltinResult<runmat_value::Value> {
    let stale = || {
        crate::runtime_error::semantic_error(
            "graphics:ReceiverRetired",
            "Axes are no longer available in this session",
        )
    };
    let GraphicsReceiverKind::Axes { figure, index } = receiver.kind() else {
        return Err(stale());
    };
    let handle = FigureHandle::from(figure);
    let existing = {
        let reg = registry();
        let entry = reg
            .figures
            .get(&handle)
            .and_then(|f| f.axes_receivers.get(&index))
            .filter(|e| e.receiver.shares_lease(&receiver))
            .ok_or_else(stale)?;
        entry.value.clone()
    };
    if let Some(token) = existing {
        return token.resolve_in_context(runtime).ok_or_else(stale);
    }
    let value = graphics_receiver::graphics_receiver_object_in_context(receiver.clone(), runtime)
        .map_err(|e| {
            crate::builtins::plotting::plotting_error_with_source(builtin, e.to_string(), e)
        })?
        .ok_or_else(stale)?;
    let root = crate::execution::RootedValue::in_optional_context(value, runtime)?;
    let token = callbacks::retain_value_in_context(runtime, root.value().clone(), builtin)?;
    let mut reg = registry();
    let entry = reg
        .figures
        .get_mut(&handle)
        .and_then(|f| f.axes_receivers.get_mut(&index))
        .filter(|e| e.receiver.shares_lease(&receiver) && e.value.is_none())
        .ok_or_else(stale)?;
    entry.value = Some(token);
    Ok(root.value().clone())
}
