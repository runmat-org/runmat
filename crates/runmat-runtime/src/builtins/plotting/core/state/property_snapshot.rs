//! Coherent metadata snapshots selected under the actual registry owner.

use super::*;

pub(crate) struct FigurePropertySnapshot {
    pub(crate) selection: Option<GraphicsPropertySelection>,
    pub(crate) handle: FigureHandle,
    pub(crate) figure: super::shared_figure::FigureOwner,
    pub(crate) position: [f64; 4],
    pub(crate) axes: Vec<f64>,
    pub(crate) current_axes: Option<f64>,
    pub(crate) sg_title: Option<f64>,
    pub(crate) tag: String,
    pub(crate) waitbar: Option<WaitbarState>,
}

pub(crate) struct AxesPropertySnapshot {
    pub(crate) selection: Option<GraphicsPropertySelection>,
    pub(crate) handle: FigureHandle,
    pub(crate) index: usize,
    pub(crate) alias: Option<f64>,
    pub(crate) meta: runmat_plot::plots::AxesMetadata,
    pub(crate) axes: FigureAxesState,
    pub(crate) display_bounds: AxisDisplayBoundsSnapshot,
    pub(crate) x_limits: Option<(f64, f64)>,
    pub(crate) y_limits: Option<(f64, f64)>,
    pub(crate) z_limits: Option<(f64, f64)>,
    pub(crate) color_limits: Option<(f64, f64)>,
    pub(crate) decorations: [Option<f64>; 10],
}

pub(crate) fn axes_property_snapshot_alias(
    handle: FigureHandle,
    index: usize,
    decorations: &[PlotObjectKind],
    with_alias: bool,
) -> Result<AxesPropertySnapshot, FigureError> {
    axes_snapshot_from_registry(&mut registry(), handle, index, None, decorations, with_alias)
}

pub(crate) fn figure_property_snapshot_alias(
    handle: FigureHandle,
    with_sg_title: bool,
) -> Result<FigurePropertySnapshot, FigureError> {
    let mut registry = registry();
    let state = registry
        .figures
        .get(&handle)
        .ok_or(FigureError::InvalidHandle(handle.as_u32()))?;
    let selection = if state.figure.kind() == FigureKind::Plot
        && !state.figure.app_control_frames().is_empty()
    {
        let receiver = state
            .figure_receiver
            .clone()
            .ok_or(FigureError::InvalidHandle(handle.as_u32()))?;
        Some(GraphicsPropertySelection::capture_in_registry(
            receiver, &registry,
        )?)
    } else {
        None
    };
    figure_snapshot_from_registry(&mut registry, handle, selection, with_sg_title)
}

impl GraphicsPropertySelection {
    pub(crate) fn axes_snapshot(
        &self,
        decorations: &[PlotObjectKind],
        with_alias: bool,
    ) -> Result<AxesPropertySnapshot, FigureError> {
        let GraphicsReceiverKind::Axes { index, .. } = self.receiver().kind() else {
            return Err(FigureError::InvalidAxesHandle);
        };
        let mut registry = registry();
        self.validate(&registry)?;
        axes_snapshot_from_registry(
            &mut registry,
            self.figure_handle(),
            index,
            Some(self.clone()),
            decorations,
            with_alias,
        )
    }
    pub(crate) fn figure_snapshot(&self, with_sg_title: bool) -> Result<FigurePropertySnapshot, FigureError> {
        if !matches!(self.receiver().kind(), GraphicsReceiverKind::Figure { .. }) {
            return Err(FigureError::InvalidPlotObjectHandle);
        }
        let mut registry = registry();
        self.validate(&registry)?;
        figure_snapshot_from_registry(&mut registry, self.figure_handle(), Some(self.clone()), with_sg_title)
    }
}

fn axes_snapshot_from_registry(
    registry: &mut PlotRegistry,
    handle: FigureHandle,
    index: usize,
    selection: Option<GraphicsPropertySelection>,
    decorations: &[PlotObjectKind],
    with_alias: bool,
) -> Result<AxesPropertySnapshot, FigureError> {
    let mut selected = [None; 10];
    for &kind in decorations {
        selected[kind as usize] = decoration::decoration_handle_in_registry(registry, handle, index, kind)?;
    }
    let alias = with_alias
        .then(|| graphics_receiver::publish_axes_alias_in_registry(registry, handle, index))
        .transpose()?;
    let state = registry
        .figures
        .get_mut(&handle)
        .ok_or(FigureError::InvalidAxesHandle)?;
    validate_axes_index(state, index)?;
    let meta = super::axes_metadata_for_read(&state.figure, index)
        .ok_or(FigureError::InvalidAxesHandle)?;
    let display_bounds = display_bounds_for_state_axes(state, index);
    let x_limits = displayed_xy_limit(display_bounds, LinkAxesAxis::X).or(meta.x_limits);
    let y_limits = displayed_xy_limit(display_bounds, LinkAxesAxis::Y).or(meta.y_limits);
    let z_limits = super::axes_modes::z_limits_for_state_axes(state, index);
    let color_limits = super::axes_modes::displayed_color_limits(
        super::axes_modes::color_limits_for_state_axes(state, index),
    );
    Ok(AxesPropertySnapshot {
        selection,
        handle,
        index,
        alias,
        meta,
        axes: FigureAxesState {
            handle,
            rows: state.figure.axes_rows.max(1),
            cols: state.figure.axes_cols.max(1),
            active_index: state.active_axes,
        },
        display_bounds,
        x_limits,
        y_limits,
        z_limits,
        color_limits,
        decorations: selected,
    })
}

fn figure_snapshot_from_registry(
    registry: &mut PlotRegistry,
    handle: FigureHandle,
    selection: Option<GraphicsPropertySelection>,
    with_sg_title: bool,
) -> Result<FigurePropertySnapshot, FigureError> {
    let sg_title = if with_sg_title {
        decoration::decoration_handle_in_registry(registry, handle, 0, PlotObjectKind::SuperTitle)?
    } else {
        None
    };
    let mut axes = axes_handles_from_registry(registry, handle)?;
    axes.extend(super::colorbar::handles_in_registry(registry, handle));
    let active = registry.figures.get(&handle).and_then(|state| {
        state.figure.axes_is_live(state.active_axes).then_some(state.active_axes)
    });
    let current_axes = active
        .map(|index| graphics_receiver::publish_axes_alias_in_registry(registry, handle, index))
        .transpose()?;
    let state = registry
        .figures
        .get(&handle)
        .ok_or(FigureError::InvalidHandle(handle.as_u32()))?;
    Ok(FigurePropertySnapshot {
        selection,
        handle,
        figure: state.figure.snapshot(),
        position: {
            let authored = state.figure.position;
            #[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
            let authored = state.observed_native_position.unwrap_or(authored);
            authored
        },
        axes,
        current_axes,
        sg_title,
        tag: state.tag.clone(),
        waitbar: state.waitbar.clone(),
    })
}
