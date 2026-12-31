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
    pub(crate) has_menus: bool,
    pub(crate) tag: String,
    /// UserData resolved in the active Runtime; `None` reads as `[]`.
    pub(crate) user_data: Option<runmat_value::Value>,
    /// ThemeChangedFcn as authored; '' when none is set.
    pub(crate) theme_changed_fcn: BuiltinResult<runmat_value::Value>,
    pub(crate) units: FigureUnits,
    pub(crate) waitbar: Option<WaitbarState>,
}

pub(crate) struct AxesPropertySnapshot {
    pub(crate) parent_receiver: Option<GraphicsReceiverRef>,
    pub(crate) selection: Option<GraphicsPropertySelection>,
    pub(crate) handle: FigureHandle,
    pub(crate) index: usize,
    pub(crate) alias: Option<f64>,
    pub(crate) meta: runmat_plot::plots::AxesMetadata,
    pub(crate) axes: FigureAxesState,
    pub(crate) derived: AxesDerivedReadback,
    pub(crate) prepared_automatic_ticks: [Option<runmat_plot::core::plot_utils::MajorTicks>; 2],
    pub(crate) decorations: [Option<f64>; 10],
    /// Chart handles in `Children` order, read only when requested.
    pub(crate) children: Vec<f64>,
}

/// The geometry needed by the canonical property projection. Reading a
/// stored property never needs to materialize plot data.
#[derive(Clone, Copy)]
pub(crate) enum AxesDerivedQuery {
    None,
    All,
    XyLimits,
    ZLimits,
    ColorLimits,
    XTicks,
    YTicks,
    XTickLabels,
    YTickLabels,
}

pub(crate) struct AxesDerivedReadback {
    pub(crate) display_bounds: AxisDisplayBoundsSnapshot,
    pub(crate) x_limits: Option<(f64, f64)>,
    pub(crate) y_limits: Option<(f64, f64)>,
    pub(crate) z_limits: Option<(f64, f64)>,
    pub(crate) color_limits: Option<(f64, f64)>,
}

#[derive(Clone, Copy)]
pub(crate) enum AxesLimitProperty {
    X,
    Y,
    Z,
    Color,
}

impl AxesDerivedReadback {
    pub(crate) fn limit(&self, property: AxesLimitProperty) -> Option<(f64, f64)> {
        match property {
            AxesLimitProperty::X => self.x_limits,
            AxesLimitProperty::Y => self.y_limits,
            AxesLimitProperty::Z => self.z_limits.or(Some((0.0, 1.0))),
            AxesLimitProperty::Color => self.color_limits,
        }
    }
}

fn project_readback(
    meta: &runmat_plot::plots::AxesMetadata,
    xy: Option<runmat_plot::core::BoundingBox>,
    auto_z: Option<runmat_plot::core::BoundingBox>,
    color: Option<runmat_plot::plots::surface::ScalarColorRange>,
) -> AxesDerivedReadback {
    let display_bounds =
        xy.and_then(|bounds| runmat_plot::plots::figure::display_bounds_2d(bounds, Some(meta)));
    AxesDerivedReadback {
        display_bounds,
        x_limits: displayed_xy_limit(display_bounds, LinkAxesAxis::X)
            .or(meta.x_limits)
            .or(Some(empty_axes_limits(meta.x_log))),
        y_limits: displayed_xy_limit(display_bounds, LinkAxesAxis::Y)
            .or(meta.y_limits)
            .or(Some(empty_axes_limits(meta.y_log))),
        z_limits: meta.z_limits.or_else(|| {
            auto_z.map(|bounds| super::axes_modes::z_limits_from_data(bounds, Some(meta)))
        }),
        color_limits: color.and_then(super::axes_modes::displayed_color_limits),
    }
}

/// Limits an Axes with no data reports, as MATLAB does: [0 1] on a linear
/// ruler and [1 10] on a log ruler. Reading them and setting them back works.
pub(super) fn empty_axes_limits(log: bool) -> (f64, f64) {
    if log {
        (1.0, 10.0)
    } else {
        (0.0, 1.0)
    }
}

/// The outer option denotes proof from the exact commit. An empty Axes reads
/// the MATLAB empty-axes limits (see `empty_axes_limits`).
#[cfg(any(all(feature = "gui", not(target_arch = "wasm32")), runmat_surface_host))]
pub(crate) fn committed_axes_limit(
    figure: &Figure,
    index: usize,
    meta: &runmat_plot::plots::AxesMetadata,
    property: AxesLimitProperty,
) -> Option<Option<(f64, f64)>> {
    use runmat_plot::plots::surface::ScalarColorRange;
    let (xy, auto_z, color) = match property {
        AxesLimitProperty::X | AxesLimitProperty::Y => {
            let geometry = figure.committed_axes_geometry(index)?;
            (Some(geometry.data_bounds), None, None)
        }
        AxesLimitProperty::Z if meta.z_limits.is_some() => (None, None, None),
        AxesLimitProperty::Z => {
            let geometry = figure.committed_axes_geometry(index)?;
            (
                None,
                geometry.has_3d_content.then_some(geometry.data_bounds),
                None,
            )
        }
        AxesLimitProperty::Color => {
            let range = match meta.color_limits {
                Some((lo, hi)) => ScalarColorRange::Known(lo, hi),
                None => figure.committed_axes_geometry(index)?.scalar_color_range,
            };
            if range == ScalarColorRange::Unavailable {
                return None;
            }
            (None, None, Some(range))
        }
    };
    Some(project_readback(meta, xy, auto_z, color).limit(property))
}

pub(crate) fn axes_property_snapshot_alias(
    handle: FigureHandle,
    index: usize,
    decorations: &[PlotObjectKind],
    with_children: bool,
    with_alias: bool,
    query: AxesDerivedQuery,
) -> Result<AxesPropertySnapshot, FigureError> {
    axes_snapshot_from_registry(
        &mut registry(),
        handle,
        index,
        None,
        decorations,
        with_children,
        with_alias,
        query,
    )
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
    let selection = if state.has_menu_discovery()
        || (state.figure.kind() == FigureKind::Plot
            && !state.figure.app_control_frames().is_empty())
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
        with_children: bool,
        with_alias: bool,
        query: AxesDerivedQuery,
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
            with_children,
            with_alias,
            query,
        )
    }
    pub(crate) fn figure_snapshot(
        &self,
        with_sg_title: bool,
    ) -> Result<FigurePropertySnapshot, FigureError> {
        if !matches!(self.receiver().kind(), GraphicsReceiverKind::Figure { .. }) {
            return Err(FigureError::InvalidPlotObjectHandle);
        }
        let mut registry = registry();
        self.validate(&registry)?;
        figure_snapshot_from_registry(
            &mut registry,
            self.figure_handle(),
            Some(self.clone()),
            with_sg_title,
        )
    }
}

fn axes_snapshot_from_registry(
    registry: &mut PlotRegistry,
    handle: FigureHandle,
    index: usize,
    selection: Option<GraphicsPropertySelection>,
    decorations: &[PlotObjectKind],
    with_children: bool,
    with_alias: bool,
    query: AxesDerivedQuery,
) -> Result<AxesPropertySnapshot, FigureError> {
    let mut selected = [None; 10];
    for &kind in decorations {
        selected[kind as usize] =
            decoration::decoration_handle_in_registry(registry, handle, index, kind)?;
    }
    let alias = with_alias
        .then(|| graphics_receiver::publish_axes_alias_in_registry(registry, handle, index))
        .transpose()?;
    let children = if with_children {
        super::axes_chart_children_in_registry(registry, handle, index)
    } else {
        Vec::new()
    };
    let state = registry
        .figures
        .get_mut(&handle)
        .ok_or(FigureError::InvalidAxesHandle)?;
    validate_axes_index(state, index)?;
    let meta = super::axes_metadata_for_read(&state.figure, index)
        .ok_or(FigureError::InvalidAxesHandle)?;
    let use_xy = match query {
        AxesDerivedQuery::All | AxesDerivedQuery::XyLimits => true,
        AxesDerivedQuery::XTicks => meta.x_ticks.is_none(),
        AxesDerivedQuery::YTicks => meta.y_ticks.is_none(),
        AxesDerivedQuery::XTickLabels => meta.x_tick_labels.is_none() && meta.x_ticks.is_none(),
        AxesDerivedQuery::YTickLabels => meta.y_tick_labels.is_none() && meta.y_ticks.is_none(),
        _ => false,
    };
    use runmat_plot::plots::figure::AxisTickDimension;
    let prepared_automatic_ticks = [AxisTickDimension::X, AxisTickDimension::Y].map(|axis| {
        let requires_auto = match axis {
            AxisTickDimension::X => {
                meta.x_ticks.is_none()
                    && matches!(
                        query,
                        AxesDerivedQuery::All
                            | AxesDerivedQuery::XTicks
                            | AxesDerivedQuery::XTickLabels
                    )
            }
            AxisTickDimension::Y => {
                meta.y_ticks.is_none()
                    && matches!(
                        query,
                        AxesDerivedQuery::All
                            | AxesDerivedQuery::YTicks
                            | AxesDerivedQuery::YTickLabels
                    )
            }
        };
        requires_auto
            .then(|| {
                state
                    .figure
                    .committed_automatic_axis_ticks(index, axis)
                    .copied()
            })
            .flatten()
    });
    let use_z = matches!(query, AxesDerivedQuery::All | AxesDerivedQuery::ZLimits);
    let use_color = matches!(query, AxesDerivedQuery::All | AxesDerivedQuery::ColorLimits);
    let geometry = (use_xy || use_z || use_color)
        .then(|| state.figure.committed_axes_geometry(index))
        .flatten();
    let auto_z = use_z
        && meta.z_limits.is_none()
        && geometry.map_or_else(
            || state.figure.axes_has_3d_content(index),
            |geometry| geometry.has_3d_content,
        );
    let bounds = (use_xy || auto_z).then(|| {
        geometry.map_or_else(
            || state.figure.data_bounds_for_axes(index),
            |geometry| geometry.data_bounds,
        )
    });
    let color = use_color.then(|| match (meta.color_limits, geometry) {
        (Some((lo, hi)), _) => runmat_plot::plots::surface::ScalarColorRange::Known(lo, hi),
        (None, Some(geometry)) => geometry.scalar_color_range,
        (None, None) => super::axes_modes::color_limits_for_state_axes(state, index),
    });
    let derived = project_readback(
        &meta,
        bounds.filter(|_| use_xy),
        bounds.filter(|_| auto_z),
        color,
    );
    Ok(AxesPropertySnapshot {
        parent_receiver: state
            .figure_receiver
            .clone()
            .filter(|_| state.figure_value.is_some()),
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
        decorations: selected,
        children,
        derived,
        prepared_automatic_ticks,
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
    let active = registry
        .figures
        .get(&handle)
        .filter(|state| !state.has_unclaimed_viewport())
        .and_then(|state| {
            state
                .figure
                .axes_is_live(state.active_axes)
                .then_some(state.active_axes)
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
        position: state.position_for_property(),
        axes,
        current_axes,
        sg_title,
        has_menus: state.has_menu_discovery(),
        tag: state.tag.clone(),
        user_data: state
            .user_data
            .as_ref()
            .and_then(|token| token.resolve_in_context(crate::context::legacy::active().as_ref())),
        theme_changed_fcn: super::figure_theme_callback::authored(state),
        units: state.units,
        waitbar: state.waitbar.clone(),
    })
}
