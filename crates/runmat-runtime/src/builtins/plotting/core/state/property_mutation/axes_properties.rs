//! Existing property algorithms at the selected registry transaction boundary.

use super::super::*;
use super::transactions::{with_decoration_mut, DecorationTransition};

pub(crate) fn set_axes_next_plot_for_property(
    property: &PropertyMutationTarget,
    handle: FigureHandle,
    index: usize,
    next: AxesNextPlot,
) -> Result<(), FigureError> {
    let (_, figure) = with_axes_target_mut_for_property(property, handle, index, |state| {
        state.figure.set_axes_next_plot(index, Some(next));
    })?;
    property.notify(handle, &figure, FigureEventKind::Updated)
}

pub(crate) fn set_grid_enabled_for_axes_for_property(
    property: &PropertyMutationTarget,

    handle: FigureHandle,
    axes_index: usize,
    enabled: bool,
    direction: Option<usize>,
) -> Result<(), FigureError> {
    let ((), figure_clone) =
        with_axes_target_mut_for_property(property, handle, axes_index, |state| {
            if let Some(i) = direction {
                let mut grid = state
                    .figure
                    .axes_metadata(axes_index)
                    .map(|m| m.major_grid_directions())
                    .unwrap_or([false; 3]);
                grid[i] = enabled;
                state.figure.set_axes_grid_directions(axes_index, grid);
            } else {
                state.figure.set_axes_grid_enabled(axes_index, enabled);
            }
        })?;
    property.notify(handle, &figure_clone, FigureEventKind::Updated)?;
    Ok(())
}

pub(crate) fn set_minor_grid_enabled_for_axes_for_property(
    property: &PropertyMutationTarget,

    handle: FigureHandle,
    axes_index: usize,
    enabled: bool,
) -> Result<(), FigureError> {
    let ((), figure_clone) =
        with_axes_target_mut_for_property(property, handle, axes_index, |state| {
            state
                .figure
                .set_axes_minor_grid_enabled(axes_index, enabled);
        })?;
    property.notify(handle, &figure_clone, FigureEventKind::Updated)?;
    Ok(())
}

pub(crate) fn set_box_enabled_for_axes_for_property(
    property: &PropertyMutationTarget,

    handle: FigureHandle,
    axes_index: usize,
    enabled: bool,
) -> Result<(), FigureError> {
    let ((), figure_clone) =
        with_axes_target_mut_for_property(property, handle, axes_index, |state| {
            state.figure.set_axes_box_enabled(axes_index, enabled);
        })?;
    property.notify(handle, &figure_clone, FigureEventKind::Updated)?;
    Ok(())
}

pub(crate) fn set_axes_style_for_axes_for_property(
    property: &PropertyMutationTarget,

    handle: FigureHandle,
    axes_index: usize,
    style: TextStyle,
) -> Result<(), FigureError> {
    let ((), figure_clone) =
        with_axes_target_mut_for_property(property, handle, axes_index, |state| {
            state.figure.set_axes_style(axes_index, style);
        })?;
    property.notify(handle, &figure_clone, FigureEventKind::Updated)?;
    Ok(())
}

pub(crate) fn set_color_limits_for_axes_for_property(
    property: &PropertyMutationTarget,

    handle: FigureHandle,
    axes_index: usize,
    limits: Option<(f64, f64)>,
) -> Result<(), FigureError> {
    let ((), figure_clone) =
        with_axes_target_mut_for_property(property, handle, axes_index, |state| {
            state.figure.set_axes_color_limits(axes_index, limits);
        })?;
    property.notify(handle, &figure_clone, FigureEventKind::Updated)?;
    Ok(())
}

pub(crate) fn set_legend_for_axes_for_property(
    property: &PropertyMutationTarget,

    handle: FigureHandle,
    axes_index: usize,
    edit: LegendEdit,
    labels: Option<&[String]>,
    style: Option<LegendStyle>,
) -> Result<f64, FigureError> {
    set_legend_subset_for_axes_for_property(property, handle, axes_index, edit, None, labels, style)
}

/// `legend(subset, labels)` names the `subset` plots in order; other plots in
/// the axes leave the legend. With no subset, labels go to the visible
/// plots in order.
pub(crate) fn set_legend_subset_for_axes_for_property(
    property: &PropertyMutationTarget,
    handle: FigureHandle,
    axes_index: usize,
    edit: LegendEdit,
    subset: Option<&[usize]>,
    labels: Option<&[String]>,
    style: Option<LegendStyle>,
) -> Result<f64, FigureError> {
    let transition = match edit {
        LegendEdit::Upsert | LegendEdit::Show => DecorationTransition::CreateOrUpdate,
        LegendEdit::Update | LegendEdit::Hide => DecorationTransition::UpdateIfLive,
        LegendEdit::Remove => DecorationTransition::Remove,
    };
    let (object_handle, figure_clone) = with_decoration_mut(
        property,
        handle,
        axes_index,
        PlotObjectKind::Legend,
        transition,
        |state| {
            let exists = state
                .figure
                .axes_metadata(axes_index)
                .is_some_and(|meta| meta.legend_enabled);
            match edit {
                LegendEdit::Remove => {
                    state.figure.set_axes_legend_enabled(axes_index, false);
                    state
                        .figure
                        .set_axes_legend_style(axes_index, LegendStyle::default());
                }
                LegendEdit::Show | LegendEdit::Hide => {
                    // Visibility changes preserve the logical legend and its style.
                    if exists || matches!(edit, LegendEdit::Show) {
                        state.figure.set_axes_legend_enabled(axes_index, true);
                        state
                            .figure
                            .set_axes_legend_visible(axes_index, matches!(edit, LegendEdit::Show));
                    }
                }
                LegendEdit::Upsert | LegendEdit::Update => {
                    if exists || matches!(edit, LegendEdit::Upsert) {
                        state.figure.set_axes_legend_enabled(axes_index, true);
                        match (subset, labels) {
                            (Some(subset), Some(labels)) => state
                                .figure
                                .set_labels_for_axes_subset(axes_index, subset, labels),
                            (None, Some(labels)) => {
                                state.figure.set_labels_for_axes(axes_index, labels)
                            }
                            (_, None) => {}
                        }
                        if let Some(style) = style {
                            state.figure.set_axes_legend_style(axes_index, style);
                        }
                    }
                }
            }
        },
    )?;
    property.notify(handle, &figure_clone, FigureEventKind::Updated)?;
    Ok(object_handle)
}

pub(crate) fn set_axes_position_for_axes_for_property(
    property: &PropertyMutationTarget,

    handle: FigureHandle,
    axes_index: usize,
    position: [f64; 4],
) -> Result<(), FigureError> {
    let ((), figure_clone) =
        with_axes_target_mut_for_property(property, handle, axes_index, |state| {
            state.figure.set_axes_position(axes_index, position);
        })?;
    property.notify(handle, &figure_clone, FigureEventKind::Updated)?;
    Ok(())
}

pub(crate) fn set_axes_units_for_axes_for_property(
    property: &PropertyMutationTarget,

    handle: FigureHandle,
    axes_index: usize,
    units: String,
) -> Result<(), FigureError> {
    use runmat_plot::plots::figure::{AxesPositionUnits, AxesPresentation};
    let figure_clone = {
        let mut reg = property.registry(PropertyLocation::Axes(handle, axes_index))?;
        let current = get_state_for_query(&mut reg, handle);
        validate_axes_index(current, axes_index)?;
        let metadata = current
            .figure
            .axes_metadata(axes_index)
            .ok_or(FigureError::InvalidAxesHandle)?;
        let position = if metadata.presentation == AxesPresentation::Ui {
            let target = AxesPositionUnits::parse(&units)
                .ok_or(FigureError::AxesCharacterUnitsUnavailable)?;
            if metadata.app_grid_placement.is_some() {
                // The rendered cell determines the rectangle. Changing units
                // changes readback, never the cell or its measured geometry.
                None
            } else {
                let source = AxesPositionUnits::parse(&metadata.units)
                    .ok_or(FigureError::AxesCharacterUnitsUnavailable)?;
                let [_, _, width, height] = current.figure.position;
                Some(
                    source
                        .convert(metadata.position, target, [width, height])
                        .ok_or(FigureError::UnconvertibleAxesPosition)?,
                )
            }
        } else {
            None
        };
        let state = get_state_mut(&mut reg, handle);
        state.active_axes = axes_index;
        state.figure.set_active_axes_index(axes_index);
        if let Some(position) = position {
            state.figure.set_axes_position(axes_index, position);
        }
        state.figure.set_axes_units(axes_index, units);
        state.revision = state.revision.wrapping_add(1);
        state.figure.clone()
    };
    property.notify(handle, &figure_clone, FigureEventKind::Updated)?;
    Ok(())
}
