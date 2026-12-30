//! Axes clearing owns both scene compaction and registered plot-index rebasing.
use super::*;
#[cfg(test)]
#[path = "clear_axes/tests.rs"]
mod tests;

/// Clear one or more axes under the registry lock, retaining every field of
/// surviving handles except their relocated dense scene indices.
pub(super) fn clear_registered_axes(
    reg: &mut PlotRegistry,
    handle: FigureHandle,
    targets: &[usize],
) {
    clear_registered_axes_children(reg, handle, targets, true);
}

pub(super) fn clear_registered_axes_children(
    reg: &mut PlotRegistry,
    handle: FigureHandle,
    targets: &[usize],
    include_hidden: bool,
) {
    let retain_wordcloud = |cloud: &WordCloudHandleState| {
        !include_hidden
            && cloud.figure == handle
            && targets.contains(&cloud.axes_index)
            && !cloud.handle_visibility.eq_ignore_ascii_case("on")
    };
    let retained_annotations: HashSet<_> = if include_hidden {
        HashSet::new()
    } else {
        reg.plot_children
            .iter()
            .flat_map(|(_, child)| match child {
                PlotChildHandleState::WordCloud(cloud) if retain_wordcloud(cloud) => Some(
                    cloud
                        .annotation_indices
                        .iter()
                        .map(move |&index| (cloud.axes_index, index)),
                ),
                _ => None,
            })
            .flatten()
            .collect()
    };
    // Preserve the established lazy figure creation before splitting these
    // disjoint owners. Both borrows stay under the original registry guard.
    get_state_mut(reg, handle);
    let state = reg.figures.get_mut(&handle).expect("selected figure");
    let children = &mut reg.plot_children;
    let result = state.figure.clear_axes_children_with_preflight(
        targets,
        include_hidden,
        |axes, index| retained_annotations.contains(&(axes, index)),
        move |mapping| {
            children.prepare_edits(|child| {
                use super::plot_child_registry::PlotChildEdit;
                let edit = || {
                    let (figure, axes) = child.figure_axes();
                    // Colorbars are figure children associated with the axes.
                    if figure != handle
                        || matches!(
                            child,
                            PlotChildHandleState::ColorBar(_) | PlotChildHandleState::Decoration(_)
                        )
                    {
                        return PlotChildEdit::Keep;
                    }
                    if let PlotChildHandleState::WordCloud(cloud) = child {
                        if retain_wordcloud(cloud) {
                            if mapping.retained_annotations.is_empty() {
                                return PlotChildEdit::Keep;
                            }
                            let mut changed = false;
                            for &index in &cloud.annotation_indices {
                                let Some(&next) =
                                    mapping.retained_annotations.get(&(cloud.axes_index, index))
                                else {
                                    return PlotChildEdit::Remove;
                                };
                                changed |= next != index;
                            }
                            if !changed {
                                return PlotChildEdit::Keep;
                            }
                            let mut replacement = cloud.clone();
                            for index in &mut replacement.annotation_indices {
                                *index = mapping.retained_annotations[&(cloud.axes_index, *index)];
                            }
                            return PlotChildEdit::Replace(PlotChildHandleState::WordCloud(
                                replacement,
                            ));
                        }
                    }
                    if (targets.contains(&axes)
                        && (include_hidden
                            || child.plot_index().is_none_or(|index| {
                                mapping.plots.get(index).is_none_or(Option::is_none)
                            })))
                        || matches!(child, PlotChildHandleState::StackedPlot(stacked)
                        if stacked.axes_indices.iter().any(|axes| targets.contains(axes)))
                    {
                        return PlotChildEdit::Remove;
                    }
                    prepare_survivor_remap(child, &mapping.plots)
                };
                Ok::<_, std::convert::Infallible>(edit())
            })
        },
    );
    let (_, prepared_children) = match result {
        Ok(prepared) => prepared,
        Err(never) => match never {},
    };
    prepared_children.commit();
    state
        .optimization_plots
        .retain(|(axes, _), _| !targets.contains(axes));
    for &axes in targets {
        state.reset_cycle(axes);
    }
}

fn prepare_survivor_remap(
    child: &PlotChildHandleState,
    mapping: &[Option<usize>],
) -> super::plot_child_registry::PlotChildEdit {
    use super::plot_child_registry::PlotChildEdit;
    let mut changed = false;
    let mut inspect = |index: usize| {
        let Some(Some(next)) = mapping.get(index) else {
            return false;
        };
        changed |= *next != index;
        true
    };
    let valid = if let PlotChildHandleState::StackedPlot(stacked) = child {
        stacked.line_plot_indices.iter().copied().all(&mut inspect)
    } else if let PlotChildHandleState::BoxChart(chart) = child {
        chart.indices.iter().copied().all(&mut inspect)
    } else {
        child.plot_index().is_none_or(inspect)
    };
    if !valid {
        return PlotChildEdit::Remove;
    }
    if !changed {
        return PlotChildEdit::Keep;
    }
    let mut replacement = child.clone();
    if remap_indices(&mut replacement, mapping) {
        PlotChildEdit::Replace(replacement)
    } else {
        PlotChildEdit::Remove
    }
}

/// A prepared Figure clear already compacted its dense plot storage. Retire
/// only children outside the retained axes and apply the very same remap as
/// an in-place axes clear, without replacing any surviving receiver.
pub(super) fn retain_registered_axes_children(
    children: &mut PlotChildRegistry,
    handle: FigureHandle,
    retained: &[usize],
    mapping: &[Option<usize>],
) {
    use super::plot_child_registry::PlotChildEdit;
    let prepared = children.prepare_edits(|child| {
        let (figure, axes) = child.figure_axes();
        let edit = if figure != handle {
            PlotChildEdit::Keep
        } else if !retained.contains(&axes)
            || matches!(child, PlotChildHandleState::Decoration(dec)
                if dec.kind == PlotObjectKind::SuperTitle)
            || matches!(child, PlotChildHandleState::StackedPlot(stacked)
                if stacked.axes_indices.iter().any(|axes| !retained.contains(axes)))
        {
            PlotChildEdit::Remove
        } else {
            prepare_survivor_remap(child, mapping)
        };
        Ok::<_, std::convert::Infallible>(edit)
    });
    match prepared {
        Ok(prepared) => prepared.commit(),
        Err(never) => match never {},
    }
}
/// Remove the already-selected chart payload, preserving unrelated charts on
/// the same axes. The caller retires its exact optimization slot first.
pub(super) fn clear_registered_plot(
    reg: &mut PlotRegistry,
    handle: FigureHandle,
    index: usize,
) -> Result<(), String> {
    let count = get_state_mut(reg, handle).figure.plot_axes_indices().len();
    if index >= count {
        return Err("selected chart index was retired".into());
    }
    let mapping: Vec<Option<usize>> = (0..count)
        .map(|old| {
            if old == index {
                None
            } else {
                Some(old - usize::from(old > index))
            }
        })
        .collect();
    get_state_mut(reg, handle).figure.remove_plot(index)?;
    reg.plot_children
        .retain(|_, child| child.figure_axes().0 != handle || child.plot_index() != Some(index));
    remap_survivors(reg, handle, &mapping);
    Ok(())
}
fn remap_survivors(reg: &mut PlotRegistry, handle: FigureHandle, mapping: &[Option<usize>]) {
    reg.plot_children.retain_mut_where(
        |child| {
            child.figure_axes().0 == handle && !matches!(child, PlotChildHandleState::ColorBar(_))
        },
        |_, child| remap_indices(child, mapping),
    );
}

/// Retire layout axes under the same registry transaction as their owned
/// plots, colorbars and exact object receivers. Surviving axes keep indices.
pub(super) fn retire_registered_axes(
    reg: &mut PlotRegistry,
    handle: FigureHandle,
    targets: &[usize],
) {
    clear_registered_axes(reg, handle, targets);
    reg.plot_children.retain(|_, child| {
        !matches!(child,
        PlotChildHandleState::ColorBar(bar)
            if bar.figure == handle && targets.contains(&bar.axes_index))
    });
    retire_axes_receivers(reg, handle, targets);
    let state = get_state_mut(reg, handle);
    for &index in targets {
        state.line_style_cycles.remove(&index);
        state.line_color_cycles.remove(&index);
        state.zoom_baselines.remove(&index);
        state.zoom_axes_modes.remove(&index);
        state.pan_axes_modes.remove(&index);
        state.figure.retire_axes(index);
    }
}

/// Grid expansion can reclaim former overlay axes. Compact their plot data
/// while the original index map still exists, then replace their metadata.
pub(super) fn configure_grid(
    reg: &mut PlotRegistry,
    handle: FigureHandle,
    rows: usize,
    cols: usize,
) {
    let state = get_state_mut(reg, handle);
    let grid_axes = rows.saturating_mul(cols);
    let reclaimed: Vec<_> = state
        .figure
        .axes_metadata
        .iter()
        .enumerate()
        .filter_map(|(index, meta)| {
            (index < grid_axes && meta.overlay_parent.is_some()).then_some(index)
        })
        .collect();
    if !reclaimed.is_empty() {
        clear_registered_axes(reg, handle, &reclaimed);
        retire_axes_receivers(reg, handle, &reclaimed);
        reg.plot_children.retain(|_, child| !matches!(child,
            PlotChildHandleState::ColorBar(bar) if bar.figure == handle && reclaimed.contains(&bar.axes_index)));
    }
    get_state_mut(reg, handle)
        .figure
        .set_subplot_grid(rows, cols);
}

fn retire_axes_receivers(reg: &mut PlotRegistry, handle: FigureHandle, targets: &[usize]) {
    reg.plot_children.retain(|_, child| {
        !matches!(child, PlotChildHandleState::Decoration(dec)
            if dec.figure == handle && dec.kind != PlotObjectKind::SuperTitle && targets.contains(&dec.axes))
    });
    let Some(state) = reg.figures.get_mut(&handle) else {
        return;
    };
    for index in targets {
        if let Some(retired) = state.axes_receivers.remove(index) {
            if let Some(id) = retired.alias {
                reg.axes_aliases.remove(&id);
            }
            reg.retired_axes_receivers.push(retired);
        }
    }
}

fn remap_indices(child: &mut PlotChildHandleState, mapping: &[Option<usize>]) -> bool {
    let remap = |index: &mut usize| {
        let Some(Some(next)) = mapping.get(*index) else {
            return false;
        };
        *index = *next;
        true
    };
    match child {
        PlotChildHandleState::Line(state)
        | PlotChildHandleState::Scatter(state)
        | PlotChildHandleState::Bubble(state)
        | PlotChildHandleState::BarBaseline(state)
        | PlotChildHandleState::Bar(state)
        | PlotChildHandleState::Stairs(state)
        | PlotChildHandleState::Surface(state)
        | PlotChildHandleState::Patch(state)
        | PlotChildHandleState::Rectangle(state)
        | PlotChildHandleState::Line3(state)
        | PlotChildHandleState::Scatter3(state)
        | PlotChildHandleState::Contour(state)
        | PlotChildHandleState::ContourFill(state)
        | PlotChildHandleState::ReferenceLine(state)
        | PlotChildHandleState::ConstantRegion(state)
        | PlotChildHandleState::PolarCompassPlot(state)
        | PlotChildHandleState::Pie(state) => remap(&mut state.plot_index),
        PlotChildHandleState::Histogram(state) => remap(&mut state.plot_index),
        PlotChildHandleState::Histogram2(state) => remap(&mut state.plot_index),
        PlotChildHandleState::AnimatedLine(state) => remap(&mut state.plot_index),
        PlotChildHandleState::Stem(state) => remap(&mut state.plot_index),
        PlotChildHandleState::ErrorBar(state) => remap(&mut state.plot_index),
        PlotChildHandleState::Quiver(state) => remap(&mut state.plot_index),
        PlotChildHandleState::Image(state) => remap(&mut state.plot_index),
        PlotChildHandleState::Heatmap(state) => remap(&mut state.plot_index),
        PlotChildHandleState::Binscatter(state) => remap(&mut state.plot_index),
        PlotChildHandleState::FunctionSurface(state) => remap(&mut state.plot_index),
        PlotChildHandleState::FunctionContour(state) => remap(&mut state.plot_index),
        PlotChildHandleState::Area(state) => remap(&mut state.plot_index),
        PlotChildHandleState::TextScatter(state) => {
            state.marker_plot_index.as_mut().is_none_or(remap)
        }
        PlotChildHandleState::BoxChart(state) => state.indices.iter_mut().all(remap),
        PlotChildHandleState::StackedPlot(state) => state.line_plot_indices.iter_mut().all(remap),
        PlotChildHandleState::ColorBar(_)
        | PlotChildHandleState::Canvas { .. }
        | PlotChildHandleState::Text(_)
        | PlotChildHandleState::Decoration(_)
        | PlotChildHandleState::WordCloud(_) => true,
    }
}

#[cfg(test)]
pub fn clear_axes_target(
    handle: FigureHandle,
    axes_index: usize,
    reset: bool,
) -> Result<(), FigureError> {
    clear_axes_target_for_property(&PropertyMutationTarget::alias(), handle, axes_index, reset)
}

pub(crate) fn clear_axes_target_for_property(
    property: &PropertyMutationTarget,
    handle: FigureHandle,
    axes_index: usize,
    reset: bool,
) -> Result<(), FigureError> {
    let runtime = crate::context::legacy::active();
    let mut retirement = callbacks::retire_revoked_values_on_exit(runtime.as_ref());
    let figure = {
        let mut reg = property.registry(PropertyLocation::Axes(handle, axes_index))?;
        let state = reg
            .figures
            .get(&handle)
            .ok_or(FigureError::InvalidHandle(handle.as_u32()))?;
        validate_axes_index(state, axes_index)?;
        clear_registered_axes_children(&mut reg, handle, &[axes_index], reset);
        if reset {
            decoration::retire_decoration(&mut reg, handle, axes_index, PlotObjectKind::Legend);
        }
        let state = get_state_mut(&mut reg, handle);
        if reset {
            reset_axes_state(state, axes_index);
        }
        state.revision = state.revision.wrapping_add(1);
        state.figure.clone()
    };
    retirement.arm();
    property.notify(handle, &figure, FigureEventKind::Updated)?;
    Ok(())
}

/// A graphics object that `delete(h)` removes by its numeric handle.
#[derive(Clone, Copy, Debug)]
pub(crate) enum NumericDeleteTarget {
    /// A plot child (line, surface, scatter, ...) by its numeric id.
    Child(u64),
    /// An Axes and every plot it owns.
    Axes(FigureHandle, usize),
    /// A title, label, legend or ruler of an Axes, or a Figure's sgtitle.
    Decoration(FigureHandle, usize, PlotObjectKind),
}

/// `delete(h)` for a numeric plot child or Axes handle (`plot`, `line` and
/// `axes` return numbers). The object leaves its Figure in one registry
/// transaction: later plots on the Figure keep their handles, `isgraphics(h)`
/// becomes false, and waits on the object end at this commit.
pub(crate) fn delete_numeric_object_for_property(
    property: &PropertyMutationTarget,
    target: NumericDeleteTarget,
) -> Result<(), FigureError> {
    if let NumericDeleteTarget::Decoration(handle, axes, kind) = target {
        return super::property_mutation::delete_decoration_for_property(
            property, handle, axes, kind,
        );
    }
    if let NumericDeleteTarget::Child(id) = target {
        let colorbar = match property
            .registry(PropertyLocation::Child(id))?
            .plot_children
            .get(&id)
        {
            Some(PlotChildHandleState::ColorBar(bar)) => Some((bar.figure, bar.axes_index)),
            _ => None,
        };
        if let Some((handle, axes)) = colorbar {
            return set_colorbar_enabled_for_axes_for_property(property, handle, axes, false);
        }
    }
    let runtime = crate::context::legacy::active();
    let mut retirement = callbacks::retire_revoked_values_on_exit(runtime.as_ref());
    // A deleted child cannot authorize the repaint. Retain its exact parent
    // and capture the new scene while the deletion still holds the registry.
    let parent = property.selection()?.map(|s| s.figure_receiver().clone());
    let (handle, figure, notification) = {
        let location = match target {
            NumericDeleteTarget::Child(id) => PropertyLocation::Child(id),
            NumericDeleteTarget::Axes(handle, index)
            | NumericDeleteTarget::Decoration(handle, index, _) => {
                PropertyLocation::Axes(handle, index)
            }
        };
        let mut reg = property.registry(location)?;
        let handle = match target {
            NumericDeleteTarget::Child(id) => {
                let child = reg
                    .plot_children
                    .get(&id)
                    .ok_or(FigureError::InvalidPlotObjectHandle)?
                    .clone();
                let handle = child.figure_axes().0;
                delete_registered_child(&mut reg, id, &child)?;
                handle
            }
            NumericDeleteTarget::Decoration(..) => unreachable!("decorations returned above"),
            NumericDeleteTarget::Axes(handle, index) => {
                let state = reg
                    .figures
                    .get(&handle)
                    .ok_or(FigureError::InvalidHandle(handle.as_u32()))?;
                validate_axes_index(state, index)?;
                retire_registered_axes(&mut reg, handle, &[index]);
                let state = get_state_mut(&mut reg, handle);
                state.active_axes = state.figure.active_axes_index;
                handle
            }
        };
        let state = get_state_mut(&mut reg, handle);
        state.revision = state.revision.wrapping_add(1);
        let figure = state.figure.clone();
        let notification = parent
            .map(|receiver| {
                GraphicsPropertySelection::capture_in_registry(receiver, &reg)
                    .map(|selection| property.selecting(selection))
            })
            .transpose()?;
        (handle, figure, notification)
    };
    retirement.arm();
    notification
        .as_ref()
        .unwrap_or(property)
        .notify(handle, &figure, FigureEventKind::Updated)?;
    Ok(())
}

/// Remove one plot child and everything it draws: its chart payload, the
/// text annotations a `text`, `textscatter` or `wordcloud` object owns, or
/// the axes of a `stackedplot`. Other objects keep their handles.
fn delete_registered_child(
    reg: &mut PlotRegistry,
    id: u64,
    child: &PlotChildHandleState,
) -> Result<(), FigureError> {
    let invalid = |_: String| FigureError::InvalidPlotObjectHandle;
    let handle = child.figure_axes().0;
    match child {
        PlotChildHandleState::Canvas { .. } => {
            get_state_mut(reg, handle)
                .figure
                .annotations
                .retain(|a| a.id != id);
        }
        PlotChildHandleState::Text(text) => {
            remove_registered_annotations(reg, handle, text.axes_index, &[text.annotation_index]);
        }
        PlotChildHandleState::WordCloud(cloud) => {
            remove_registered_annotations(reg, handle, cloud.axes_index, &cloud.annotation_indices);
        }
        PlotChildHandleState::TextScatter(scatter) => {
            remove_registered_annotations(
                reg,
                handle,
                scatter.axes_index,
                &scatter.annotation_indices,
            );
            if let Some(index) = scatter.marker_plot_index {
                clear_registered_plot(reg, handle, index).map_err(invalid)?;
            }
        }
        PlotChildHandleState::BoxChart(chart) => {
            // Removing in reverse paint order preserves the remaining indices.
            for &index in chart.indices.iter().rev() {
                clear_registered_plot(reg, handle, index).map_err(invalid)?;
            }
        }
        PlotChildHandleState::StackedPlot(stacked) => {
            retire_registered_axes(reg, handle, &stacked.axes_indices);
            let state = get_state_mut(reg, handle);
            state.active_axes = state.figure.active_axes_index;
        }
        _ => {
            let index = child
                .plot_index()
                .ok_or(FigureError::InvalidPlotObjectHandle)?;
            clear_registered_plot(reg, handle, index).map_err(invalid)?;
        }
    }
    reg.plot_children.remove(id);
    Ok(())
}

/// Remove world text annotations from one axes and move the annotation
/// indices of the surviving `text`, `textscatter` and `wordcloud` objects
/// on that axes down to match.
fn remove_registered_annotations(
    reg: &mut PlotRegistry,
    handle: FigureHandle,
    axes: usize,
    removed: &[usize],
) {
    get_state_mut(reg, handle)
        .figure
        .remove_axes_text_annotations(axes, removed);
    let shift = |index: &mut usize| {
        *index -= removed.iter().filter(|gone| **gone < *index).count();
    };
    reg.plot_children.retain_mut_where(
        |child| child.figure_axes() == (handle, axes),
        |_, child| {
            match child {
                PlotChildHandleState::Text(text) => {
                    if removed.contains(&text.annotation_index) {
                        return false;
                    }
                    shift(&mut text.annotation_index);
                }
                PlotChildHandleState::TextScatter(TextScatterHandleState {
                    annotation_indices,
                    ..
                })
                | PlotChildHandleState::WordCloud(WordCloudHandleState {
                    annotation_indices,
                    ..
                }) => {
                    annotation_indices.retain(|index| !removed.contains(index));
                    annotation_indices.iter_mut().for_each(shift);
                }
                _ => {}
            }
            true
        },
    );
}

pub(super) fn reset_axes_state(state: &mut FigureState, index: usize) {
    state.figure.reset_axes_properties(index);
    state.line_style_cycles.remove(&index);
    state.line_color_cycles.remove(&index);
    state.zoom_baselines.remove(&index);
    state.zoom_axes_modes.remove(&index);
    state.pan_axes_modes.remove(&index);
}

#[cfg(test)]
pub fn clear_current_axes() {
    let state = current_axes_state();
    clear_axes_target(state.handle, state.active_index, false).expect("current axes exists");
}
