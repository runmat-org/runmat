//! Downward discovery through the existing selected app-control hierarchy.
use super::*;
use crate::builtins::plotting::plotting_error;
use crate::execution::object_array::{Class, ObjectArrayConstruction};
use runmat_plot::plots::figure::{AxesPresentation, FigureKind};
use runmat_value::{BuiltinObjectArrayFamily, ObjectArray};

#[derive(Clone, Copy)]
pub(super) struct HandleDiscovery {
    in_callback: bool,
    show_hidden: bool,
}

impl HandleDiscovery {
    pub(super) fn selected(guard: &PlotRegistry, runtime: &RuntimeContext) -> Self {
        Self {
            in_callback: runtime
                .graphics_callback_mutation()
                .is_some_and(|scope| scope.is_live()),
            show_hidden: guard.root_show_hidden_handles,
        }
    }

    pub(super) fn includes(self, entry: &Entry) -> bool {
        entry
            .properties
            .handle_visibility()
            .discoverable(self.in_callback, self.show_hidden)
    }
}

fn direct_children<'a>(
    state: &'a FigureState,
    parent: Option<&HierarchyControl<'a>>,
    owner: RuntimeContextLocalId,
    visibility: HandleDiscovery,
    name: &'static str,
) -> BuiltinResult<Vec<HierarchyControl<'a>>> {
    let slot = parent.map(|parent| parent.frame.slot);
    let mut children = state
        .figure
        .app_control_frames()
        .iter()
        .filter(|frame| frame.parent_slot == slot)
        .map(|frame| {
            // The frame describes placement. The live Runtime entry owns
            // the handle; a replay-only or foreign child supplies no handle.
            HierarchyControl::from_frame(state, owner, frame, name)
        })
        .collect::<BuiltinResult<Vec<_>>>()?;
    children.retain(|child| visibility.includes(child.entry));
    if parent.is_none_or(|parent| !parent.frame.kind.has_tab_header()) {
        // Ordinary controls paint back-to-front. Tab children instead follow
        // the display order of the tab headers.
        children.reverse();
    }
    Ok(children)
}

fn require_app_figure(
    state: &FigureState,
    runtime: &RuntimeContext,
    name: &'static str,
) -> BuiltinResult<()> {
    if state.figure.kind() != FigureKind::Ui
        && (state.ordinary_control_owner != Some(runtime.local_identity())
            || state.figure.app_control_frames().is_empty())
    {
        return Err(failure(
            name,
            "typed Figure discovery requires its original app Figure owner",
        ));
    }
    Ok(())
}

struct FigureChildren<'a> {
    controls: Vec<HierarchyControl<'a>>,
    tables: Vec<callbacks::GraphicsValueToken>,
    axes: Vec<(usize, callbacks::GraphicsValueToken)>,
}

fn direct_figure_children<'a>(
    guard: &PlotRegistry,
    state: &'a FigureState,
    figure: FigureHandle,
    runtime: &RuntimeContext,
    work: &CoordinateWork<'_>,
    name: &'static str,
) -> BuiltinResult<Option<FigureChildren<'a>>> {
    let mut unsupported =
        state.figure.sg_title.is_some() || state.figure.geometry_source().is_some();
    let mut has_live_axes = false;
    let mut axes = Vec::new();
    // The axes layer precedes the app-control overlay in the Figure. Walk
    // axes in reverse viewport order to return front-to-back children.
    for index in (0..axes_count(state)).rev() {
        work.check()?;
        let Some(metadata) = state.figure.axes_metadata(index) else {
            continue;
        };
        has_live_axes = true;
        let value = state
            .axes_receivers
            .get(&index)
            .and_then(|entry| entry.value.as_ref());
        match (metadata.presentation, metadata.overlay_parent, value) {
            (AxesPresentation::Ui, None, Some(value)) if value.is_visible_to(Some(runtime)) => {
                axes.push((index, value.clone()));
            }
            (AxesPresentation::Ui, None, Some(_)) => {
                return Err(failure(
                    name,
                    "ui axes belong to another or retired Runtime",
                ));
            }
            _ => unsupported = true,
        }
    }
    // Chart series belong to their axes, so they don't limit Figure.Children.
    // Legacy Figure decorations still have no typed identity of their own.
    unsupported |= (!has_live_axes && state.figure.plots().next().is_some())
        || guard.plot_children.iter().any(|(_, child)| {
            matches!(child, PlotChildHandleState::ColorBar(bar) if bar.figure == figure)
        });
    if unsupported {
        if state.figure.app_control_frames().is_empty()
            && state.figure.ui_tables().is_empty()
            && axes.is_empty()
        {
            return Ok(None);
        }
        return Err(failure(
            name,
            "typed Figure discovery cannot include unowned plot children",
        ));
    }
    let frames = state.figure.ui_tables();
    if frames.len() != state.ui_table_receivers.len() {
        return Err(failure(name, "app table display has no exact live owner"));
    }
    let mut tables = Vec::with_capacity(frames.len());
    // Tables are painted above axes and underneath app-control frames.
    for frame in frames.iter().rev() {
        work.check()?;
        let entry = state
            .ui_table_receivers
            .get(&frame.id())
            .filter(|entry| entry.receiver_value.is_visible_to(Some(runtime)))
            .ok_or_else(|| failure(name, "app table belongs to another or retired Runtime"))?;
        tables.push(entry.receiver_value.clone());
    }
    Ok(Some(FigureChildren {
        controls: direct_children(
            state,
            None,
            runtime.local_identity(),
            HandleDiscovery::selected(guard, runtime),
            name,
        )?,
        tables,
        axes,
    }))
}

fn direct_axes_children(
    guard: &PlotRegistry,
    state: &FigureState,
    figure: FigureHandle,
    index: usize,
    work: &CoordinateWork<'_>,
    runtime: Option<&RuntimeContext>,
    name: &'static str,
) -> BuiltinResult<Vec<callbacks::GraphicsValueToken>> {
    let metadata = state
        .figure
        .axes_metadata(index)
        .filter(|metadata| metadata.presentation == AxesPresentation::Ui)
        .ok_or_else(|| failure(name, "ui axes retired during discovery"))?;
    // Rulers and title/label text are dedicated axes properties, not chart
    // children of a typed UIAxes. Legacy numeric findobj still visits them.
    if metadata.legend_enabled || !metadata.world_text_annotations.is_empty() {
        return Err(failure(
            name,
            "typed axes discovery requires exact legend and annotation handles",
        ));
    }
    let unsupported = || {
        failure(
            name,
            "typed axes discovery requires exact handles for all charts",
        )
    };
    let mut charts = Vec::new();
    let plot_axes = state.figure.plot_axes_indices();
    for entry in guard.plot_children.entries.values() {
        work.check()?;
        if entry.state.figure_axes() != (figure, index) {
            continue;
        }
        let surface = match entry.state.as_ref() {
            PlotChildHandleState::Surface(surface) => surface,
            // A property snapshot can issue these metadata handles before
            // Children is read. They aren't chart entries in the scene.
            PlotChildHandleState::Decoration(decoration)
                if matches!(
                    decoration.kind,
                    PlotObjectKind::Title
                        | PlotObjectKind::Subtitle
                        | PlotObjectKind::XLabel
                        | PlotObjectKind::YLabel
                        | PlotObjectKind::ZLabel
                        | PlotObjectKind::XAxis
                        | PlotObjectKind::YAxis
                        | PlotObjectKind::SuperTitle
                ) =>
            {
                continue;
            }
            _ => return Err(unsupported()),
        };
        let Some(value) = entry.value.as_ref() else {
            return Err(unsupported());
        };
        if !value.is_visible_to(runtime) {
            return Err(failure(name, "chart belongs to another or retired Runtime"));
        }
        if plot_axes.get(surface.plot_index) != Some(&index) {
            return Err(unsupported());
        }
        charts.push((surface.plot_index, value.clone()));
    }
    // Dense scene order is the existing chart paint order. Require a complete
    // one-to-one projection: a replay-only chart or duplicate registry entry
    // cannot be silently omitted or substituted.
    charts.sort_unstable_by_key(|&(plot_index, _)| plot_index);
    let mut entries = charts.iter().map(|(plot_index, _)| *plot_index);
    for (plot_index, plot) in state.figure.plots().enumerate() {
        work.check()?;
        if plot_axes.get(plot_index) == Some(&index)
            && (!matches!(plot, PlotElement::Surface(_)) || entries.next() != Some(plot_index))
        {
            return Err(unsupported());
        }
    }
    if entries.next().is_some() {
        return Err(unsupported());
    }
    Ok(charts.into_iter().rev().map(|(_, chart)| chart).collect())
}

enum DiscoveryHandle<'a> {
    Original(&'a Value),
    Retained(callbacks::GraphicsValueToken),
}

/// Return original live app and axes handles. A figure with only untyped
/// children keeps its existing numeric Children projection.
pub(crate) fn read_figure_children(
    runtime: &RuntimeContext,
    selection: &GraphicsPropertySelection,
    name: &'static str,
) -> BuiltinResult<Option<RootedValue>> {
    let work = CoordinateWork::admit(Some(runtime), name)?;
    let children = {
        let guard = registry();
        let state = selection
            .validate(&guard)
            .map_err(|error| map_figure_error(name, error))?;
        require_app_figure(state, runtime, name)?;
        let Some(children) = direct_figure_children(
            &guard,
            state,
            selection.figure_handle(),
            runtime,
            &work,
            name,
        )?
        else {
            return Ok(None);
        };
        children
            .controls
            .into_iter()
            .map(|child| child.entry.receiver_value.clone())
            .chain(children.tables)
            .chain(children.axes.into_iter().map(|(_, value)| value))
            .map(DiscoveryHandle::Retained)
            .collect()
    };
    publish_handles(Some(runtime), &work, selection, children, name).map(Some)
}

pub(crate) fn read_axes_children(
    runtime: Option<&RuntimeContext>,
    selection: &GraphicsPropertySelection,
    name: &'static str,
) -> BuiltinResult<RootedValue> {
    let work = CoordinateWork::admit(runtime, name)?;
    let GraphicsReceiverKind::Axes { index, .. } = selection.receiver().kind() else {
        return Err(failure(
            name,
            "typed Children requires an exact axes receiver",
        ));
    };
    let children = {
        let guard = registry();
        let state = selection
            .validate(&guard)
            .map_err(|error| map_figure_error(name, error))?;
        let owner = state
            .axes_receivers
            .get(&index)
            .and_then(|entry| entry.value.as_ref());
        if !owner.is_some_and(|owner| owner.is_visible_to(runtime)) {
            return Err(failure(
                name,
                "typed Children requires an axes owned by this Runtime",
            ));
        }
        direct_axes_children(
            &guard,
            state,
            selection.figure_handle(),
            index,
            &work,
            runtime,
            name,
        )?
        .into_iter()
        .map(DiscoveryHandle::Retained)
        .collect()
    };
    publish_handles(runtime, &work, selection, children, name)
}

pub(super) fn read_children(
    runtime: &RuntimeContext,
    work: &CoordinateWork<'_>,
    selection: &GraphicsPropertySelection,
    name: &'static str,
) -> BuiltinResult<Value> {
    let children = {
        let guard = registry();
        let state = selection
            .validate(&guard)
            .map_err(|error| map_figure_error(name, error))?;
        let slot = owned_slot(runtime, selection, state, name)?;
        let owner = runtime.local_identity();
        let parent = HierarchyControl::at(state, owner, slot, name)?;
        if !parent.frame.kind.accepts_children() {
            return Err(failure(name, "control has no Children property"));
        }
        direct_children(
            state,
            Some(&parent),
            owner,
            HandleDiscovery::selected(&guard, runtime),
            name,
        )?
        .into_iter()
        .map(|child| DiscoveryHandle::Retained(child.entry.receiver_value.clone()))
        .collect()
    };
    Ok(publish_handles(Some(runtime), work, selection, children, name)?.with_owned(|value| value))
}

pub(crate) fn find_subtree(
    runtime: &RuntimeContext,
    work: &CoordinateWork<'_>,
    selection: &GraphicsPropertySelection,
    original: &Value,
    max_depth: Option<usize>,
    matches_properties: impl Fn(&str, Option<&str>) -> BuiltinResult<bool>,
    name: &'static str,
) -> BuiltinResult<Value> {
    const LIMIT: usize = runmat_plot::plots::app_control::MAX_APP_CONTROLS_PER_FIGURE;
    work.check()?;
    let candidates = {
        let guard = registry();
        let state = selection
            .validate(&guard)
            .map_err(|error| map_figure_error(name, error))?;
        let owner = runtime.local_identity();
        let visibility = HandleDiscovery::selected(&guard, runtime);
        let mut stack = Vec::new();
        let mut candidates = Vec::new();
        let mut axes = Vec::new();
        let mut tables = Vec::new();
        let app_limit = if matches!(
            selection.receiver().kind(),
            GraphicsReceiverKind::Figure { .. }
        ) {
            require_app_figure(state, runtime, name)?;
            candidates.push((
                DiscoveryHandle::Original(original),
                "figure",
                Some(state.tag.clone()),
            ));
            if max_depth != Some(0) {
                let children = direct_figure_children(
                    &guard,
                    state,
                    selection.figure_handle(),
                    runtime,
                    work,
                    name,
                )?
                .ok_or_else(|| {
                    failure(
                        name,
                        "typed Figure search cannot include unowned plot children",
                    )
                })?;
                axes = children.axes;
                tables = children.tables;
                for child in children.controls.into_iter().rev() {
                    stack.push((child, 1));
                }
            }
            LIMIT + 1
        } else {
            let slot = owned_slot(runtime, selection, state, name)?;
            let root = HierarchyControl::at(state, owner, slot, name)?;
            if visibility.includes(root.entry) {
                stack.push((root, 0));
            }
            LIMIT
        };
        while let Some((control, depth)) = stack.pop() {
            if candidates.len() >= app_limit {
                return Err(failure(name, "app subtree exceeds the live control limit"));
            }
            candidates.push((
                DiscoveryHandle::Retained(control.entry.receiver_value.clone()),
                graphics_type(control.frame.kind),
                Some(control.entry.properties.tag.clone().unwrap_or_default()),
            ));
            if control.frame.kind.accepts_children() && max_depth.is_none_or(|max| depth < max) {
                for child in direct_children(state, Some(&control), owner, visibility, name)?
                    .into_iter()
                    .rev()
                {
                    stack.push((child, depth + 1));
                }
            }
        }
        candidates.extend(
            tables
                .into_iter()
                .map(|value| (DiscoveryHandle::Retained(value), "uitable", None)),
        );
        for (index, value) in axes {
            candidates.push((DiscoveryHandle::Retained(value), "axes", None));
            if max_depth != Some(1) {
                let charts = direct_axes_children(
                    &guard,
                    state,
                    selection.figure_handle(),
                    index,
                    work,
                    Some(runtime),
                    name,
                )?;
                candidates.extend(
                    charts
                        .into_iter()
                        .map(|value| (DiscoveryHandle::Retained(value), "surface", None)),
                );
            }
        }
        candidates
    };
    // Predicate matching (including regex evaluation) and value resolution
    // never run while the registry is borrowed.
    let mut matched = Vec::new();
    for (value, graphics_type, tag) in candidates {
        work.check()?;
        if matches_properties(graphics_type, tag.as_deref())? {
            matched.push(value);
        }
    }
    Ok(publish_handles(Some(runtime), work, selection, matched, name)?.with_owned(|value| value))
}

fn publish_handles(
    runtime: Option<&RuntimeContext>,
    work: &CoordinateWork<'_>,
    selection: &GraphicsPropertySelection,
    handles: Vec<DiscoveryHandle<'_>>,
    name: &'static str,
) -> BuiltinResult<RootedValue> {
    work.check()?;
    let _scope = runtime.map(RuntimeContext::enter);
    let value = if handles.is_empty() {
        let empty = ObjectArray::empty(runmat_types::standard::GRAPHICS_PLACEHOLDER, vec![0, 0])
            .map_err(|message| plotting_error(name, message))?;
        RootedValue::in_optional_context(Value::ObjectArray(empty), runtime)?
    } else {
        let mut values = Vec::with_capacity(handles.len());
        for handle in handles {
            work.check()?;
            let value = match handle {
                DiscoveryHandle::Original(value) => value.clone(),
                DiscoveryHandle::Retained(token) => token
                    .resolve_in_context(runtime)
                    .ok_or_else(|| failure(name, "app handle retired during discovery"))?,
            };
            values.push(RootedValue::in_optional_context(value, runtime)?);
        }
        if values.len() == 1 {
            values.pop().expect("one rooted graphics handle")
        } else {
            let family = BuiltinObjectArrayFamily::GraphicsHandle;
            let class = family
                .common_class(values.iter().map(|child| Some(child.value())))
                .ok_or_else(|| failure(name, "app handle has an unexpected graphics class"))?;
            let mut output = ObjectArrayConstruction::with_capacity(
                runtime,
                Class::BuiltinFamily(family, class),
                values.len(),
                &[values.len(), 1],
                0,
                false,
            )?;
            for child in &values {
                output.push(child.value().clone())?;
            }
            output.finish()?
        }
    };
    work.check()?;
    selection
        .ensure_current()
        .map_err(|error| map_figure_error(name, error))?;
    Ok(value)
}
