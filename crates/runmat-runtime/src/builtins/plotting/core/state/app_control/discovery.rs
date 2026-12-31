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

    fn for_read(guard: &PlotRegistry, _state: &FigureState, runtime: &RuntimeContext) -> Self {
        let discovery = Self::selected(guard, runtime);
        #[cfg(any(test, feature = "app-ui"))]
        let discovery = Self {
            in_callback: discovery.in_callback
                || callbacks::lifecycle::can_discover(guard, _state, runtime),
            ..discovery
        };
        discovery
    }

    pub(super) fn includes(self, entry: &Entry) -> bool {
        entry
            .properties
            .handle_visibility()
            .discoverable(self.in_callback, self.show_hidden)
    }
}

pub(super) fn direct_children<'a>(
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
    if !state
        .figure_value
        .as_ref()
        .is_some_and(|v| v.is_visible_to(Some(runtime)))
        && state.figure.kind() != FigureKind::Ui
        && (state.control_owner != Some(runtime.local_identity())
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
    annotations: Vec<(&'static str, callbacks::GraphicsValueToken)>,
    controls: Vec<HierarchyControl<'a>>,
    tables: Vec<callbacks::GraphicsValueToken>,
    // Axes use retained tokens or exact receivers; only the controls borrow
    // registry entries. Let callers carry the owned handles out of the lock.
    axes: Vec<(usize, DiscoveryHandle<'static>)>,
}

fn direct_figure_children<'a>(
    guard: &PlotRegistry,
    state: &'a FigureState,
    selection: &GraphicsPropertySelection,
    runtime: &RuntimeContext,
    work: &CoordinateWork<'_>,
    visibility: HandleDiscovery,
    name: &'static str,
) -> BuiltinResult<Option<FigureChildren<'a>>> {
    let figure = selection.figure_handle();
    let mut unsupported =
        state.figure.sg_title.is_some() || state.figure.geometry_source().is_some();
    let mut has_live_axes = false;
    let mut axes = Vec::new();
    // The axes layer precedes the app-control overlay in the Figure. Walk
    // axes in reverse viewport order to return front-to-back children.
    let count = state.discoverable_axes_count();
    for index in (0..count).rev() {
        work.check()?;
        let Some(metadata) = state.figure.axes_metadata(index) else {
            continue;
        };
        has_live_axes = true;
        if metadata.app_grid_placement.is_some() {
            continue;
        }
        let value = state
            .axes_receivers
            .get(&index)
            .and_then(|entry| entry.value.as_ref());
        match (metadata.presentation, metadata.overlay_parent, value) {
            (AxesPresentation::Ui | AxesPresentation::Plot, None, Some(value))
                if value.is_visible_to(Some(runtime)) =>
            {
                axes.push((index, DiscoveryHandle::Retained(value.clone())));
            }
            (AxesPresentation::Ui, None, Some(_)) => {
                return Err(failure(
                    name,
                    "ui axes belong to another or retired Runtime",
                ));
            }
            (AxesPresentation::Plot, None, None)
                if state.has_menu_discovery()
                    || state
                        .figure_value
                        .as_ref()
                        .is_some_and(|v| v.is_visible_to(Some(runtime))) =>
            {
                let receiver = state
                    .axes_receivers
                    .get(&index)
                    .ok_or_else(|| failure(name, "ordinary Axes was not captured for discovery"))?;
                axes.push((index, DiscoveryHandle::Exact(receiver.receiver.clone())));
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
        if !state.has_menu_discovery()
            && state.figure.app_control_frames().is_empty()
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
        if frame.grid_placement().is_none() {
            tables.push(entry.receiver_value.clone());
        }
    }
    // Canvas shapes belong directly to the figure, above the axes.
    let mut annotations = Vec::new();
    for shape in state.figure.annotations.iter().rev() {
        work.check()?;
        let value = guard.plot_children.entries.get(&shape.id)
            .filter(|entry| matches!(entry.state.as_ref(), PlotChildHandleState::Canvas {figure:owner,id,..} if *owner==figure && *id==shape.id))
            .and_then(|entry| entry.value.as_ref())
            .filter(|token| token.is_visible_to(Some(runtime)))
            .ok_or_else(|| failure(name, "annotation has no live owner in this Runtime"))?;
        annotations.push((shape.kind, value.clone()));
    }
    Ok(Some(FigureChildren {
        annotations,
        controls: direct_children(state, None, runtime.local_identity(), visibility, name)?,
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
    include_hidden: bool,
    name: &'static str,
) -> BuiltinResult<Vec<(&'static str, callbacks::GraphicsValueToken)>> {
    let metadata = state
        .figure
        .axes_metadata(index)
        .filter(|metadata| {
            metadata.presentation == AxesPresentation::Ui
                || state.axes_receivers.get(&index).is_some_and(|entry| {
                    match entry.value.as_ref() {
                        Some(value) => value.is_visible_to(runtime),
                        None => {
                            state.has_menu_discovery()
                                || state
                                    .figure_value
                                    .as_ref()
                                    .is_some_and(|v| v.is_visible_to(runtime))
                        }
                    }
                })
        })
        .ok_or_else(|| failure(name, "axes retired during discovery"))?;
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
        let plot_index = match entry.state.as_ref() {
            PlotChildHandleState::Surface(surface) => surface.plot_index,
            PlotChildHandleState::Heatmap(chart) if chart.confusion.is_some() => chart.plot_index,
            PlotChildHandleState::BoxChart(chart) => {
                *chart.indices.first().ok_or_else(unsupported)?
            }
            PlotChildHandleState::Line(line) => line.plot_index,
            PlotChildHandleState::Scatter(scatter) | PlotChildHandleState::Bubble(scatter) => {
                scatter.plot_index
            }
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
        if plot_axes.get(plot_index) != Some(&index) {
            return Err(unsupported());
        }
        let count = if let PlotChildHandleState::BoxChart(chart) = entry.state.as_ref() {
            if !chart
                .indices
                .iter()
                .enumerate()
                .all(|(i, &slot)| slot == plot_index + i && plot_axes.get(slot) == Some(&index))
            {
                return Err(unsupported());
            }
            chart.indices.len()
        } else {
            1
        };
        charts.push((plot_index, (entry.state.type_name(), value.clone(), count)));
    }
    // Dense scene order is the existing chart paint order. Require a complete
    // one-to-one projection: a replay-only chart or duplicate registry entry
    // cannot be silently omitted or substituted.
    charts.sort_unstable_by_key(|&(plot_index, _)| plot_index);
    let mut entries = charts.into_iter();
    let mut visible = Vec::new();
    let discovery = runtime.map_or(
        HandleDiscovery {
            show_hidden: guard.root_show_hidden_handles,
            in_callback: false,
        },
        |r| HandleDiscovery::for_read(guard, state, r),
    );
    let mut remaining = 0;
    for (plot_index, plot) in state.figure.plots().enumerate() {
        work.check()?;
        if plot_axes.get(plot_index) == Some(&index) {
            if remaining > 0 {
                remaining -= 1;
                continue;
            }
            let (selected, (actual, value, count)) = entries.next().ok_or_else(unsupported)?;
            let kind = match plot {
                PlotElement::Surface(surface)
                    if actual == "confusionmatrixchart" && surface.image_mode =>
                {
                    actual
                }
                PlotElement::Patch(_) if actual == "boxchart" => actual,
                PlotElement::Surface(_) => "surface",
                PlotElement::Line(_) => "line",
                PlotElement::Scatter(s) => s.chart_type(),
                _ => return Err(unsupported()),
            };
            if selected != plot_index || actual != kind {
                return Err(unsupported());
            }
            remaining = count - 1;
            // Check the dense scene even for hidden children before filtering.
            if let PlotElement::Line(line) = plot {
                if !include_hidden
                    && !discovery.show_hidden
                    && (line.handle_visibility.eq_ignore_ascii_case("off")
                        || (line.handle_visibility.eq_ignore_ascii_case("callback")
                            && !discovery.in_callback))
                {
                    continue;
                }
            }
            visible.push((kind, value));
        }
    }
    if entries.next().is_some() {
        return Err(unsupported());
    }
    visible.reverse();
    Ok(visible)
}

enum DiscoveryHandle<'a> {
    Original(&'a Value),
    Retained(callbacks::GraphicsValueToken),
    Exact(GraphicsReceiverRef),
}

#[cfg(any(test, feature = "app-ui"))]
struct MenuDiscoveryRevision {
    selection: GraphicsPropertySelection,
    generation: super::super::app_menu::MenuDiscoveryGeneration,
    show_hidden: bool,
}

#[cfg(any(test, feature = "app-ui"))]
impl MenuDiscoveryRevision {
    fn capture(
        guard: &PlotRegistry,
        state: &FigureState,
        selection: &GraphicsPropertySelection,
    ) -> Self {
        Self {
            selection: selection.clone(),
            generation: state.app_menus.discovery_generation(),
            show_hidden: guard.root_show_hidden_handles,
        }
    }

    fn ensure_current(
        &self,
        guard: &PlotRegistry,
        runtime: &RuntimeContext,
        name: &'static str,
    ) -> BuiltinResult<()> {
        let state = super::super::app_menu::owned_figure(guard, runtime, &self.selection, name)?;
        if self.show_hidden != guard.root_show_hidden_handles
            || !state
                .app_menus
                .matches_discovery_generation(&self.generation)
        {
            return Err(failure(name, "menu hierarchy changed during discovery"));
        }
        Ok(())
    }
}

fn figure_menu_children<'a>(
    guard: &PlotRegistry,
    state: &FigureState,
    selection: &GraphicsPropertySelection,
    runtime: &RuntimeContext,
    visibility: HandleDiscovery,
    name: &'static str,
) -> BuiltinResult<Vec<DiscoveryHandle<'a>>> {
    #[cfg(any(test, feature = "app-ui"))]
    if state.has_menu_discovery() {
        super::super::app_menu::owned_figure(guard, runtime, selection, name)?;
        return Ok(state
            .app_menus
            .discovery_children(
                selection.receiver(),
                runtime,
                visibility.in_callback,
                visibility.show_hidden,
            )
            .map(|entry| DiscoveryHandle::Retained(entry.discovery_value()))
            .collect());
    }
    let _ = (guard, state, selection, runtime, visibility, name);
    Ok(Vec::new())
}

fn prepare_figure_discovery(
    guard: &mut PlotRegistry,
    selection: &GraphicsPropertySelection,
    runtime: &RuntimeContext,
    work: &CoordinateWork<'_>,
    name: &'static str,
) -> BuiltinResult<()> {
    let state = selection
        .validate(guard)
        .map_err(|err| map_figure_error(name, err))?;
    if !state.has_menu_discovery() {
        require_app_figure(state, runtime, name)?;
        if !state
            .figure_value
            .as_ref()
            .is_some_and(|v| v.is_visible_to(Some(runtime)))
        {
            return Ok(());
        }
    }
    #[cfg(any(test, feature = "app-ui"))]
    if state.has_menu_discovery() {
        super::super::app_menu::owned_figure(guard, runtime, selection, name)?;
    }
    {
        // Issue through the same ordinary Axes owner that already binds
        // callbacks, never from an alias after the registry has been released.
        let count = state.discoverable_axes_count();
        for index in 0..count {
            work.check()?;
            let state = selection
                .validate(guard)
                .map_err(|err| map_figure_error(name, err))?;
            if state.figure.axes_metadata(index).is_some_and(|metadata| {
                metadata.presentation == AxesPresentation::Plot && metadata.overlay_parent.is_none()
            }) {
                super::super::graphics_receiver::axes_graphics_receiver_in_registry(
                    guard,
                    selection.figure_handle(),
                    index,
                )
                .map_err(|cause| map_figure_error(name, cause.into()))?;
            }
        }
    }
    Ok(())
}

/// Return original live app and axes handles. A figure with only untyped
/// children keeps its existing numeric Children projection.
pub(crate) fn read_figure_children(
    runtime: &RuntimeContext,
    selection: &GraphicsPropertySelection,
    name: &'static str,
) -> BuiltinResult<Option<RootedValue>> {
    let work = CoordinateWork::admit(Some(runtime), name)?;
    #[cfg(any(test, feature = "app-ui"))]
    let mut read_revision = None;
    let children = {
        let mut guard = registry();
        prepare_figure_discovery(&mut guard, selection, runtime, &work, name)?;
        let state = selection
            .validate(&guard)
            .map_err(|error| map_figure_error(name, error))?;
        #[cfg(any(test, feature = "app-ui"))]
        if state.has_menu_discovery() {
            read_revision = Some(MenuDiscoveryRevision::capture(&guard, state, selection));
        }
        let Some(children) = direct_figure_children(
            &guard,
            state,
            selection,
            runtime,
            &work,
            HandleDiscovery::for_read(&guard, state, runtime),
            name,
        )?
        else {
            return Ok(None);
        };
        let controls = children
            .controls
            .into_iter()
            .map(|child| child.entry.receiver_value.clone())
            .chain(children.tables)
            .map(DiscoveryHandle::Retained);
        let menus = figure_menu_children(
            &guard,
            state,
            selection,
            runtime,
            HandleDiscovery::for_read(&guard, state, runtime),
            name,
        )?;
        menus
            .into_iter()
            .chain(controls)
            .chain(
                children
                    .annotations
                    .into_iter()
                    .map(|(_, value)| DiscoveryHandle::Retained(value)),
            )
            .chain(children.axes.into_iter().map(|(_, value)| value))
            .collect()
    };
    let children = publish_handles(Some(runtime), &work, selection, children, name)?;
    #[cfg(any(test, feature = "app-ui"))]
    if let Some(revision) = read_revision {
        revision.ensure_current(&registry(), runtime, name)?;
    }
    Ok(Some(children))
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
            false,
            name,
        )?
        .into_iter()
        .map(|(_, v)| DiscoveryHandle::Retained(v))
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
            // A uicontrol has a Children property, and it is always empty.
            if parent.entry.class == runmat_types::standard::UI_CONTROL {
                work.check()?;
                return Ok(Value::Tensor(Tensor::zeros(vec![0, 0])));
            }
            return Err(failure(name, "control has no Children property"));
        }
        if parent.frame.grid.is_some() {
            grid::visible_grid_children(
                state,
                slot,
                runtime,
                HandleDiscovery::for_read(&guard, state, runtime),
                name,
            )?
            .into_iter()
            .rev()
            .map(|child| DiscoveryHandle::Retained(child.value.clone()))
            .collect()
        } else {
            direct_children(
                state,
                Some(&parent),
                owner,
                HandleDiscovery::for_read(&guard, state, runtime),
                name,
            )?
            .into_iter()
            .map(|child| DiscoveryHandle::Retained(child.entry.receiver_value.clone()))
            .collect()
        }
    };
    Ok(publish_handles(Some(runtime), work, selection, children, name)?.with_owned(|value| value))
}

pub(crate) struct SubtreeTraversal {
    pub(crate) include_root: bool,
    pub(crate) include_hidden: bool,
    pub(crate) max_depth: Option<usize>,
    // An exact app-control Type predicate rules out the axes layer and tables.
    // A chart under an axes cannot itself be an axes.
    pub(crate) axes_only: bool,
    pub(crate) controls_only: bool,
    pub(crate) menus_only: bool,
}

type DiscoveryCandidate<'a> = (DiscoveryHandle<'a>, &'static str, Option<String>);

enum AppFinding<'a> {
    Control(HierarchyControl<'a>),
    Table(callbacks::GraphicsValueToken),
    Axes(usize, callbacks::GraphicsValueToken),
}

#[cfg(any(test, feature = "app-ui"))]
pub(crate) fn select_menu_figure_alias(
    figure: FigureHandle,
    runtime: &RuntimeContext,
    name: &'static str,
) -> BuiltinResult<Option<GraphicsPropertySelection>> {
    let guard = registry();
    let Some(state) = guard
        .figures
        .get(&figure)
        .filter(|state| state.has_menu_discovery())
    else {
        return Ok(None);
    };
    let receiver = state
        .figure_receiver
        .as_ref()
        .ok_or_else(|| failure(name, "menu hierarchy has no exact Figure"))?;
    let selection = GraphicsPropertySelection::capture_in_registry(receiver.clone(), &guard)
        .map_err(|cause| map_figure_error(name, cause))?;
    super::super::app_menu::owned_figure(&guard, runtime, &selection, name)?;
    Ok(Some(selection))
}

#[cfg(any(test, feature = "app-ui"))]
fn menu_candidates<'a>(
    guard: &PlotRegistry,
    state: &FigureState,
    runtime: &RuntimeContext,
    work: &CoordinateWork<'_>,
    selection: &GraphicsPropertySelection,
    max_depth: Option<usize>,
    visibility: HandleDiscovery,
    include_root: bool,
    name: &'static str,
) -> BuiltinResult<Vec<DiscoveryCandidate<'a>>> {
    use super::super::app_menu;
    if !state.has_menu_discovery() {
        return Ok(Vec::new());
    }
    app_menu::owned_figure(guard, runtime, selection, name)?;
    let mut pending = Vec::new();
    let mut candidates = Vec::new();
    if selection.receiver().kind() == GraphicsReceiverKind::Menu {
        let entry = state
            .app_menus
            .entry(selection.receiver())
            .ok_or_else(|| failure(name, "Menu search root retired"))?;
        if entry.discoverable(runtime, visibility.in_callback, visibility.show_hidden) {
            pending.push((entry, 0));
        }
    } else if max_depth != Some(0)
        && matches!(
            selection.receiver().kind(),
            GraphicsReceiverKind::Figure { .. }
        )
    {
        pending.extend(
            state
                .app_menus
                .discovery_children(
                    selection.receiver(),
                    runtime,
                    visibility.in_callback,
                    visibility.show_hidden,
                )
                .rev()
                .map(|entry| (entry, 1)),
        );
    }
    while let Some((entry, depth)) = pending.pop() {
        work.check()?;
        if include_root || depth != 0 {
            let (value, class, tag) = entry.discovery_candidate();
            candidates.push((DiscoveryHandle::Retained(value), class, Some(tag)));
        }
        if max_depth.is_none_or(|max| depth < max) {
            pending.extend(
                state
                    .app_menus
                    .discovery_children_of_entry(
                        entry,
                        runtime,
                        visibility.in_callback,
                        visibility.show_hidden,
                    )
                    .rev()
                    .map(|child| (child, depth + 1)),
            );
        }
    }
    Ok(candidates)
}

pub(crate) fn find_subtree(
    runtime: &RuntimeContext,
    work: &CoordinateWork<'_>,
    selection: &GraphicsPropertySelection,
    original: &Value,
    traversal: SubtreeTraversal,
    matches_properties: impl Fn(&str, Option<&str>) -> BuiltinResult<bool>,
    name: &'static str,
) -> BuiltinResult<Value> {
    const LIMIT: usize = runmat_plot::plots::app_control::MAX_APP_GRID_CHILDREN;
    let SubtreeTraversal {
        include_root,
        include_hidden,
        max_depth,
        controls_only,
        axes_only,
        menus_only,
    } = traversal;
    work.check()?;
    #[cfg(any(test, feature = "app-ui"))]
    let mut read_revision = None;
    let candidates = {
        let mut guard = registry();
        let figure = matches!(
            selection.receiver().kind(),
            GraphicsReceiverKind::Figure { .. }
        );
        if figure && !controls_only && !menus_only && max_depth != Some(0) {
            prepare_figure_discovery(&mut guard, selection, runtime, work, name)?;
        }
        let state = selection
            .validate(&guard)
            .map_err(|error| map_figure_error(name, error))?;
        let owner = runtime.local_identity();
        let mut visibility = HandleDiscovery::for_read(&guard, state, runtime);
        visibility.show_hidden |= include_hidden;
        let mut stack = Vec::new();
        let mut candidates: Vec<DiscoveryCandidate<'_>> = Vec::new();
        let mut axes = Vec::new();
        let mut annotations = Vec::new();
        let mut tables = Vec::new();
        let app_limit = if figure {
            if !state.has_menu_discovery() && !menus_only {
                require_app_figure(state, runtime, name)?;
            }
            if include_root {
                candidates.push((
                    DiscoveryHandle::Original(original),
                    "figure",
                    Some(state.tag.clone()),
                ));
            }
            if max_depth != Some(0) && !menus_only {
                let controls = if controls_only {
                    direct_children(state, None, owner, visibility, name)?
                } else {
                    let children = direct_figure_children(
                        &guard, state, selection, runtime, work, visibility, name,
                    )?
                    .ok_or_else(|| {
                        failure(
                            name,
                            "typed Figure search cannot include unowned plot children",
                        )
                    })?;
                    axes = children.axes;
                    tables = children.tables;
                    annotations = children.annotations;
                    children.controls
                };
                for child in controls.into_iter().rev() {
                    stack.push((AppFinding::Control(child), 1));
                }
            }
            LIMIT
        } else if let GraphicsReceiverKind::Axes { index, .. } = selection.receiver().kind() {
            let entry = state
                .axes_receivers
                .get(&index)
                .ok_or_else(|| failure(name, "axes retired during discovery"))?;
            if !entry
                .value
                .as_ref()
                .is_some_and(|v| v.is_visible_to(Some(runtime)))
            {
                return Err(failure(name, "axes belong to a different session"));
            }
            if include_root {
                candidates.push((DiscoveryHandle::Original(original), "axes", None));
            }
            if max_depth != Some(0) && !menus_only && !controls_only && !axes_only {
                let charts = direct_axes_children(
                    &guard,
                    state,
                    selection.figure_handle(),
                    index,
                    work,
                    Some(runtime),
                    include_hidden,
                    name,
                )?;
                candidates.extend(
                    charts
                        .into_iter()
                        .map(|(kind, value)| (DiscoveryHandle::Retained(value), kind, None)),
                );
            }
            LIMIT
        } else if selection.receiver().kind() == GraphicsReceiverKind::Menu || menus_only {
            LIMIT
        } else {
            let slot = owned_slot(runtime, selection, state, name)?;
            let root = HierarchyControl::at(state, owner, slot, name)?;
            if visibility.includes(root.entry) {
                stack.push((AppFinding::Control(root), 0));
            }
            LIMIT
        };
        #[cfg(any(test, feature = "app-ui"))]
        if !controls_only && (figure || selection.receiver().kind() == GraphicsReceiverKind::Menu) {
            if state.has_menu_discovery() {
                read_revision = Some(MenuDiscoveryRevision::capture(&guard, state, selection));
            }
            candidates.extend(menu_candidates(
                &guard,
                state,
                runtime,
                work,
                selection,
                max_depth,
                visibility,
                include_root,
                name,
            )?);
        }
        let control_base = candidates.len();
        while let Some((child, depth)) = stack.pop() {
            if candidates.len() - control_base >= app_limit {
                return Err(failure(name, "app subtree exceeds the live control limit"));
            }
            let control =
                match child {
                    AppFinding::Control(control) => control,
                    AppFinding::Table(value) => {
                        candidates.push((DiscoveryHandle::Retained(value), "uitable", None));
                        continue;
                    }
                    AppFinding::Axes(index, value) => {
                        candidates.push((DiscoveryHandle::Retained(value), "axes", None));
                        if !axes_only && max_depth.is_none_or(|max| depth < max) {
                            let charts = direct_axes_children(
                                &guard,
                                state,
                                selection.figure_handle(),
                                index,
                                work,
                                Some(runtime),
                                include_hidden,
                                name,
                            )?;
                            candidates.extend(charts.into_iter().map(|(kind, value)| {
                                (DiscoveryHandle::Retained(value), kind, None)
                            }));
                        }
                        continue;
                    }
                };
            if include_root || depth != 0 {
                candidates.push((
                    DiscoveryHandle::Retained(control.entry.receiver_value.clone()),
                    graphics_type(control.entry.class),
                    Some(control.entry.properties.tag.clone().unwrap_or_default()),
                ));
            }
            if control.frame.kind.accepts_children() && max_depth.is_none_or(|max| depth < max) {
                if control.frame.grid.is_some() {
                    for child in grid::visible_grid_children(
                        state,
                        control.frame.slot,
                        runtime,
                        visibility,
                        name,
                    )? {
                        let child = match child.key {
                            runmat_value::GraphicsGridChild::AppControl(slot) => {
                                AppFinding::Control(HierarchyControl::at(state, owner, slot, name)?)
                            }
                            runmat_value::GraphicsGridChild::UiTable(_) if !controls_only => {
                                AppFinding::Table(child.value.clone())
                            }
                            runmat_value::GraphicsGridChild::UiTable(_) => continue,
                            runmat_value::GraphicsGridChild::UiAxes(index) if !controls_only => {
                                AppFinding::Axes(index, child.value.clone())
                            }
                            runmat_value::GraphicsGridChild::UiAxes(_) => continue,
                        };
                        stack.push((child, depth + 1));
                    }
                } else {
                    for child in direct_children(state, Some(&control), owner, visibility, name)?
                        .into_iter()
                        .rev()
                    {
                        stack.push((AppFinding::Control(child), depth + 1));
                    }
                }
            }
        }
        candidates.extend(
            tables
                .into_iter()
                .map(|value| (DiscoveryHandle::Retained(value), "uitable", None)),
        );
        candidates.extend(
            annotations
                .into_iter()
                .map(|(kind, value)| (DiscoveryHandle::Retained(value), kind, None)),
        );
        for (index, value) in axes {
            candidates.push((value, "axes", None));
            if !axes_only && max_depth != Some(1) {
                let charts = direct_axes_children(
                    &guard,
                    state,
                    selection.figure_handle(),
                    index,
                    work,
                    Some(runtime),
                    include_hidden,
                    name,
                )?;
                candidates.extend(
                    charts
                        .into_iter()
                        .map(|(kind, value)| (DiscoveryHandle::Retained(value), kind, None)),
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
    let matched = publish_handles(Some(runtime), work, selection, matched, name)?;
    #[cfg(any(test, feature = "app-ui"))]
    if let Some(revision) = read_revision {
        revision.ensure_current(&registry(), runtime, name)?;
    }
    Ok(matched.with_owned(|value| value))
}

/// Exact-Type menu search from a legacy Figure number or the graphics root.
/// Uses the same walker as a typed root without converting menus to numbers.
#[cfg(any(test, feature = "app-ui"))]
pub(crate) fn find_menu_roots(
    runtime: &RuntimeContext,
    work: &CoordinateWork<'_>,
    roots: &[Option<FigureHandle>],
    max_depth: Option<usize>,
    matches_properties: impl Fn(&str, Option<&str>) -> BuiltinResult<bool>,
    name: &'static str,
) -> BuiltinResult<Value> {
    let (candidates, revisions) = {
        let guard = registry();
        let mut candidates = Vec::new();
        let mut revisions = Vec::new();
        let mut capture_root = |state: &FigureState, depth| -> BuiltinResult<()> {
            work.check()?;
            if !state.has_menu_discovery()
                || depth == Some(0)
                || state.control_owner != Some(runtime.local_identity())
            {
                return Ok(());
            }
            let receiver = state
                .figure_receiver
                .as_ref()
                .ok_or_else(|| failure(name, "menu hierarchy has no exact Figure"))?;
            if runtime
                .graphics_callback_mutation()
                .is_some_and(|scope| !scope.admits(receiver, &state.scene_lease))
            {
                return Ok(());
            }
            let selected = GraphicsPropertySelection::capture_in_registry(receiver.clone(), &guard)
                .map_err(|cause| map_figure_error(name, cause))?;
            candidates.extend(menu_candidates(
                &guard,
                state,
                runtime,
                work,
                &selected,
                depth,
                HandleDiscovery::for_read(&guard, state, runtime),
                true,
                name,
            )?);
            revisions.push(MenuDiscoveryRevision::capture(&guard, state, &selected));
            Ok(())
        };
        for root in roots {
            if let Some(figure) = root {
                if let Some(state) = guard.figures.get(figure) {
                    capture_root(state, max_depth)?;
                }
            } else if max_depth != Some(0) {
                // Match the ordinary graphics-root Figure order.
                let mut figures: Vec<_> = guard.figures.iter().collect();
                figures.sort_unstable_by_key(|(handle, _)| handle.as_u32());
                for (_, state) in figures {
                    capture_root(state, max_depth.map(|depth| depth - 1))?;
                }
            }
        }
        (candidates, revisions)
    };
    let mut matched = Vec::new();
    for (handle, class, tag) in candidates {
        work.check()?;
        if matches_properties(class, tag.as_deref())? {
            matched.push(handle);
        }
    }
    let matched = resolve_handles(Some(runtime), work, matched, name)?;
    let guard = registry();
    for revision in revisions {
        revision.ensure_current(&guard, runtime, name)?;
    }
    drop(guard);
    Ok(matched.with_owned(|value| value))
}

#[cfg(any(test, feature = "app-ui"))]
pub(in super::super) fn publish_retained_graphics_handles(
    runtime: &RuntimeContext,
    work: &CoordinateWork<'_>,
    selection: &GraphicsPropertySelection,
    handles: Vec<callbacks::GraphicsValueToken>,
    name: &'static str,
) -> BuiltinResult<Value> {
    let handles = handles.into_iter().map(DiscoveryHandle::Retained).collect();
    Ok(publish_handles(Some(runtime), work, selection, handles, name)?.with_owned(|value| value))
}

/// Assemble an ordered result from the registry's existing leases. Resolving
/// the whole list together keeps earlier values rooted during allocation.
pub(crate) fn resolve_children(
    runtime: Option<&RuntimeContext>,
    handles: &[f64],
    name: &'static str,
) -> BuiltinResult<Option<RootedValue>> {
    // Legacy coordinates without issued receivers remain numeric. Resolve
    // the whole list together so mixed arrays keep their order and shape.
    if handles.is_empty() {
        return Ok(None);
    }
    let work = CoordinateWork::admit(runtime, name)?;
    let mut children = Vec::new();
    for &handle in handles {
        work.check()?;
        let Some(receiver) = super::super::existing_plot_child_graphics_receiver(handle as u64)
            .or_else(|| super::super::axes_receiver_for_alias(handle as u64))
        else {
            return Ok(None);
        };
        children.push(DiscoveryHandle::Exact(receiver));
    }
    resolve_handles(runtime, &work, children, name).map(Some)
}

pub(super) fn empty_handles(name: &'static str) -> BuiltinResult<Value> {
    let empty = ObjectArray::empty(runmat_types::standard::GRAPHICS_PLACEHOLDER, vec![0, 0])
        .map_err(|message| plotting_error(name, message))?;
    Ok(Value::ObjectArray(empty))
}

fn publish_handles(
    runtime: Option<&RuntimeContext>,
    work: &CoordinateWork<'_>,
    selection: &GraphicsPropertySelection,
    handles: Vec<DiscoveryHandle<'_>>,
    name: &'static str,
) -> BuiltinResult<RootedValue> {
    let value = resolve_handles(runtime, work, handles, name)?;
    selection
        .ensure_current()
        .map_err(|error| map_figure_error(name, error))?;
    Ok(value)
}

fn resolve_handles(
    runtime: Option<&RuntimeContext>,
    work: &CoordinateWork<'_>,
    handles: Vec<DiscoveryHandle<'_>>,
    name: &'static str,
) -> BuiltinResult<RootedValue> {
    work.check()?;
    let _scope = runtime.map(RuntimeContext::enter);
    let value = if handles.is_empty() {
        RootedValue::in_optional_context(empty_handles(name)?, runtime)?
    } else {
        let mut values = Vec::with_capacity(handles.len());
        for handle in handles {
            work.check()?;
            let value = match handle {
                DiscoveryHandle::Original(value) => value.clone(),
                DiscoveryHandle::Retained(token) => token
                    .resolve_in_context(runtime)
                    .ok_or_else(|| failure(name, "app handle retired during discovery"))?,
                DiscoveryHandle::Exact(receiver) => match receiver.kind() {
                    GraphicsReceiverKind::Axes { .. } => {
                        super::super::tiles::retain_axes_object(receiver, runtime, name)?
                    }
                    GraphicsReceiverKind::PlotChild { .. } => {
                        super::super::graphics_receiver::graphics_receiver_object_in_context(
                            receiver, runtime,
                        )
                        .map_err(|e| {
                            crate::builtins::plotting::plotting_error_with_source(
                                name,
                                e.to_string(),
                                e,
                            )
                        })?
                        .ok_or_else(|| failure(name, "chart retired during discovery"))?
                    }
                    _ => return Err(failure(name, "unexpected graphics child")),
                },
            };
            values.push(RootedValue::in_optional_context(value, runtime)?);
        }
        collect_graphics_handles(runtime, values, name, false)?
    };
    work.check()?;
    Ok(value)
}

pub(crate) fn collect_graphics_handles(
    runtime: Option<&RuntimeContext>,
    mut values: Vec<RootedValue>,
    name: &'static str,
    row: bool,
) -> BuiltinResult<RootedValue> {
    Ok(if values.len() == 1 {
        values.pop().expect("one rooted graphics handle")
    } else {
        let family = BuiltinObjectArrayFamily::GraphicsHandle;
        let class = family
            .common_class(values.iter().map(|child| Some(child.value())))
            .ok_or_else(|| failure(name, "app handle has an unexpected graphics class"))?;
        let shape = if row {
            [1, values.len()]
        } else {
            [values.len(), 1]
        };
        let mut output = ObjectArrayConstruction::with_capacity(
            runtime,
            Class::BuiltinFamily(family, class),
            values.len(),
            &shape,
            0,
            false,
        )?;
        for child in &values {
            output.push(child.value().clone())?;
        }
        output.finish()?
    })
}
