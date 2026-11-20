//! Downward discovery through the existing selected app-control hierarchy.
use super::*;
use crate::execution::object_array::{Class, ObjectArrayConstruction};
use runmat_plot::plots::figure::FigureKind;
use runmat_value::{BuiltinObjectArrayFamily, ObjectArray};

fn direct_children<'a>(
    state: &'a FigureState,
    parent: Option<&HierarchyControl<'a>>,
    owner: RuntimeContextLocalId,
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
    if parent.is_none_or(|parent| !parent.frame.kind.has_tab_header()) {
        // Ordinary controls paint back-to-front. Tab children instead follow
        // the display order of the tab headers.
        children.reverse();
    }
    Ok(children)
}

fn require_ui_figure(state: &FigureState, name: &'static str) -> BuiltinResult<()> {
    if state.figure.kind() != FigureKind::Ui {
        return Err(failure(name, "typed Figure discovery requires a uifigure"));
    }
    Ok(())
}

fn has_plot_children(guard: &PlotRegistry, state: &FigureState, figure: FigureHandle) -> bool {
    (0..axes_count(state)).any(|index| state.figure.axes_is_live(index))
        || state.figure.sg_title.is_some()
        || state.figure.plots().next().is_some()
        || state.figure.geometry_source().is_some()
        || guard
            .plot_children
            .iter()
            .any(|(_, child)| child.figure_axes().0 == figure)
}

enum DiscoveryHandle<'a> {
    Original(&'a Value),
    Control(callbacks::GraphicsValueToken),
}

/// Pure app figures project their live top-level app receivers. Pure plot
/// children keep the existing numeric property result; publishing both would
/// require a typed receiver for every plot child.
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
        require_ui_figure(state, name)?;
        if has_plot_children(&guard, state, selection.figure_handle()) {
            if state.figure.app_control_frames().is_empty() {
                return Ok(None);
            }
            return Err(failure(
                name,
                "cannot read typed Children for a Figure that mixes app controls and plot children",
            ));
        }
        direct_children(state, None, runtime.local_identity(), name)?
            .into_iter()
            .map(|child| DiscoveryHandle::Control(child.entry.receiver_value.clone()))
            .collect()
    };
    publish_handles(runtime, &work, selection, children, name).map(Some)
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
        direct_children(state, Some(&parent), owner, name)?
            .into_iter()
            .map(|child| DiscoveryHandle::Control(child.entry.receiver_value.clone()))
            .collect()
    };
    Ok(publish_handles(runtime, work, selection, children, name)?.with_owned(|value| value))
}

pub(crate) fn find_subtree(
    runtime: &RuntimeContext,
    work: &CoordinateWork<'_>,
    selection: &GraphicsPropertySelection,
    original: &Value,
    max_depth: Option<usize>,
    matches_type: impl Fn(&str) -> BuiltinResult<bool>,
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
        let mut stack = Vec::new();
        let mut candidates = Vec::new();
        let app_limit = if matches!(
            selection.receiver().kind(),
            GraphicsReceiverKind::Figure { .. }
        ) {
            require_ui_figure(state, name)?;
            candidates.push((DiscoveryHandle::Original(original), "figure"));
            if max_depth != Some(0) {
                if has_plot_children(&guard, state, selection.figure_handle()) {
                    return Err(failure(
                        name,
                        "typed Figure search cannot include plot children; use flat or a numeric plot search",
                    ));
                }
                for child in direct_children(state, None, owner, name)?.into_iter().rev() {
                    stack.push((child, 1));
                }
            }
            LIMIT + 1
        } else {
            let slot = owned_slot(runtime, selection, state, name)?;
            stack.push((HierarchyControl::at(state, owner, slot, name)?, 0));
            LIMIT
        };
        while let Some((control, depth)) = stack.pop() {
            if candidates.len() >= app_limit {
                return Err(failure(name, "app subtree exceeds the live control limit"));
            }
            candidates.push((
                DiscoveryHandle::Control(control.entry.receiver_value.clone()),
                graphics_type(control.frame.kind),
            ));
            if control.frame.kind.accepts_children() && max_depth.is_none_or(|max| depth < max) {
                for child in direct_children(state, Some(&control), owner, name)?
                    .into_iter()
                    .rev()
                {
                    stack.push((child, depth + 1));
                }
            }
        }
        candidates
    };
    // Predicate matching (including regex evaluation) and value resolution
    // never run while the registry is borrowed.
    let mut matched = Vec::new();
    for (value, graphics_type) in candidates {
        work.check()?;
        if matches_type(graphics_type)? {
            matched.push(value);
        }
    }
    Ok(publish_handles(runtime, work, selection, matched, name)?.with_owned(|value| value))
}

fn publish_handles(
    runtime: &RuntimeContext,
    work: &CoordinateWork<'_>,
    selection: &GraphicsPropertySelection,
    handles: Vec<DiscoveryHandle<'_>>,
    name: &'static str,
) -> BuiltinResult<RootedValue> {
    work.check()?;
    let _scope = runtime.enter();
    let value = if handles.is_empty() {
        let empty = ObjectArray::empty(runmat_types::standard::GRAPHICS_PLACEHOLDER, vec![0, 0])
            .map_err(|message| plotting_error(name, message))?;
        RootedValue::in_context(Value::ObjectArray(empty), runtime)?
    } else {
        let mut values = Vec::with_capacity(handles.len());
        for handle in handles {
            work.check()?;
            let value = match handle {
                DiscoveryHandle::Original(value) => value.clone(),
                DiscoveryHandle::Control(token) => token
                    .resolve_in_context(Some(runtime))
                    .ok_or_else(|| failure(name, "app handle retired during discovery"))?,
            };
            values.push(RootedValue::in_context(value, runtime)?);
        }
        if values.len() == 1 {
            values.pop().expect("one rooted graphics handle")
        } else {
            let family = BuiltinObjectArrayFamily::GraphicsHandle;
            let class = family
                .common_class(values.iter().map(|child| Some(child.value())))
                .ok_or_else(|| failure(name, "app handle has an unexpected graphics class"))?;
            let mut output = ObjectArrayConstruction::with_capacity(
                Some(runtime),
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
