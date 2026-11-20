//! Downward discovery through the existing selected app-control hierarchy.
use super::*;
use crate::execution::object_array::{Class, ObjectArrayConstruction};
use runmat_value::{BuiltinObjectArrayFamily, ObjectArray};

fn direct_children<'a>(
    state: &'a FigureState,
    parent: &HierarchyControl<'a>,
    owner: RuntimeContextLocalId,
    name: &'static str,
) -> BuiltinResult<Vec<HierarchyControl<'a>>> {
    let mut children = state
        .figure
        .app_control_frames()
        .iter()
        .filter(|frame| frame.parent_slot == Some(parent.frame.slot))
        .map(|frame| {
            // The frame describes placement. The live Runtime entry owns
            // the handle; a replay-only or foreign child supplies no handle.
            HierarchyControl::from_frame(state, owner, frame, name)
        })
        .collect::<BuiltinResult<Vec<_>>>()?;
    if !parent.frame.kind.has_tab_header() {
        // Ordinary controls paint back-to-front. Tab children instead follow
        // the display order of the tab headers.
        children.reverse();
    }
    Ok(children)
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
        direct_children(state, &parent, owner, name)?
            .into_iter()
            .map(|child| child.entry.receiver_value.clone())
            .collect()
    };
    publish_handles(runtime, work, selection, children, name)
}

pub(crate) fn find_subtree(
    runtime: &RuntimeContext,
    work: &CoordinateWork<'_>,
    selection: &GraphicsPropertySelection,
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
        let slot = owned_slot(runtime, selection, state, name)?;
        let owner = runtime.local_identity();
        let mut stack = vec![(HierarchyControl::at(state, owner, slot, name)?, 0usize)];
        let mut candidates = Vec::new();
        while let Some((control, depth)) = stack.pop() {
            if candidates.len() >= LIMIT {
                return Err(failure(name, "app subtree exceeds the live control limit"));
            }
            candidates.push((
                control.entry.receiver_value.clone(),
                graphics_type(control.frame.kind),
            ));
            if control.frame.kind.accepts_children() && max_depth.is_none_or(|max| depth < max) {
                for child in direct_children(state, &control, owner, name)?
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
    publish_handles(runtime, work, selection, matched, name)
}

fn publish_handles(
    runtime: &RuntimeContext,
    work: &CoordinateWork<'_>,
    selection: &GraphicsPropertySelection,
    handles: Vec<callbacks::GraphicsValueToken>,
    name: &'static str,
) -> BuiltinResult<Value> {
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
            let value = handle
                .resolve_in_context(Some(runtime))
                .ok_or_else(|| failure(name, "app handle retired during discovery"))?;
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
    Ok(value.with_owned(|value| value))
}
