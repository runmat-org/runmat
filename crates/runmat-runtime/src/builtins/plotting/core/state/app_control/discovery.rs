//! Downward discovery through the existing selected app-control hierarchy.
use super::*;
use crate::execution::object_array::{Class, ObjectArrayConstruction};
use runmat_value::{BuiltinObjectArrayFamily, ObjectArray};

fn direct_children(
    state: &FigureState,
    parent: HierarchyControl<'_>,
    owner: RuntimeContextLocalId,
    name: &'static str,
) -> BuiltinResult<Vec<GraphicsReceiverRef>> {
    if !parent.frame.kind.accepts_children() {
        return Err(failure(name, "control has no Children property"));
    }
    let mut children = state
        .figure
        .app_control_frames()
        .iter()
        .filter(|frame| frame.parent_slot == Some(parent.frame.slot))
        .map(|frame| {
            // The frame describes placement. The live Runtime entry owns
            // the handle; a replay-only or foreign child supplies no handle.
            HierarchyControl::from_frame(state, owner, frame, name)
                .map(|child| child.receiver.clone())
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
        direct_children(state, parent, owner, name)?
    };
    work.check()?;
    let _scope = runtime.enter();
    let value = if children.is_empty() {
        let empty = ObjectArray::empty(runmat_types::standard::GRAPHICS_PLACEHOLDER, vec![0, 0])
            .map_err(|message| plotting_error(name, message))?;
        RootedValue::in_context(Value::ObjectArray(empty), runtime)?
    } else {
        let mut values = Vec::with_capacity(children.len());
        for child in children {
            work.check()?;
            let value = graphics_receiver::graphics_receiver_object(child)
                .map_err(|source| {
                    plotting_error_with_source(name, "graphics child allocation failed", source)
                })?
                .ok_or_else(|| failure(name, "app child retired during Children read"))?;
            // Materializing the next child may collect; protect this exact
            // handle before issuing another allocation.
            values.push(RootedValue::in_context(value, runtime)?);
        }
        if values.len() == 1 {
            values.pop().expect("one rooted child")
        } else {
            let family = BuiltinObjectArrayFamily::GraphicsHandle;
            let class = family
                .common_class(values.iter().map(|child| Some(child.value())))
                .ok_or_else(|| failure(name, "app child has an unexpected graphics class"))?;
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
