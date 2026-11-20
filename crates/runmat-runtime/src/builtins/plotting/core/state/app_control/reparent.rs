//! Move a live Label inside its original selected app Figure.

use super::*;

pub(super) async fn label(
    runtime: &RuntimeContext,
    work: &CoordinateWork<'_>,
    child: &GraphicsPropertySelection,
    parent: &Value,
    name: &'static str,
) -> BuiltinResult<()> {
    let parent = super::super::super::properties::select_graphics_property(parent, name)?
        .ok_or_else(|| failure(name, "Label.Parent requires an exact live app container"))?;
    if !parent
        .figure_receiver()
        .shares_lease(child.figure_receiver())
    {
        return Err(failure(
            name,
            "Label.Parent cannot move a label to another Figure",
        ));
    }
    let parent =
        SelectedAppFigure::capture_child_parent(parent, runtime, AppControlKind::Label, name)?;
    let (source, slot) = selected_control_source(runtime, child, name)?;
    let original = source
        .app_control_frames()
        .iter()
        .position(|frame| frame.slot == slot && frame.kind == AppControlKind::Label)
        .ok_or_else(|| {
            failure(
                name,
                "Parent reassignment is only supported for a live Label",
            )
        })?;
    if source.app_control_frames()[original].parent_slot == parent.parent_slot() {
        work.check()?;
        let guard = registry();
        parent.into_current(&guard, name)?;
        child
            .validate(&guard)
            .map_err(|error| map_figure_error(name, error))?;
        return Ok(());
    }

    let mut frames = source.app_control_frames().to_vec();
    let mut moved = frames.remove(original);
    moved.parent_slot = parent.parent_slot();
    moved.grid_cell = None;
    grid::attach(&mut frames, &mut moved, false, name)?;
    let has_grid = moved.grid_cell.is_some();
    // The child is a leaf. Append it after its new parent while preserving
    // the order of all other frames and the exact slot of the moved label.
    frames.push(moved);
    let (service, candidate) = admit(runtime, work, child, &source, frames, name)?;
    let mut retirement = callbacks::retire_revoked_values_on_exit(Some(runtime));
    retirement.arm();
    let layout = has_grid
        .then(|| new_layout_entry(runtime, child.figure_handle(), slot, name))
        .transpose()?;
    let defer = runtime.graphics_callback_mutation().is_some();
    if defer {
        stage_successor_for_flush(runtime, work, service.as_ref(), child, name)?;
    }
    work.check()?;
    let (scene, old_layout) = commit_control_update(
        runtime,
        child,
        &source,
        candidate,
        Some(parent),
        name,
        |entry| std::mem::replace(&mut entry.layout, layout),
    )?;
    drop(old_layout);
    complete_update(runtime, work, Some((service, scene)), defer).await
}
