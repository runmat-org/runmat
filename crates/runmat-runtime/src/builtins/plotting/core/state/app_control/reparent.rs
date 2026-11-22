//! Move a live control within its original selected app Figure.

use super::*;

pub(super) async fn selected(
    runtime: &RuntimeContext,
    work: &CoordinateWork<'_>,
    child: &GraphicsPropertySelection,
    parent: &Value,
    name: &'static str,
) -> BuiltinResult<()> {
    let (source, slot) = selected_control_source(runtime, child, name)?;
    let original = source.app_control_frames();
    let root = original
        .iter()
        .find(|frame| {
            frame.slot == slot
                && (frame.kind.has_styled_text() || frame.kind == AppControlKind::GridLayout)
        })
        .ok_or_else(|| {
            failure(
                name,
                "Parent reassignment requires a live Label, CheckBox or GridLayout",
            )
        })?;
    let parent = select_control_parent(runtime, parent, root.kind, name)?;
    if !parent
        .selection()
        .figure_receiver()
        .shares_lease(child.figure_receiver())
    {
        return Err(failure(
            name,
            "Parent cannot move this control to another Figure",
        ));
    }
    let destination = parent.parent_slot();
    if destination.is_some_and(|destination| is_in_subtree(original, destination, slot)) {
        return Err(failure(
            name,
            "Parent cannot be this control or its descendant",
        ));
    }
    if root.parent_slot == destination {
        work.check()?;
        let guard = registry();
        parent.into_current(&guard, name)?;
        child
            .validate(&guard)
            .map_err(|error| map_figure_error(name, error))?;
        return Ok(());
    }

    let (mut subtree, mut frames): (Vec<_>, Vec<_>) = original
        .iter()
        .cloned()
        .partition(|frame| is_in_subtree(original, frame.slot, slot));
    // The existing snapshot is a validated parent-before-child hierarchy.
    let moved = subtree.first_mut().expect("exact selected subtree root");
    moved.parent_slot = destination;
    moved.grid_cell = None;
    grid::attach(&mut frames, moved, false, name)?;
    let has_grid = moved.grid_cell.is_some();
    #[cfg(any(test, feature = "menu-qualification"))]
    let slots = subtree.iter().map(|frame| frame.slot).collect::<Vec<_>>();
    // Keep each descendant's slot, parent and cell. Only the root receives
    // a cell and layout-options lease issued by its new direct parent.
    frames.extend(subtree);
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
        |guard, _state, _| {
            parent.into_current(guard, name)?;
            #[cfg(any(test, feature = "menu-qualification"))]
            if slots
                .iter()
                .any(|&slot| !lifecycle::admits_live_control_mutation(_state, slot))
            {
                return Err(failure(name, "cannot move a subtree reserved for deletion"));
            }
            Ok(())
        },
        name,
        |entry| std::mem::replace(&mut entry.layout, layout),
    )?;
    drop(old_layout);
    complete_update(runtime, work, Some((service, scene)), defer).await
}
