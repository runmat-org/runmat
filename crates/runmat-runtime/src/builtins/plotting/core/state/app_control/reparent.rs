//! Move a live control within its original selected app Figure.

use super::*;
use runmat_plot::plots::app_control::MAX_APP_CONTROLS_PER_FIGURE;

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
                && (frame.kind.has_styled_text()
                    || frame.kind == AppControlKind::GridLayout
                    || frame.kind.has_panel_body()
                    || classic::style_name(frame.kind).is_some())
        })
        .ok_or_else(|| {
            failure(
                name,
                "Parent reassignment requires a live supported control",
            )
        })?;
    // The class decides which edit fields an ordinary Figure admits.
    let class = {
        let guard = registry();
        child
            .validate(&guard)
            .ok()
            .and_then(|state| state.app_controls.get(&slot))
            .map(|entry| entry.class)
    };
    let classic_control = class == Some(runmat_types::standard::UI_CONTROL);
    let parent = select_control_parent_for_class(runtime, parent, root.kind, class, name)?;
    if classic_control {
        // A uicontrol's Parent is a Figure, Panel, ButtonGroup or Tab.
        classic::validate_parent(&parent, name)?;
    }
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
    if root.parent_slot == destination {
        work.check()?;
        let guard = registry();
        parent.into_current(&guard, name)?;
        child
            .validate(&guard)
            .map_err(|error| map_figure_error(name, error))?;
        return work.check_invocation();
    }

    // The admitted snapshot is bounded and stores parents before children.
    // Find the subtree before copying any frame or asking the host to stage it.
    let mut in_subtree = [false; MAX_APP_CONTROLS_PER_FIGURE];
    let mut subtree_len = 0;
    for frame in original {
        let belongs = frame.slot == slot
            || frame
                .parent_slot
                .is_some_and(|parent| in_subtree[parent as usize]);
        in_subtree[frame.slot as usize] = belongs;
        subtree_len += usize::from(belongs);
    }
    if destination.is_some_and(|destination| in_subtree[destination as usize]) {
        return Err(failure(
            name,
            "Parent cannot be this control or its descendant",
        ));
    }
    let mut frames = Vec::with_capacity(original.len());
    let mut subtree = Vec::with_capacity(subtree_len);
    for frame in original {
        if in_subtree[frame.slot as usize] {
            subtree.push(frame.clone());
        } else {
            frames.push(frame.clone());
        }
    }
    let moved = subtree.first_mut().expect("exact selected subtree root");
    moved.parent_slot = destination;
    moved.grid_cell = None;
    grid::attach(&source, &mut frames, moved, false, name)?;
    let has_grid = moved.grid_cell.is_some();
    // Keep each descendant's slot, parent and cell. Only the root receives
    // a cell and layout-options lease issued by its new direct parent.
    frames.extend(subtree);
    let (service, candidate) = admit(runtime, work, child, &source, frames, name)?;
    let mut retirement = callbacks::retire_revoked_values_on_exit(Some(runtime));
    retirement.arm();
    let layout = has_grid
        .then(|| {
            new_layout_entry(
                runtime,
                child.figure_handle(),
                runmat_value::GraphicsGridChild::AppControl(slot),
                name,
            )
        })
        .transpose()?;
    let defer = runtime.graphics_callback_mutation().is_some();
    if defer {
        stage_successor_for_flush(runtime, work, service.as_ref(), child, name)?;
    }
    work.check()?;
    let (scene, old_layout) = commit_control_update(
        runtime,
        work,
        child,
        &source,
        candidate,
        |guard, state, _| {
            parent.into_current(guard, name)?;
            for frame in original
                .iter()
                .filter(|frame| in_subtree[frame.slot as usize])
            {
                if !state.app_controls.get(&frame.slot).is_some_and(|entry| {
                    entry.owner == runtime.local_identity()
                        && entry.is_live_receiver(&entry.receiver)
                }) {
                    return Err(failure(
                        name,
                        "control subtree contains a retired or foreign receiver",
                    ));
                }
                #[cfg(any(test, feature = "app-ui"))]
                if !lifecycle::admits_live_control_mutation(state, frame.slot) {
                    return Err(failure(name, "cannot move a subtree reserved for deletion"));
                }
            }
            Ok(())
        },
        name,
        |entry| std::mem::replace(&mut entry.layout, layout),
    )?;
    drop(old_layout);
    complete_update(runtime, work, Some((service, scene)), defer).await
}
