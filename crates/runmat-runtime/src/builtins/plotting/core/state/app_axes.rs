//! Publish a prepared app axes in the exact parent scene.

use super::*;
use crate::builtins::plotting::properties::AppAxesEdits;
use crate::context::RuntimeContext;
use crate::execution::RootedValue;

pub(super) fn issue_axes(
    handle: FigureHandle,
    index: usize,
    builtin: &'static str,
) -> BuiltinResult<(GraphicsReceiverRef, runmat_value::GraphicsReceiverOwner)> {
    graphics_receiver::issue_axes_receiver(handle, index)
        .map_err(|error| map_figure_error(builtin, FigureError::from(error)))
}

pub(crate) fn create_app_axes(
    runtime: Option<&RuntimeContext>,
    parent: Option<SelectedAppFigure>,
    edits: AppAxesEdits,
    check: impl FnOnce() -> BuiltinResult<()>,
) -> BuiltinResult<RootedValue> {
    const BUILTIN: &str = "uiaxes";
    let Some(parent) = parent else {
        let mut figure = Figure::new_with_kind(FigureKind::Ui);
        let layout = edits.resolve_layout(figure.position)?;
        let index = figure.add_ui_axes();
        edits.apply(&mut figure, index, layout);
        figure.set_active_axes_index(index);
        return publish_app_figure(figure, String::new(), Some(index), runtime, BUILTIN, check);
    };
    let handle = parent.selection().figure_handle();
    let index = parent.figure().next_ui_axes_slot();
    let layout = edits.resolve_layout(parent.figure().position)?;

    let mut retirement = callbacks::retire_revoked_values_on_exit(runtime);
    let (receiver, owner) = issue_axes(handle, index, BUILTIN)?;
    let value = graphics_receiver::materialize_receiver_object(
        runmat_types::standard::UI_AXES,
        receiver.clone(),
    )
    .map_err(|error| plotting_error_with_source(BUILTIN, error.to_string(), error))?;
    let rooted = RootedValue::in_optional_context(value, runtime)?;
    let retained = callbacks::retain_value_in_context(runtime, rooted.value().clone(), BUILTIN)?;
    retirement.arm();

    let (figure, scene, revision, parent_receiver, replaced) = {
        let mut guard = registry();
        check()?;
        // Revalidate the original scene after rooting the output. A closed,
        // replaced or changed parent cannot receive this prepared child.
        let parent = parent.into_current(&guard, BUILTIN)?;
        let state = get_state_mut(&mut guard, handle);
        let allocated = state.figure.add_ui_axes();
        debug_assert_eq!(allocated, index);
        edits.apply(&mut state.figure, index, layout);
        state.figure.set_active_axes_index(index);
        let replaced = state.axes_receivers.insert(
            index,
            AxesReceiverEntry::with_value(receiver, owner, retained),
        );
        state.active_axes = index;
        state.reset_cycle(index);
        state.revision = state.revision.wrapping_add(1);
        let publication = (
            state.figure.clone(),
            state.scene_lease.clone(),
            state.revision,
            parent.figure_receiver().clone(),
            replaced,
        );
        guard.current = handle;
        publication
    };
    drop(replaced);
    notify_event(FigureEventView {
        handle,
        kind: FigureEventKind::Updated,
        revision: Some(revision),
        figure: Some(&figure),
        receiver: Some(&parent_receiver),
        scene: Some(&scene),
    });
    Ok(rooted)
}
