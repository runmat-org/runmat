//! Publish a prepared app axes in the exact parent scene.

use super::*;
use crate::builtins::plotting::properties::AppAxesEdits;
use crate::execution::RootedValue;

pub(super) fn issue_axes(
    handle: FigureHandle,
    index: usize,
    builtin: &'static str,
) -> BuiltinResult<GraphicsReceiverRef> {
    issue_graphics_receiver(GraphicsReceiverKind::Axes {
        figure: handle.as_u32(),
        index,
    })
    .map_err(|error| map_figure_error(builtin, error.into()))
}

pub(crate) fn create_app_axes(
    parent: Option<GraphicsPropertySelection>,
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
        return publish_app_figure(figure, String::new(), Some(index), BUILTIN, check);
    };
    let handle = parent.figure_handle();
    let (index, extent) = {
        let guard = registry();
        let state = parent
            .validate(&guard)
            .map_err(|error| map_figure_error(BUILTIN, error))?;
        if !matches!(
            parent.receiver().kind(),
            GraphicsReceiverKind::Figure { .. }
        ) || state.figure.kind() != FigureKind::Ui
        {
            return Err(super::super::plotting_error(
                BUILTIN,
                "uiaxes: Parent must be a live app figure",
            ));
        }
        (state.figure.next_ui_axes_slot(), state.figure.position)
    };
    let layout = edits.resolve_layout(extent)?;

    let receiver = issue_axes(handle, index, BUILTIN)?;
    let value = graphics_receiver::materialize_receiver_object(
        runmat_types::standard::UI_AXES,
        receiver.clone(),
    )
    .map_err(|error| plotting_error_with_source(BUILTIN, error.to_string(), error))?;
    let rooted = RootedValue::new(value).map_err(|error| error.into_runtime_error())?;

    let (figure, scene, revision) = {
        let mut guard = registry();
        check()?;
        // Revalidate the original scene after rooting the output. A closed,
        // replaced or changed parent cannot receive this prepared child.
        parent
            .validate(&guard)
            .map_err(|error| map_figure_error(BUILTIN, error))?;
        let state = get_state_mut(&mut guard, handle);
        let allocated = state.figure.add_ui_axes();
        debug_assert_eq!(allocated, index);
        edits.apply(&mut state.figure, index, layout);
        state.figure.set_active_axes_index(index);
        state
            .axes_receivers
            .insert(index, AxesReceiverEntry::new(receiver));
        state.active_axes = index;
        state.reset_cycle(index);
        state.revision = state.revision.wrapping_add(1);
        let publication = (
            state.figure.clone(),
            state.scene_lease.clone(),
            state.revision,
        );
        guard.current = handle;
        publication
    };
    notify_event(FigureEventView {
        handle,
        kind: FigureEventKind::Updated,
        revision: Some(revision),
        figure: Some(&figure),
        receiver: Some(parent.figure_receiver()),
        scene: Some(&scene),
    });
    Ok(rooted)
}
