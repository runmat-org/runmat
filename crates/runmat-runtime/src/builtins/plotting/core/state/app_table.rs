//! Live app-table child; the renderer retains only its bounded display frame.

use super::callbacks::{
    retain_value_in_context, retire_revoked_values_on_exit, GraphicsValueToken,
};
use super::*;
use crate::builtins::plotting::coordinate_admission::terminal;
pub(crate) use crate::builtins::plotting::coordinate_admission::CoordinateWork;
use crate::context::{RuntimeContext, RuntimeGraphicsScene, RuntimeGraphicsSceneProposal};
use crate::execution::RootedValue;
use runmat_plot::plots::figure::UiTablePresentation;
use runmat_value::Value;

const BUILTIN: &str = "uitable";

pub(super) struct AppTableEntry {
    pub(super) receiver: GraphicsReceiverRef,
    pub(super) data: GraphicsValueToken,
    pub(super) app_data: AppData,
}

/// Withdraw an unpublished result on rejection or drop of its presenting
/// future. Retire only the exact issued child; preserve any sibling edits.
struct TablePublication<'a> {
    runtime: &'a RuntimeContext,
    child: Option<GraphicsReceiverRef>,
}

impl Drop for TablePublication<'_> {
    fn drop(&mut self) {
        let Some(receiver) = self.child.take() else {
            return;
        };
        let GraphicsReceiverKind::UiTable { figure, id } = receiver.kind() else {
            return;
        };
        let mut retirement = retire_revoked_values_on_exit(Some(self.runtime));
        retirement.arm();
        let handle = FigureHandle::from(figure);
        let (removed, snapshot, revision, scene, parent) = {
            let mut guard = registry();
            let Some(state) = guard.figures.get(&handle) else {
                return;
            };
            if !state
                .ui_table_receivers
                .get(&id)
                .is_some_and(|entry| entry.receiver.shares_lease(&receiver))
            {
                return;
            }
            let state = get_state_mut(&mut guard, handle);
            state.figure.remove_ui_table(id);
            state.revision = state.revision.wrapping_add(1);
            (
                state.ui_table_receivers.remove(&id),
                state.figure.snapshot(),
                state.revision,
                state.scene_lease.clone(),
                state.figure_receiver.clone(),
            )
        };
        drop(removed);
        // The registry correction is final even if a cancelled host cannot
        // repaint immediately. Stage the successor when the same host can.
        let _scope = self.runtime.enter();
        if let (Some(parent), Ok(service)) = (
            &parent,
            self.runtime
                .service_ports()
                .require_graphics_presentation(BUILTIN),
        ) {
            let _ = service.stage_scene(parent.clone());
        }
        notify_event(FigureEventView {
            handle,
            kind: FigureEventKind::Updated,
            revision: Some(revision),
            figure: Some(snapshot.as_ref()),
            receiver: parent.as_ref(),
            scene: Some(&scene),
        });
    }
}

pub(crate) async fn create(
    runtime: &RuntimeContext,
    work: &CoordinateWork<'_>,
    parent: SelectedAppFigure,
    data: Value,
    project: impl FnOnce(u32, &Value) -> BuiltinResult<UiTablePresentation>,
) -> BuiltinResult<RootedValue> {
    work.check()?;
    let service = runtime
        .service_ports()
        .require_graphics_presentation(BUILTIN)
        .map_err(crate::context::RuntimeCapabilityError::into_runtime_error)?
        .clone();
    let owner = parent.selection().figure_handle();
    let source = parent.figure();
    let id = (0..UiTablePresentation::MAX_COMPONENTS as u32)
        .find(|id| !source.ui_tables().iter().any(|entry| entry.id() == *id))
        .ok_or_else(|| error("app figure reached its admitted table limit"))?;
    let display = project(id, &data)?;
    let mut candidate = source.as_ref().clone();
    candidate.insert_ui_table(display).map_err(error)?;
    let bytes = candidate
        .retained_snapshot_bytes()
        .ok_or_else(|| error("prepared table scene exceeds retention bounds"))?;
    let proposal = RuntimeGraphicsSceneProposal::from_property(parent.selection(), source, bytes)?;
    {
        let _scope = runtime.enter();
        service.admit_scene_update(&proposal)?;
    }
    work.check()?;
    let receiver = issue_graphics_receiver(GraphicsReceiverKind::UiTable {
        figure: owner.as_u32(),
        id,
    })
    .map_err(|source| map_figure_error(BUILTIN, source.into()))?;
    let root = {
        let _scope = runtime.enter();
        let value = graphics_receiver::materialize_receiver_object(
            runmat_types::standard::UI_TABLE,
            receiver.clone(),
        )
        .map_err(|cause| plotting_error_with_source(BUILTIN, cause.to_string(), cause))?;
        RootedValue::new(value).map_err(|source| source.into_runtime_error())?
    };
    let mut retirement = retire_revoked_values_on_exit(Some(runtime));
    let mut publication = TablePublication {
        runtime,
        child: None,
    };
    let retained = {
        let _scope = runtime.enter();
        retain_value_in_context(Some(runtime), data, BUILTIN)?
    };
    retirement.arm();
    work.check()?;
    let (entry, parent_receiver) = {
        let mut guard = registry();
        let selection = parent.into_current(&guard, BUILTIN)?;
        let state = get_state_mut(&mut guard, owner);
        state.figure = candidate.into();
        state.ui_table_receivers.insert(
            id,
            AppTableEntry {
                receiver: receiver.clone(),
                data: retained,
                app_data: AppData::default(),
            },
        );
        state.revision = state.revision.wrapping_add(1);
        let entry = FigureSnapshotEntry {
            handle: owner,
            revision: state.revision,
            scene_lease: state.scene_lease.clone(),
            figure: state.figure.snapshot(),
        };
        publication.child = Some(receiver.clone());
        (entry, selection.figure_receiver().clone())
    };
    let scene = RuntimeGraphicsScene {
        receiver: parent_receiver.clone(),
        snapshot: entry.clone(),
    };
    let mut presentation = std::pin::pin!(crate::context::complete_selected_graphics(
        runtime,
        service.as_ref(),
        scene
    ));
    std::future::poll_fn(|cx| {
        let _scope = runtime.enter();
        core::future::Future::poll(presentation.as_mut(), cx)
    })
    .await?;
    work.check()?;
    if !graphics_receiver_valid(&receiver) {
        return Err(error("app table retired during presentation"));
    }
    let _ = publication.child.take();
    notify_event(FigureEventView {
        handle: owner,
        kind: FigureEventKind::Updated,
        revision: Some(entry.revision),
        figure: Some(entry.figure.as_ref()),
        receiver: Some(&parent_receiver),
        scene: Some(&entry.scene_lease),
    });
    Ok(root)
}

pub(crate) fn read_data(
    selection: &GraphicsPropertySelection,
    runtime: Option<&RuntimeContext>,
    builtin: &'static str,
) -> BuiltinResult<Value> {
    let work = CoordinateWork::admit(runtime, builtin)?;
    let GraphicsReceiverKind::UiTable { id, .. } = selection.receiver().kind() else {
        return Err(error("selected receiver is not an app table"));
    };
    let token = {
        let guard = registry();
        let state = selection
            .validate(&guard)
            .map_err(|source| map_figure_error(builtin, source))?;
        state
            .ui_table_receivers
            .get(&id)
            .ok_or_else(|| error("selected app table has retired"))?
            .data
            .clone()
    };
    let value = token
        .resolve_in_context(runtime)
        .ok_or_else(|| error("app table data belongs to another runtime"))?;
    work.check()?;
    selection
        .ensure_current()
        .map_err(|source| map_figure_error(builtin, source))?;
    Ok(value)
}

fn error(detail: &'static str) -> RuntimeError {
    terminal(
        crate::build_runtime_error(format!("{BUILTIN}: {detail}"))
            .with_builtin(BUILTIN)
            .with_identifier("RunMat:graphics:AppTable")
            .build(),
    )
}

#[cfg(test)]
#[path = "app_table/tests.rs"]
mod tests;
