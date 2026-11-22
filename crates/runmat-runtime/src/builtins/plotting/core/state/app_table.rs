//! Live app-table child; the renderer retains only its bounded display frame.

use super::callbacks::{
    retain_value_in_context, retire_revoked_values_on_exit, GraphicsValueToken,
};
use super::*;
use crate::builtins::plotting::coordinate_admission::terminal;
pub(crate) use crate::builtins::plotting::coordinate_admission::CoordinateWork;
use crate::context::{
    RuntimeContext, RuntimeGraphicsPresentationService, RuntimeGraphicsScene,
    RuntimeGraphicsSceneProposal,
};
use crate::execution::RootedValue;
use runmat_plot::plots::figure::UiTablePresentation;
use runmat_value::Value;

const BUILTIN: &str = "uitable";

// The live table owns the style transaction; language registration waits for
// the complete Style property, target and renderer contract.
#[allow(dead_code)]
#[path = "app_table/styles.rs"]
pub(crate) mod styles;

pub(super) struct AppTableEntry {
    pub(super) receiver: GraphicsReceiverRef,
    pub(super) receiver_value: GraphicsValueToken,
    pub(super) data: GraphicsValueToken,
    pub(super) app_data: AppData,
    #[cfg(any(
        test,
        all(feature = "gui", not(target_arch = "wasm32")),
        all(feature = "plot-web", target_arch = "wasm32")
    ))]
    pub(super) context_menu: Option<GraphicsReceiverRef>,
    styles: Arc<[styles::AppliedStyle]>,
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
    let insertion = source.prepare_ui_table_insertion(display).map_err(error)?;
    let bytes = insertion.retained_snapshot_bytes();
    let proposal = RuntimeGraphicsSceneProposal::from_property(parent.selection(), source, bytes)?;
    {
        let _scope = runtime.enter();
        service.admit_scene_update(&proposal)?;
    }
    work.check()?;
    let candidate = source.clone_with_ui_table_projection(insertion);
    if candidate
        .retained_snapshot_bytes()
        .is_none_or(|actual| actual > bytes)
    {
        return Err(error("materialized table scene exceeds the admitted bound"));
    }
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
    retirement.arm();
    let (retained, receiver_value) = {
        let _scope = runtime.enter();
        (
            retain_value_in_context(Some(runtime), data, BUILTIN)?,
            retain_value_in_context(Some(runtime), root.value().clone(), BUILTIN)?,
        )
    };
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
                receiver_value,
                data: retained,
                app_data: AppData::default(),
                #[cfg(any(
                    test,
                    all(feature = "gui", not(target_arch = "wasm32")),
                    all(feature = "plot-web", target_arch = "wasm32")
                ))]
                context_menu: None,
                styles: Arc::default(),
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
    present(runtime, service.as_ref(), &entry, &parent_receiver).await?;
    work.check()?;
    if !graphics_receiver_valid(&receiver) {
        return Err(error("app table retired during presentation"));
    }
    let _ = publication.child.take();
    notify_current(&entry, &parent_receiver);
    Ok(root)
}

const DELETE: &str = "delete";

/// Refuse generic flag-only deletion of an actual table receiver. The exact
/// lease, session-owned Data and original Figure must all still agree.
pub(crate) async fn try_delete(
    runtime: Option<&RuntimeContext>,
    value: &Value,
) -> BuiltinResult<bool> {
    let Value::HandleObject(handle) = value else {
        return Ok(false);
    };
    if handle.class_name != runmat_types::standard::UI_TABLE {
        return Ok(false);
    }
    let actual = runmat_gc::gc_with_value(&handle.target, |object| {
        matches!(object, Value::Object(object) if object.graphics_receiver().is_some_and(|receiver|
            matches!(receiver.kind(), GraphicsReceiverKind::UiTable { .. })))
    })
    .ok();
    // A project class with the same display name retains regular dispatch.
    if actual == Some(false) {
        return Ok(false);
    }
    let retired = || deletion_error("app table handle is retired");
    let selection = crate::builtins::plotting::properties::select_graphics_property(value, DELETE)?
        .ok_or_else(retired)?;
    let GraphicsReceiverKind::UiTable { id, .. } = selection.receiver().kind() else {
        return Err(retired());
    };
    let runtime =
        runtime.ok_or_else(|| deletion_error("app table deletion needs its selected runtime"))?;
    let work = CoordinateWork::admit(Some(runtime), DELETE)?;
    let service = runtime
        .service_ports()
        .require_graphics_presentation(DELETE)
        .map_err(crate::context::RuntimeCapabilityError::into_runtime_error)?
        .clone();
    let owner = selection.figure_handle();
    let (source, revision) = {
        let guard = registry();
        let state = selection
            .validate(&guard)
            .map_err(|source| map_figure_error(DELETE, source))?;
        if !state
            .ui_table_receivers
            .get(&id)
            .is_some_and(|entry| entry.data.is_visible_to(Some(runtime)))
        {
            return Err(deletion_error("app table data belongs to another runtime"));
        }
        (state.figure.snapshot(), state.revision)
    };
    let budget = source
        .retained_snapshot_bytes()
        .ok_or_else(|| deletion_error("removal scene retention overflowed"))?;
    let proposal = RuntimeGraphicsSceneProposal::from_property(&selection, &source, budget)?;
    {
        let _scope = runtime.enter();
        service.admit_scene_update(&proposal)?;
    }
    work.check()?;
    let mut candidate = source.as_ref().clone();
    if !candidate.remove_ui_table(id)
        || candidate
            .retained_snapshot_bytes()
            .is_none_or(|bytes| bytes > budget)
    {
        return Err(deletion_error(
            "app table removal does not fit the admitted scene",
        ));
    }
    let mut retirement = retire_revoked_values_on_exit(Some(runtime));
    let (removed, entry) = {
        let mut guard = registry();
        let state = selection
            .validate(&guard)
            .map_err(|source| map_figure_error(DELETE, source))?;
        if state.revision != revision || !FigureOwner::ptr_eq(&source, &state.figure.snapshot()) {
            return Err(deletion_error("app figure changed during table removal"));
        }
        let state = get_state_mut(&mut guard, owner);
        state.figure = candidate.into();
        let removed = state.ui_table_receivers.remove(&id);
        state.revision = state.revision.wrapping_add(1);
        (
            removed,
            FigureSnapshotEntry {
                handle: owner,
                revision: state.revision,
                scene_lease: state.scene_lease.clone(),
                figure: state.figure.snapshot(),
            },
        )
    };
    retirement.arm();
    drop(removed);
    drop(retirement);
    drop(source);
    let mut repaint = CommittedTableRepaint {
        runtime,
        entry,
        parent: selection.figure_receiver().clone(),
        acknowledged: false,
        builtin: DELETE,
    };
    present(runtime, service.as_ref(), &repaint.entry, &repaint.parent).await?;
    repaint.acknowledged = true;
    Ok(true)
}

/// Repaint the authoritative committed table scene after a failed or cancelled
/// presentation. Return success only after the selected renderer's receipt.
struct CommittedTableRepaint<'a> {
    runtime: &'a RuntimeContext,
    entry: FigureSnapshotEntry,
    parent: GraphicsReceiverRef,
    acknowledged: bool,
    builtin: &'static str,
}

impl Drop for CommittedTableRepaint<'_> {
    fn drop(&mut self) {
        let _scope = self.runtime.enter();
        if !self.acknowledged {
            if let Ok(service) = self
                .runtime
                .service_ports()
                .require_graphics_presentation(self.builtin)
            {
                let _ = service.stage_scene(self.parent.clone());
            }
        }
        notify_current(&self.entry, &self.parent);
    }
}

fn notify_current(entry: &FigureSnapshotEntry, parent: &GraphicsReceiverRef) {
    let still_current = {
        let guard = registry();
        guard.figures.get(&entry.handle).is_some_and(|state| {
            state.scene_lease.shares_lease(&entry.scene_lease)
                && state
                    .figure_receiver
                    .as_ref()
                    .is_some_and(|receiver| receiver.shares_lease(parent))
        })
    };
    if still_current {
        notify_event(FigureEventView {
            handle: entry.handle,
            kind: FigureEventKind::Updated,
            revision: Some(entry.revision),
            figure: Some(entry.figure.as_ref()),
            receiver: Some(parent),
            scene: Some(&entry.scene_lease),
        });
    }
}

async fn present(
    runtime: &RuntimeContext,
    service: &dyn RuntimeGraphicsPresentationService,
    entry: &FigureSnapshotEntry,
    parent: &GraphicsReceiverRef,
) -> BuiltinResult<()> {
    let scene = RuntimeGraphicsScene {
        receiver: parent.clone(),
        snapshot: entry.clone(),
    };
    let mut presentation = std::pin::pin!(crate::context::complete_selected_graphics(
        runtime, service, scene
    ));
    std::future::poll_fn(|cx| {
        let _scope = runtime.enter();
        core::future::Future::poll(presentation.as_mut(), cx)
    })
    .await
}

fn deletion_error(detail: &'static str) -> RuntimeError {
    terminal(
        crate::build_runtime_error(format!("{DELETE}: {detail}"))
            .with_builtin(DELETE)
            .with_identifier("RunMat:graphics:AppTableDelete")
            .build(),
    )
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
