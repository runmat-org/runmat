//! Select the live parent used to prepare a child of an app figure.

use super::{
    registry, FigureError, FigureKind, FigureOwner, GraphicsPropertySelection, PlotRegistry,
};
use crate::{BuiltinResult, RuntimeError};
use runmat_plot::plots::app_control::AppControlKind;
use runmat_value::GraphicsReceiverKind;

pub(crate) struct SelectedAppFigure {
    selection: GraphicsPropertySelection,
    figure: FigureOwner,
    revision: u64,
    parent_slot: Option<u32>,
}

impl SelectedAppFigure {
    pub(crate) fn capture(
        selection: GraphicsPropertySelection,
        builtin: &'static str,
    ) -> BuiltinResult<Self> {
        Self::try_capture(selection, builtin)?.ok_or_else(|| invalid_parent(builtin))
    }

    pub(crate) fn try_capture(
        selection: GraphicsPropertySelection,
        builtin: &'static str,
    ) -> BuiltinResult<Option<Self>> {
        Self::capture_for(selection, None, builtin)
    }

    /// Attach a real plot child to the exact retained GridLayout, never an
    /// inferred Figure or a coincident control slot from another runtime.
    pub(crate) fn capture_grid_child(
        selection: GraphicsPropertySelection,
        runtime: &crate::context::RuntimeContext,
        builtin: &'static str,
    ) -> BuiltinResult<Self> {
        let GraphicsReceiverKind::AppControl { slot, .. } = selection.receiver().kind() else {
            return Err(invalid_parent(builtin));
        };
        let guard = registry();
        let state = selection
            .validate(&guard)
            .map_err(|source| super::map_figure_error(builtin, source))?;
        #[cfg(any(test, feature = "app-ui"))]
        require_open_parent(state, builtin)?;
        if state.figure.kind() != FigureKind::Ui
            || state.figure.geometry_source().is_some()
            || !state.app_controls.get(&slot).is_some_and(|entry| {
                entry.owner == runtime.local_identity()
                    && entry.is_live_receiver(selection.receiver())
            })
            || !state
                .figure
                .app_control_frames()
                .iter()
                .any(|frame| frame.slot == slot && frame.kind == AppControlKind::GridLayout)
        {
            return Err(invalid_parent(builtin));
        }
        Ok(Self {
            selection,
            figure: state.figure.snapshot(),
            revision: state.revision,
            parent_slot: Some(slot),
        })
    }

    /// The selected control must be the same live container in the original
    /// app Figure and owned by the requesting runtime.
    #[cfg_attr(not(feature = "app-ui"), allow(dead_code))] // used by the app-ui constructors
    pub(super) fn capture_child_parent(
        selection: GraphicsPropertySelection,
        runtime: &crate::context::RuntimeContext,
        kind: AppControlKind,
        builtin: &'static str,
    ) -> BuiltinResult<Self> {
        Self::capture_child_parent_for_class(selection, runtime, kind, None, builtin)
    }

    pub(super) fn capture_child_parent_for_class(
        selection: GraphicsPropertySelection,
        runtime: &crate::context::RuntimeContext,
        kind: AppControlKind,
        class: Option<runmat_types::StaticClassIdentity>,
        builtin: &'static str,
    ) -> BuiltinResult<Self> {
        let allow_ordinary = kind.supports_ordinary_figure()
            && match kind {
                AppControlKind::TextEditField => {
                    class == Some(runmat_types::standard::UI_CONTROL)
                        || class == Some(runmat_types::standard::UI_EDIT_FIELD)
                }
                AppControlKind::NumericEditField => {
                    class == Some(runmat_types::standard::UI_NUMERIC_EDIT_FIELD)
                }
                _ => true,
            };
        Self::capture_for(
            selection,
            Some((runtime.local_identity(), kind, allow_ordinary)),
            builtin,
        )?
        .ok_or_else(|| invalid_parent(builtin))
    }

    fn capture_for(
        selection: GraphicsPropertySelection,
        child: Option<(crate::context::RuntimeContextLocalId, AppControlKind, bool)>,
        builtin: &'static str,
    ) -> BuiltinResult<Option<Self>> {
        let guard = registry();
        let state = selection
            .validate(&guard)
            .map_err(|source| super::map_figure_error(builtin, source))?;
        #[cfg(any(test, feature = "app-ui"))]
        require_open_parent(state, builtin)?;
        #[cfg(any(test, feature = "app-ui"))]
        if let Some((owner, _, _)) = child {
            if state
                .figure_value
                .as_ref()
                .is_some_and(|value| !value.belongs_to_owner(owner))
            {
                return Err(invalid_parent(builtin));
            }
        }
        let invalid = || {
            super::super::plotting_error(
                builtin,
                format!("{builtin}: Parent must be an admitted live app container"),
            )
        };
        let parent_slot = match selection.receiver().kind() {
            GraphicsReceiverKind::Figure { .. }
                if child.is_none_or(|(_, kind, _)| kind.accepts_parent(None)) =>
            {
                None
            }
            GraphicsReceiverKind::AppControl { slot, .. }
                if child.is_some_and(|(runtime, kind, _)| {
                    state
                        .app_controls
                        .get(&slot)
                        .is_some_and(|entry| entry.owner == runtime)
                        && state.figure.app_control_frames().iter().any(|parent| {
                            parent.slot == slot && kind.accepts_parent(Some(parent.kind))
                        })
                }) =>
            {
                Some(slot)
            }
            _ if child.is_none() => return Err(invalid_parent(builtin)),
            _ => return Err(invalid()),
        };
        if state.figure.kind() != FigureKind::Ui {
            let Some((runtime, _, allow_ordinary)) = child else {
                return Ok(None);
            };
            if !allow_ordinary
                || state.control_owner != Some(runtime)
                || state.figure.geometry_source().is_some()
            {
                return Err(invalid());
            }
        }
        Ok(Some(Self {
            selection,
            figure: state.figure.snapshot(),
            revision: state.revision,
            parent_slot,
        }))
    }

    pub(crate) fn figure(&self) -> &FigureOwner {
        &self.figure
    }

    pub(crate) fn selection(&self) -> &GraphicsPropertySelection {
        &self.selection
    }

    pub(crate) fn parent_slot(&self) -> Option<u32> {
        self.parent_slot
    }

    /// Revalidate the original receiver, scene lease and Figure version under
    /// the caller's commit lock. Drop the temporary immutable Figure owner
    /// before the following write, so it does not force an extra COW clone.
    pub(super) fn into_current(
        self,
        registry: &PlotRegistry,
        builtin: &'static str,
    ) -> BuiltinResult<GraphicsPropertySelection> {
        let state = self
            .selection
            .validate(registry)
            .map_err(|source| match source {
                FigureError::StalePlotSnapshot => parent_changed(builtin),
                source => super::map_figure_error(builtin, source),
            })?;
        #[cfg(any(test, feature = "app-ui"))]
        require_open_parent(state, builtin)?;
        #[cfg(any(test, feature = "app-ui"))]
        if self.parent_slot.is_some_and(|slot| {
            !super::app_control::lifecycle::admits_live_control_mutation(state, slot)
        }) {
            return Err(parent_changed(builtin));
        }
        if state.revision != self.revision
            || !FigureOwner::ptr_eq(&state.figure.snapshot(), &self.figure)
        {
            return Err(parent_changed(builtin));
        }
        Ok(self.selection)
    }
}

#[cfg(any(test, feature = "app-ui"))]
fn require_open_parent(state: &super::FigureState, builtin: &'static str) -> BuiltinResult<()> {
    if state.app_menus.is_closing() {
        return Err(super::super::plotting_error(
            builtin,
            format!("{builtin}: cannot attach children to a deleting Figure"),
        ));
    }
    Ok(())
}

fn invalid_parent(builtin: &'static str) -> RuntimeError {
    super::super::plotting_error(
        builtin,
        format!("{builtin}: Parent must be a live app figure"),
    )
}

fn parent_changed(builtin: &'static str) -> RuntimeError {
    crate::build_runtime_error(format!(
        "{builtin}: app figure changed while preparing its child"
    ))
    .with_builtin(builtin)
    .with_identifier("RunMat:graphics:AppParentChanged")
    .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
    .build()
}
