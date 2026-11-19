//! Select the live parent used to prepare a child of an app figure.

use super::{
    registry, FigureError, FigureKind, FigureOwner, GraphicsPropertySelection, PlotRegistry,
};
use crate::{BuiltinResult, RuntimeError};
use runmat_value::GraphicsReceiverKind;

pub(crate) struct SelectedAppFigure {
    selection: GraphicsPropertySelection,
    figure: FigureOwner,
    revision: u64,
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
        let guard = registry();
        let state = selection
            .validate(&guard)
            .map_err(|source| super::map_figure_error(builtin, source))?;
        if !matches!(
            selection.receiver().kind(),
            GraphicsReceiverKind::Figure { .. }
        ) {
            return Err(invalid_parent(builtin));
        }
        if state.figure.kind() != FigureKind::Ui {
            return Ok(None);
        }
        Ok(Some(Self {
            selection,
            figure: state.figure.snapshot(),
            revision: state.revision,
        }))
    }

    pub(crate) fn figure(&self) -> &FigureOwner {
        &self.figure
    }

    pub(crate) fn selection(&self) -> &GraphicsPropertySelection {
        &self.selection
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
                other => super::map_figure_error(builtin, other),
            })?;
        if state.revision != self.revision
            || !FigureOwner::ptr_eq(&state.figure.snapshot(), &self.figure)
        {
            return Err(parent_changed(builtin));
        }
        Ok(self.selection)
    }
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
