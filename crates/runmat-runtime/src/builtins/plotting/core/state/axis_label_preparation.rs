//! Prepare a complete label proposal against one selected scene and allocation owner.

use super::property_mutation::{PropertyLocation, PropertyMutationTarget};
use super::{registry, FigureError, GraphicsPropertySelection, PlotRegistry};
use crate::context::host_allocation::{
    host_allocation_runtime_error, CapturedHostAllocation, HostAllocationError, HostAllocationPlan,
    HostAllocationPolicy, HostAllocationReceipt,
};
use crate::context::RuntimeContext;
use crate::{BuiltinResult, RuntimeError};
use runmat_plot::core::plot_utils::{
    MajorTicks, PreparedTickLabels, TickLabelFormatter, TickLabelSequenceLimits,
};
use runmat_plot::plots::figure::{AxisTickDimension, AxisTickLabels, AxisTickValues};
use runmat_value::{
    ExactHostAllocationPermit, GraphicsReceiverKind, GraphicsReceiverRef, GraphicsSceneLease,
};

/// Preflight does not mutate the Figure. Manual proposals can be consumed
/// by their exact scene transaction; automatic publication remains gated.
#[doc(hidden)]
pub struct PreparedAxesTickLabelProjection {
    selected: SelectedAxes,
    axis: AxisTickDimension,
    edit: PreparedLabelEdit,
}

enum PreparedLabelEdit {
    Manual {
        labels: AxisTickLabels,
        successor: GraphicsSceneLease,
    },
    Automatic {
        labels: PreparedTickLabels,
        format: Option<String>,
    },
}

#[derive(Clone, Copy)]
enum ManualFigureEdit {
    Exclusive,
    UnboundedForeground,
}

impl PreparedAxesTickLabelProjection {
    /// Preview only. Publication requires validating the predecessor in the
    /// actual scene transaction.
    pub fn labels(&self) -> &[String] {
        match &self.edit {
            PreparedLabelEdit::Manual { labels, .. } => labels,
            PreparedLabelEdit::Automatic { labels, .. } => labels.labels(),
        }
    }

    pub fn axis(&self) -> AxisTickDimension {
        self.axis
    }

    pub fn automatic_format(&self) -> Option<Option<&str>> {
        match &self.edit {
            PreparedLabelEdit::Manual { .. } => None,
            PreparedLabelEdit::Automatic { format, .. } => Some(format.as_deref()),
        }
    }

    /// Assert that the originally selected Runtime and source scene are both
    /// still current. No format, allocation or placement callback runs while
    /// holding the scene lock.
    pub fn ensure_current(&self, runtime: &RuntimeContext) -> BuiltinResult<()> {
        self.selected.check(runtime)?;
        let checked = {
            let reg = registry();
            self.labels_for_scene_locked(runtime, &reg).map(|_| ())
        };
        checked.map_err(|error| error.runtime_error(runtime))
    }

    /// The scene mutation can borrow the complete result only while this
    /// receipt still names its exact predecessor.
    pub(super) fn labels_for_scene_locked<'a>(
        &'a self,
        runtime: &RuntimeContext,
        reg: &'a PlotRegistry,
    ) -> Result<&'a [String], TickLabelSceneCheck> {
        self.selected
            .allocation
            .check_local_commit(runtime)
            .map_err(TickLabelSceneCheck::Allocation)?;
        self.selected
            .validate_locked(runtime, reg)
            .map_err(TickLabelSceneCheck::Scene)?;
        Ok(self.labels())
    }

    /// Replace exactly one manual Axes label sequence. Positions must
    /// already be manual, and the sequence must already include any blank
    /// per-tick padding. A failed precommit check leaves the scene untouched.
    #[doc(hidden)]
    pub fn commit_manual(self, runtime: &RuntimeContext) -> BuiltinResult<()> {
        let property = PropertyMutationTarget::selected(self.selected.selection.clone())
            .with_runtime(Some(runtime));
        self.commit_manual_for_property(runtime, &property, ManualFigureEdit::Exclusive)
    }

    fn commit_manual_for_property(
        self,
        runtime: &RuntimeContext,
        property: &PropertyMutationTarget,
        figure_edit: ManualFigureEdit,
    ) -> BuiltinResult<()> {
        self.selected.check(runtime)?;
        let Self {
            selected,
            axis,
            edit,
        } = self;
        let PreparedLabelEdit::Manual { labels, successor } = edit else {
            return Err(unavailable("automatic label publication is not admitted"));
        };
        let handle = selected.selection.figure_handle();
        // Keep rejected packets and displaced backings outside the guard.
        let mut proposed = Some((labels, successor));
        let publication = (|| {
            use TickLabelSceneCheck::{Allocation, Scene, SharedFigure};
            let mut reg = property
                .registry(PropertyLocation::Axes(handle, selected.index))
                .map_err(Scene)?;
            selected
                .allocation
                .check_local_commit(runtime)
                .map_err(Allocation)?;
            selected.validate_locked(runtime, &reg).map_err(Scene)?;
            if (selected.allocation.is_managed()
                || matches!(figure_edit, ManualFigureEdit::Exclusive))
                && reg
                    .figures
                    .get_mut(&handle)
                    .expect("validated Figure")
                    .figure
                    .get_unique_mut()
                    .is_none()
            {
                return Err(SharedFigure);
            }
            let (labels, successor) = proposed.take().expect("one prepared replacement");
            let state =
                super::scene_mutation::install_prepared_successor(&mut reg, handle, successor);
            let retired = state
                .figure
                .replace_live_axis_tick_labels(selected.index, axis, labels)
                .expect("validated live Axes");
            state.revision = state.revision.wrapping_add(1);
            Ok((state.figure.snapshot(), retired))
        })();
        drop(proposed);
        let (published, retired) = publication.map_err(|error| error.runtime_error(runtime))?;
        drop(retired);
        // Publication is already committed. As with other property writers,
        // notification does not own the label backing or retry the write.
        property
            .notify(handle, &published, super::FigureEventKind::Updated)
            .map_err(|error| {
                crate::build_runtime_error("tick labels committed, but scene notification failed")
                    .with_identifier("RunMat:graphics:TickLabelNotificationFailed")
                    .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
                    .with_source(error)
                    .build()
            })
    }
}

pub(super) enum TickLabelSceneCheck {
    Allocation(HostAllocationError),
    Scene(FigureError),
    SharedFigure,
}

impl TickLabelSceneCheck {
    fn runtime_error(self, runtime: &RuntimeContext) -> RuntimeError {
        match self {
            Self::Allocation(error) => resource(runtime, error),
            Self::Scene(error) => stale(error),
            Self::SharedFigure => {
                unavailable("tick label commit requires an exclusive Figure scene")
            }
        }
    }
}

struct SelectedAxes {
    allocation: CapturedHostAllocation,
    selection: GraphicsPropertySelection,
    index: usize,
}

struct TickInput {
    authored: Option<AxisTickValues>,
    automatic: Option<MajorTicks>,
}

impl TickInput {
    fn values(&self) -> &[f64] {
        self.authored
            .as_deref()
            .or_else(|| self.automatic.as_ref().map(MajorTicks::as_slice))
            .expect("prepared tick source")
    }
}

impl SelectedAxes {
    fn capture(runtime: &RuntimeContext, receiver: GraphicsReceiverRef) -> BuiltinResult<Self> {
        if runtime.execution_assignment().is_some() {
            return Err(unavailable(
                "tick labels require the owning foreground session",
            ));
        }
        let selection = GraphicsPropertySelection::capture(receiver).map_err(stale)?;
        Self::from_selection(runtime, selection)
    }

    fn from_selection(
        runtime: &RuntimeContext,
        selection: GraphicsPropertySelection,
    ) -> BuiltinResult<Self> {
        let GraphicsReceiverKind::Axes { index, .. } = selection.receiver().kind() else {
            return Err(stale(FigureError::InvalidAxesHandle));
        };
        let allocation =
            CapturedHostAllocation::capture(runtime).map_err(|error| resource(runtime, error))?;
        let selected = Self {
            allocation,
            selection,
            index,
        };
        selected.ensure_scene_current(runtime)?;
        Ok(selected)
    }

    fn manual_tick_count(
        &self,
        runtime: &RuntimeContext,
        axis: AxisTickDimension,
    ) -> BuiltinResult<Option<usize>> {
        let reg = registry();
        self.validate_locked(runtime, &reg)
            .map(|state| manual_tick_count(state, self.index, axis))
            .map_err(stale)
    }

    fn check(&self, runtime: &RuntimeContext) -> BuiltinResult<()> {
        self.allocation
            .check(runtime)
            .map_err(|error| resource(runtime, error))
    }

    // Commit adapter: pass the owning registry transaction to this verifier
    // after checking the original allocation owner outside the lock.
    fn validate_locked<'a>(
        &self,
        runtime: &RuntimeContext,
        reg: &'a PlotRegistry,
    ) -> Result<&'a super::FigureState, FigureError> {
        let state = self.selection.validate(reg)?;
        if !state.axes_receivers.get(&self.index).is_some_and(|entry| {
            entry
                .value
                .as_ref()
                .is_none_or(|value| value.is_visible_to(Some(runtime)))
        }) {
            return Err(FigureError::InvalidAxesHandle);
        }
        Ok(state)
    }

    fn ensure_scene_current(&self, runtime: &RuntimeContext) -> BuiltinResult<()> {
        let (token, scene) = {
            let reg = registry();
            (
                self.allocation.check_local_commit(runtime),
                self.validate_locked(runtime, &reg).map(|_| ()),
            )
        };
        token.map_err(|error| resource(runtime, error))?;
        scene.map_err(stale)
    }

    fn automatic_ticks(
        &self,
        runtime: &RuntimeContext,
        axis: AxisTickDimension,
    ) -> BuiltinResult<TickInput> {
        let ticks = {
            let reg = registry();
            self.validate_locked(runtime, &reg).map(|state| {
                let meta = state.figure.axes_metadata(self.index)?;
                let (manual_labels, manual_ticks) = match axis {
                    AxisTickDimension::X => (&meta.x_tick_labels, &meta.x_ticks),
                    AxisTickDimension::Y => (&meta.y_tick_labels, &meta.y_ticks),
                };
                if manual_labels.is_some() {
                    // An automatic format alone cannot replace manual labels.
                    return None;
                }
                if let Some(manual) = manual_ticks {
                    return Some(TickInput {
                        authored: Some(manual.clone()),
                        automatic: None,
                    });
                }
                let automatic = state
                    .figure
                    .committed_automatic_axis_ticks(self.index, axis)
                    .copied()?;
                Some(TickInput {
                    authored: None,
                    automatic: Some(automatic),
                })
            })
        };
        ticks
            .map_err(stale)?
            .ok_or_else(|| unavailable("no proved automatic label source in the selected scene"))
    }
}

fn manual_tick_count(
    state: &super::FigureState,
    index: usize,
    axis: AxisTickDimension,
) -> Option<usize> {
    let meta = state.figure.axes_metadata(index)?;
    match axis {
        AxisTickDimension::X => meta.x_ticks.as_ref(),
        AxisTickDimension::Y => meta.y_ticks.as_ref(),
    }
    .map(|ticks| ticks.len())
}

impl RuntimeContext {
    /// Publish ordinary manual label authoring with immutable backing when
    /// the selected axis already has manual positions. Return the labels
    /// for ordinary publication when positions are automatic, the host is
    /// restricted, or the sequence exceeds the observation limits.
    pub(crate) fn try_commit_axis_tick_label_property(
        &self,
        property: &PropertyMutationTarget,
        axis: AxisTickDimension,
        mut labels: Vec<String>,
    ) -> BuiltinResult<Option<Vec<String>>> {
        let Some(selection) = property.selection().map_err(stale)? else {
            return Ok(Some(labels));
        };
        let GraphicsReceiverKind::Axes { index, .. } = selection.receiver().kind() else {
            return Ok(Some(labels));
        };
        let tick_count = {
            let reg = registry();
            let state = selection.validate(&reg).map_err(stale)?;
            manual_tick_count(state, index, axis)
        };
        let Some(tick_count) = tick_count else {
            return Ok(Some(labels));
        };
        // The ordinary parser/padding and Figure COW do not have managed
        // scratch permits. Only the unbounded foreground route adds backing.
        if self.execution_assignment().is_some()
            || !matches!(
                HostAllocationReceipt::policy(Some(self)),
                Ok(HostAllocationPolicy::Unbounded)
            )
        {
            return Ok(Some(labels));
        }
        let selected = SelectedAxes::from_selection(self, selection)?;
        if selected.allocation.is_managed() {
            return Err(resource(self, HostAllocationError::StaleAuthority));
        }
        // These are observer limits, not new property validation errors.
        // The compatibility setter still handles larger ordinary values.
        const LIMITS: TickLabelSequenceLimits = TickLabelSequenceLimits {
            max_labels: 4096,
            max_format_bytes: 0,
            max_precision: 0,
            max_label_bytes: u16::MAX,
            max_total_bytes: 256 * 1024,
        };
        if labels.len().max(tick_count) > LIMITS.max_labels {
            return Ok(Some(labels));
        }
        if labels.len() < tick_count {
            labels.resize_with(tick_count, String::new);
        }
        let labels = match PreparedTickLabels::try_adopt_manual(labels, LIMITS) {
            Ok(labels) => labels,
            Err((_, labels)) => return Ok(Some(labels)),
        };
        self.build_manual_axis_tick_label_projection(selected, axis, labels)?
            .commit_manual_for_property(self, property, ManualFigureEdit::UnboundedForeground)?;
        Ok(None)
    }

    /// Adopt an already-authored and bounded label sequence. The precharge
    /// accounts for retained capacities, with no scratch needed to move it.
    #[doc(hidden)]
    pub fn prepare_manual_axis_tick_labels(
        &self,
        receiver: GraphicsReceiverRef,
        axis: AxisTickDimension,
        labels: PreparedTickLabels,
    ) -> BuiltinResult<PreparedAxesTickLabelProjection> {
        let selected = SelectedAxes::capture(self, receiver)?;
        let ticks = selected
            .manual_tick_count(self, axis)?
            .ok_or_else(|| unavailable("manual labels require already-manual numeric ticks"))?;
        if labels.labels().len() < ticks {
            return Err(unavailable(
                "manual labels must include the canonical blank padding",
            ));
        }
        self.build_manual_axis_tick_label_projection(selected, axis, labels)
    }

    fn build_manual_axis_tick_label_projection(
        &self,
        selected: SelectedAxes,
        axis: AxisTickDimension,
        labels: PreparedTickLabels,
    ) -> BuiltinResult<PreparedAxesTickLabelProjection> {
        let bytes = AxisTickLabels::prepared_backing_bytes(&labels)
            .and_then(|bytes| bytes.checked_add(GraphicsSceneLease::candidate_bytes()))
            .and_then(|bytes| u64::try_from(bytes).ok())
            .ok_or_else(|| resource(self, HostAllocationError::Overflow))?;
        let output = HostAllocationPlan::retained_exact_output_bytes(bytes, 2)
            .and_then(|output| HostAllocationPlan::new(0, output))
            .map_err(|error| resource(self, error))?;
        let receipt = selected
            .allocation
            .admit(self, output)
            .map_err(|error| resource(self, error))?;
        let figure = selected.selection.figure_handle().as_u32();
        let construct = |permit: Option<&dyn ExactHostAllocationPermit>| {
            let labels = AxisTickLabels::from_prepared(labels, permit)?;
            let successor = GraphicsSceneLease::try_candidate_with_permit(figure, permit)?;
            Ok((labels, successor))
        };
        let (labels, successor) = if let Some(receipt) = receipt {
            receipt
                .with_output_allocation(self, |permit| construct(Some(permit)))
                .map_err(|error| resource(self, error))?
        } else {
            construct(None).map_err(|error| resource(self, HostAllocationError::Numeric(error)))?
        };
        let prepared = PreparedAxesTickLabelProjection {
            selected,
            axis,
            edit: PreparedLabelEdit::Manual { labels, successor },
        };
        prepared.ensure_current(self)?;
        Ok(prepared)
    }

    /// Format the exact prepared numeric tick sequence outside the lock.
    /// Managed formatting remains unavailable until the canonical formatter
    /// can reserve its physical intermediate scratch.
    #[doc(hidden)]
    pub fn prepare_automatic_axis_tick_labels(
        &self,
        receiver: GraphicsReceiverRef,
        axis: AxisTickDimension,
        format: Option<&str>,
        limits: TickLabelSequenceLimits,
    ) -> BuiltinResult<PreparedAxesTickLabelProjection> {
        let selected = SelectedAxes::capture(self, receiver)?;
        if selected.allocation.is_managed() {
            return Err(unavailable(
                "automatic formatting has no managed scratch owner",
            ));
        }
        let ticks = selected.automatic_ticks(self, axis)?;
        selected.check(self)?;
        let labels = TickLabelFormatter::prepare_sequence(ticks.values(), format, limits).map_err(
            |error| {
                unavailable_builder("cannot prepare the complete tick labels")
                    .with_source(error)
                    .build()
            },
        )?;
        let prepared = PreparedAxesTickLabelProjection {
            selected,
            axis,
            edit: PreparedLabelEdit::Automatic {
                labels,
                format: format.map(str::to_owned),
            },
        };
        prepared.ensure_current(self)?;
        Ok(prepared)
    }
}

fn resource(runtime: &RuntimeContext, error: HostAllocationError) -> RuntimeError {
    host_allocation_runtime_error(
        Some(runtime),
        "RunMat:waitfor:TickLabelResources",
        "could not prepare tick labels for the selected Axes",
        error,
    )
}

fn stale(error: FigureError) -> RuntimeError {
    crate::build_runtime_error("tick label preparation no longer targets the selected Axes scene")
        .with_identifier("RunMat:graphics:StaleTickLabelScene")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .with_source(error)
        .build()
}

fn unavailable(message: &'static str) -> RuntimeError {
    unavailable_builder(message).build()
}

fn unavailable_builder(message: &'static str) -> crate::runtime_error::RuntimeErrorBuilder {
    crate::build_runtime_error(message)
        .with_identifier("RunMat:waitfor:PropertyUnavailable")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
}
