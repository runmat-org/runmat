//! Bounded semantic observations and embedding controls; no language publication.
use super::{
    host_allocation::{
        CapturedHostAllocation, HostAllocationError, HostControlAllocationOwner, HostControlVec,
    },
    RuntimeContext, RuntimeContextLocalId, RuntimeContextState, RuntimeObservationClockMode,
    RuntimePhysicalClockObservation, RuntimePhysicalObservationClock,
};
use std::{rc::Weak, time::Duration};
mod control;
mod frame_epoch;
use frame_epoch::ProfilerFrameEpoch;
mod live_control;
pub use live_control::ProfilerLiveStopReceipt;
mod history_projection;
mod lines;
mod language;
mod snapshot;
mod script;
mod identity;
mod metadata;
mod known_fields;
mod known_table;
mod known_report;
mod relations;
mod html_export;
mod full_report;
pub use control::*;
use identity::DefinitionIdentity;
pub use identity::{ProfilerDefinitionSource, ProfilerDefinitionTarget};
pub use known_fields::{
    ProfilerKnownFieldAvailability, ProfilerKnownFunctionProjection,
    ProfilerKnownFunctionTableEvidence,
};
pub use known_report::ProfilerKnownReportProjection;
pub use known_table::ProfilerKnownFunctionTableProjection;
pub use language::*;
pub use lines::{
    ProfilerLineInstructionSite, ProfilerLineKind, ProfilerLineObservation,
    ProfilerStatementLineEvidence,
};
pub use metadata::{ProfilerFunctionMetadataRecipe, ProfilerNameOwnerRecipe};
pub use relations::ProfilerObservedFunctionRelations;
pub use script::{ProfilerScriptDefinition, ProfilerScriptSource, ProfilerScriptSourceEvidence};
pub use snapshot::*;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ProfilerHistoryMode {
    None,
    Sequence,
    Timestamp,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ProfilerCapacities {
    pub invocations: usize,
    pub history: usize,
    /// Zero disables line observation; positive backing bounds lines and gaps.
    pub lines: usize,
}

#[derive(Debug)]
pub enum ProfilerCollectorError {
    UnavailableClock,
    ClockSelection(crate::RuntimeError),
    Allocation(HostAllocationError),
    InvalidCapacities,
    TransitionConflict,
    NotRunning,
    Invalidated,
    InvalidParent,
    ActiveInvocations,
    CapacityExhausted,
    ObservationFailed,
    Cancelled,
    IdentityExhausted,
    InvalidSemanticSource,
    InvalidDefinitionMetadata,
    InvalidLineMetadata,
    IncompleteLine,
    ArithmeticOverflow,
    Cooperation(crate::RuntimeError),
}
impl std::fmt::Display for ProfilerCollectorError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "profiler collection failed: {self:?}")
    }
}
impl std::error::Error for ProfilerCollectorError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::ClockSelection(error) => Some(error),
            Self::Allocation(error) => Some(error),
            Self::Cooperation(error) => Some(error),
            _ => None,
        }
    }
}
fn collection_error(error: ProfilerCollectorError) -> crate::RuntimeError {
    crate::build_runtime_error(error.to_string())
        .with_identifier("RunMat:Profiler:CollectionFailed")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .with_source(error)
        .build()
}
impl From<HostAllocationError> for ProfilerCollectorError {
    fn from(error: HostAllocationError) -> Self {
        Self::Allocation(error)
    }
}

/// Neither a display name nor a wire function ID issues an invocation token.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct ProfilerInvocationId {
    session: RuntimeContextLocalId,
    generation: u64,
    ordinal: usize,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ProfilerFault {
    Abandoned,
    Capacity,
    Clock,
    Authority,
    Cancelled,
    Metadata,
    IncompleteLine,
    Arithmetic,
}

/// A selected profiler stopped retaining observations before its target ended.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ProfilerTruncatedBy {
    Invocations,
    Lines,
}

struct Invocation {
    id: ProfilerInvocationId,
    parent: Option<ProfilerInvocationId>,
    start: RuntimePhysicalClockObservation,
    elapsed: Option<Duration>,
    control_elapsed: Option<Duration>,
    active: bool,
    failed: bool,
    semantic: Option<SemanticIdentity>,
    open_line: Option<lines::OpenLine>,
    last_line: Option<u64>,
    last_pc: Option<usize>,
    line_sites: bool,
    script: bool,
    script_definition: Option<ProfilerScriptDefinition>,
}
#[derive(Clone)]
struct SemanticIdentity {
    _definition: DefinitionIdentity,
    source: Option<(
        crate::source_context::SelectedProgramSourceOwner,
        crate::source_context::RuntimeSourceRef,
    )>,
}
struct HistoryEvent {
    invocation: ProfilerInvocationId,
    exit: bool,
    timestamp: Option<RuntimePhysicalClockObservation>,
}

/// One live-collector history event. The ordinal belongs to its generation;
/// reading does not copy snapshot backing or supply executable authority.
pub struct ProfilerHistoryObservation {
    pub invocation_ordinal: usize,
    pub is_exit: bool,
    pub timestamp: Option<RuntimePhysicalClockObservation>,
}
struct Collector {
    clock: RuntimePhysicalObservationClock,
    processor_frequency_hz: Option<std::num::NonZeroU64>,
    allocation: Option<HostControlAllocationOwner>,
    invocations: HostControlVec<Invocation>,
    history: HostControlVec<HistoryEvent>,
    lines: HostControlVec<lines::LineRecord>,
    history_mode: ProfilerHistoryMode,
    history_truncated: bool,
    truncated_by: Option<ProfilerTruncatedBy>,
    running: bool,
    fault: Option<ProfilerFault>,
    frame_epoch: Option<runmat_execution::resource::ExactShared<ProfilerFrameEpoch>>,
}
impl Collector {
    fn truncate_selected(&mut self, cause: ProfilerTruncatedBy) -> bool {
        let Some(epoch) = &self.frame_epoch else {
            return false;
        };
        self.truncated_by = Some(cause);
        self.running = false;
        // Keep partial intervals explicitly incomplete. Retire their exact
        // frame epoch so normal target completion is unaffected.
        for invocation in self.invocations.iter_mut() {
            invocation.active = false;
        }
        epoch.get().retire();
        true
    }

    fn active(&self) -> usize {
        self.invocations.iter().filter(|entry| entry.active).count()
    }
    fn history(
        &mut self,
        invocation: ProfilerInvocationId,
        exit: bool,
        observation: &RuntimePhysicalClockObservation,
    ) {
        if self.history_mode == ProfilerHistoryMode::None {
            return;
        }
        let event = HistoryEvent {
            invocation,
            exit,
            timestamp: (self.history_mode == ProfilerHistoryMode::Timestamp)
                .then(|| observation.clone()),
        };
        if self.history.try_push(event).is_err() {
            self.history_truncated = true;
        }
    }
}

#[derive(Default)]
pub(crate) struct ProfilerSessionState {
    generation: u64,
    revision: u64,
    configuration: Option<(ProfilerCapacities, ProfilerHistoryMode)>,
    collector: Option<Collector>,
    snapshot_busy: bool,
    options: ProfilerOptions,
    control_budget: Option<ProfilerControlBudget>,
    native_control_defaults: bool,
}
impl std::fmt::Debug for ProfilerSessionState {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ProfilerSessionState")
            .field("generation", &self.generation)
            .field("allocated", &self.collector.is_some())
            .finish()
    }
}

/// All backing is admitted before the checked state replacement. Dropping an
/// uncommitted preparation refunds its backing without changing session state.
pub struct PreparedProfilerCollector {
    session: RuntimeContextLocalId,
    revision: u64,
    configuration: (ProfilerCapacities, ProfilerHistoryMode),
    collector: Collector,
    options: Option<ProfilerOptions>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ProfilerCollectorStatus {
    pub running: bool,
    pub fault: Option<ProfilerFault>,
    pub invocations: usize,
    pub active: usize,
    pub history: usize,
    pub history_truncated: bool,
    pub truncated_by: Option<ProfilerTruncatedBy>,
    pub completed: usize,
    /// Intervals stopped by an explicit control, without a normal body exit.
    pub control_stopped: usize,
    pub failed: usize,
    /// Frames with retained function or immutable-script definition identity.
    pub semantic: usize,
    pub source_backed: usize,
    pub parented: usize,
    pub line_records: usize,
    pub line_sites: usize,
    pub open_lines: usize,
    pub abandoned_lines: usize,
    /// Workspace script entries whose immutable definition identity is unavailable.
    pub unidentified_scripts: usize,
}

/// One VM frame owns this guard through body execution and function cleanup.
/// Records retain definition/source leases without snapshotting arguments or results.
pub struct RuntimeProfilerFrame {
    guard: Option<ProfilerInvocationGuard>,
    epoch: Option<runmat_execution::resource::ExactShared<ProfilerFrameEpoch>>,
}
impl RuntimeProfilerFrame {
    /// Retire a genuine returned or exceptional frame without replacing the
    /// originating language error if observation itself also fails.
    pub fn complete<T>(
        mut self,
        runtime: &RuntimeContext,
        result: Result<T, crate::RuntimeError>,
    ) -> Result<T, crate::RuntimeError> {
        let Some(mut guard) = self.guard.take() else {
            return result;
        };
        if let Some(epoch) = &self.epoch {
            match epoch.get().is_retired_for(guard.id, runtime) {
                Ok(true) => {
                    // This exact host-issued epoch retired the observation.
                    // User completion is not a second normal profiler exit.
                    guard.finished = true;
                    return result;
                }
                Ok(false) => {}
                Err(error) => {
                    return crate::runtime_error::complete_with_cleanup(
                        result,
                        Err(collection_error(error)),
                    )
                }
            }
        }
        let failed = result.is_err();
        let completion = guard
            .finish_with_failure(runtime, failed)
            .map(|_| ())
            .map_err(collection_error);
        crate::runtime_error::complete_with_cleanup(result, completion)
    }
}

/// Weak session ownership avoids a context/guard cycle and cannot retain the
/// collector backing after clear or session teardown. Drop never invents exit.
pub(crate) struct ProfilerInvocationGuard {
    state: Weak<RuntimeContextState>,
    id: ProfilerInvocationId,
    finished: bool,
}
impl ProfilerInvocationGuard {
    #[cfg(test)]
    pub(crate) fn id(&self) -> ProfilerInvocationId {
        self.id
    }

    #[cfg(test)]
    pub(crate) fn finish(
        self,
        runtime: &RuntimeContext,
    ) -> Result<Duration, ProfilerCollectorError> {
        self.finish_with_failure(runtime, false)
    }

    fn finish_with_failure(
        mut self,
        runtime: &RuntimeContext,
        failed: bool,
    ) -> Result<Duration, ProfilerCollectorError> {
        if self.id.session != runtime.local_identity() {
            return Err(ProfilerCollectorError::TransitionConflict);
        }
        let observation = runtime.profiler_observation(self.id.generation)?;
        let mut state = runtime.state().profiler.borrow_mut();
        if state.generation != self.id.generation {
            return Err(ProfilerCollectorError::TransitionConflict);
        }
        let collector = state
            .collector
            .as_mut()
            .ok_or(ProfilerCollectorError::NotRunning)?;
        if collector.fault.is_some() {
            return Err(ProfilerCollectorError::Invalidated);
        }
        if collector.invocations[self.id.ordinal].open_line.is_some() {
            collector.fault = Some(ProfilerFault::IncompleteLine);
            collector.running = false;
            return Err(ProfilerCollectorError::IncompleteLine);
        }
        if collector
            .invocations
            .iter()
            .any(|entry| entry.active && entry.parent == Some(self.id))
        {
            return Err(ProfilerCollectorError::ActiveInvocations);
        }
        let entry = collector
            .invocations
            .get_mut(self.id.ordinal)
            .filter(|entry| entry.id == self.id && entry.active)
            .ok_or(ProfilerCollectorError::TransitionConflict)?;
        let elapsed = match observation.checked_elapsed_since(&entry.start) {
            Ok(elapsed) => elapsed,
            Err(_) => {
                collector.fault = Some(ProfilerFault::Clock);
                collector.running = false;
                return Err(ProfilerCollectorError::ObservationFailed);
            }
        };
        entry.elapsed = Some(elapsed);
        entry.failed = failed;
        entry.active = false;
        collector.history(self.id, true, &observation);
        self.finished = true;
        Ok(elapsed)
    }
}
impl Drop for ProfilerInvocationGuard {
    fn drop(&mut self) {
        if self.finished {
            return;
        }
        let Some(owner) = self.state.upgrade() else {
            return;
        };
        let mut state = owner.profiler.borrow_mut();
        if state.generation != self.id.generation {
            return;
        }
        if let Some(collector) = &mut state.collector {
            if let Some(entry) = collector
                .invocations
                .get_mut(self.id.ordinal)
                .filter(|entry| entry.id == self.id && entry.active)
            {
                entry.active = false;
                collector.fault.get_or_insert(ProfilerFault::Abandoned);
                collector.running = false;
            }
        }
    }
}

impl RuntimeContext {
    /// Prepare bounded storage for an embedding-owned collector. This is not a
    /// MATLAB profile control and does not establish execution-route coverage.
    pub fn prepare_profiler_collector(
        &self,
        capacities: ProfilerCapacities,
        history_mode: ProfilerHistoryMode,
    ) -> Result<PreparedProfilerCollector, ProfilerCollectorError> {
        self.prepare_profiler_collector_with_capture(
            capacities,
            history_mode,
            RuntimeObservationClockMode::Performance,
            None,
        )
    }

    fn prepare_profiler_collector_with_capture(
        &self,
        capacities: ProfilerCapacities,
        history_mode: ProfilerHistoryMode,
        timer: RuntimeObservationClockMode,
        captured: Option<&CapturedHostAllocation>,
    ) -> Result<PreparedProfilerCollector, ProfilerCollectorError> {
        if self.cancellation().is_cancelled() {
            return Err(ProfilerCollectorError::Cancelled);
        }
        if capacities.invocations == 0
            || (history_mode == ProfilerHistoryMode::None && capacities.history != 0)
        {
            return Err(ProfilerCollectorError::InvalidCapacities);
        }
        let revision = self.state().profiler.borrow().revision;
        let clock = self
            .service_ports()
            .physical_observation_clock(timer)
            .map_err(ProfilerCollectorError::ClockSelection)?
            .ok_or(ProfilerCollectorError::UnavailableClock)?;
        if self.cancellation().is_cancelled() {
            return Err(ProfilerCollectorError::Cancelled);
        }
        let allocation = match captured {
            Some(captured) => {
                captured.check(self)?;
                captured.control_owner()
            }
            None => HostControlAllocationOwner::capture(self)?,
        };
        // The optional platform query is not part of finite workspace
        // admission. Sample only when preparing an unbounded collector.
        let processor_frequency_hz = if allocation.is_none() {
            clock.estimated_processor_frequency_hz()
        } else {
            None
        };
        if self.cancellation().is_cancelled() {
            return Err(ProfilerCollectorError::Cancelled);
        }
        let invocations =
            HostControlVec::with_capacity(capacities.invocations, allocation.as_ref())?;
        let history = HostControlVec::with_capacity(capacities.history, allocation.as_ref())?;
        let lines = HostControlVec::with_capacity(capacities.lines, allocation.as_ref())?;
        let frame_epoch = ProfilerFrameEpoch::prepare(self, allocation.as_ref())?;
        if let Some(owner) = &allocation {
            owner.checkpoint(self)?;
        }
        Ok(PreparedProfilerCollector {
            session: self.local_identity(),
            revision,
            configuration: (capacities, history_mode),
            options: None,
            collector: Collector {
                clock,
                processor_frequency_hz,
                allocation,
                invocations,
                history,
                lines,
                history_mode,
                history_truncated: false,
                truncated_by: None,
                running: true,
                fault: None,
                frame_epoch,
            },
        })
    }

    pub fn commit_profiler_collector(
        &self,
        prepared: PreparedProfilerCollector,
    ) -> Result<(), ProfilerCollectorError> {
        self.commit_profiler_collector_owned(prepared, false, None)
    }

    fn commit_profiler_collector_owned(
        &self,
        prepared: PreparedProfilerCollector,
        retire_active: bool,
        captured: Option<&CapturedHostAllocation>,
    ) -> Result<(), ProfilerCollectorError> {
        if self.cancellation().is_cancelled() {
            return Err(ProfilerCollectorError::Cancelled);
        }
        if prepared.session != self.local_identity() {
            return Err(ProfilerCollectorError::TransitionConflict);
        }
        if let Some(owner) = &prepared.collector.allocation {
            owner.checkpoint(self)?;
        }
        let clock = self
            .service_ports()
            .physical_observation_clock(prepared.collector.clock.mode())
            .map_err(ProfilerCollectorError::ClockSelection)?
            .ok_or(ProfilerCollectorError::UnavailableClock)?;
        if clock.domain() != prepared.collector.clock.domain() {
            return Err(ProfilerCollectorError::TransitionConflict);
        }
        // Prove clock availability before replacing any previous statistics.
        clock
            .observe()
            .ok_or(ProfilerCollectorError::ObservationFailed)?;
        self.profiler_control_authority(prepared.collector.allocation.as_ref())?;
        if let Some(captured) = captured {
            captured.check(self)?;
        }
        let retired = {
            let mut state = self.state().profiler.borrow_mut();
            if prepared.revision != state.revision || state.snapshot_busy {
                return Err(ProfilerCollectorError::TransitionConflict);
            }
            if state
                .collector
                .as_ref()
                .is_some_and(|collector| collector.active() != 0)
                && !(retire_active
                    && prepared.collector.frame_epoch.is_some()
                    && state
                        .collector
                        .as_ref()
                        .is_some_and(|collector| collector.frame_epoch.is_some()))
            {
                return Err(ProfilerCollectorError::ActiveInvocations);
            }
            let generation = state
                .generation
                .checked_add(1)
                .ok_or(ProfilerCollectorError::IdentityExhausted)?;
            let revision = state
                .revision
                .checked_add(1)
                .ok_or(ProfilerCollectorError::IdentityExhausted)?;
            state.generation = generation;
            state.revision = revision;
            state.configuration = Some(prepared.configuration);
            if let Some(options) = prepared.options {
                state.options = options;
            } else {
                state.options.history = prepared.configuration.1;
                if prepared.configuration.1 != ProfilerHistoryMode::None {
                    state.options.history_size = prepared.configuration.0.history;
                }
            }
            if let Some(epoch) = &prepared.collector.frame_epoch {
                epoch.get().issue(generation);
            }
            if let Some(epoch) = state
                .collector
                .as_ref()
                .and_then(|collector| collector.frame_epoch.as_ref())
            {
                epoch.get().retire();
            }
            state.collector.replace(prepared.collector)
        };
        drop(retired);
        Ok(())
    }

    pub fn clear_profiler_collector(&self) -> Result<(), ProfilerCollectorError> {
        let retired = {
            let mut state = self.state().profiler.borrow_mut();
            let generation = state
                .generation
                .checked_add(1)
                .ok_or(ProfilerCollectorError::IdentityExhausted)?;
            let revision = state
                .revision
                .checked_add(1)
                .ok_or(ProfilerCollectorError::IdentityExhausted)?;
            state.generation = generation;
            state.revision = revision;
            state.snapshot_busy = false;
            if let Some(epoch) = state
                .collector
                .as_ref()
                .and_then(|collector| collector.frame_epoch.as_ref())
            {
                epoch.get().retire();
            }
            state.collector.take()
        };
        drop(retired);
        Ok(())
    }

    pub(crate) fn set_profiler_running(&self, running: bool) -> Result<(), ProfilerCollectorError> {
        self.set_profiler_running_with_capture(running, None)
    }

    fn set_profiler_running_with_capture(
        &self,
        running: bool,
        captured: Option<&CapturedHostAllocation>,
    ) -> Result<(), ProfilerCollectorError> {
        let (generation, revision, allocation, rotate_epoch) = {
            let state = self.state().profiler.borrow();
            if state.snapshot_busy {
                return Err(ProfilerCollectorError::TransitionConflict);
            }
            let collector = state
                .collector
                .as_ref()
                .ok_or(ProfilerCollectorError::NotRunning)?;
            if running && collector.truncated_by.is_some() {
                return Err(ProfilerCollectorError::CapacityExhausted);
            }
            (
                state.generation,
                state.revision,
                collector.allocation.clone(),
                running
                    && collector
                        .frame_epoch
                        .as_ref()
                        .is_some_and(|epoch| epoch.get().is_retired()),
            )
        };
        if running || captured.is_some() {
            self.sample_profiler_observation(generation)?;
        } else {
            self.profiler_observation(generation)?;
        }
        let epoch = if rotate_epoch {
            // Resuming a retired selected epoch adds exact storage. An old
            // unbounded collector cannot authorize that storage in a newly
            // finite invocation, or conversely adopt a different policy.
            if HostControlAllocationOwner::capture(self)?.is_some() != allocation.is_some() {
                return Err(HostAllocationError::StaleAuthority.into());
            }
            ProfilerFrameEpoch::prepare(self, allocation.as_ref())?
        } else {
            None
        };
        self.profiler_control_authority(allocation.as_ref())?;
        if let Some(captured) = captured {
            captured.check(self)?;
        }
        let mut state = self.state().profiler.borrow_mut();
        if state.generation != generation || state.revision != revision || state.snapshot_busy {
            return Err(ProfilerCollectorError::TransitionConflict);
        }
        let revision = state
            .revision
            .checked_add(1)
            .ok_or(ProfilerCollectorError::IdentityExhausted)?;
        let collector = state
            .collector
            .as_mut()
            .ok_or(ProfilerCollectorError::NotRunning)?;
        if collector.active() != 0 {
            return Err(ProfilerCollectorError::ActiveInvocations);
        }
        if collector.fault.is_some() {
            return Err(ProfilerCollectorError::Invalidated);
        }
        let retired = epoch.and_then(|epoch| {
            epoch.get().issue(generation);
            collector.frame_epoch.replace(epoch)
        });
        collector.running = running;
        state.revision = revision;
        drop(state);
        drop(retired);
        Ok(())
    }

    /// Stop an embedding-owned collection at an idle frame boundary, keeping its data.
    pub fn pause_profiler_collector(&self) -> Result<(), ProfilerCollectorError> {
        self.set_profiler_running(false)
    }

    /// Re-enable the same embedding-owned collection without clearing its data.
    pub fn resume_profiler_collector(&self) -> Result<(), ProfilerCollectorError> {
        self.set_profiler_running(true)
    }

    pub(crate) fn begin_profiler_invocation(
        &self,
        parent: Option<ProfilerInvocationId>,
    ) -> Result<ProfilerInvocationGuard, ProfilerCollectorError> {
        let generation = {
            let state = self.state().profiler.borrow();
            let collector = state
                .collector
                .as_ref()
                .ok_or(ProfilerCollectorError::NotRunning)?;
            if !collector.running {
                return Err(ProfilerCollectorError::NotRunning);
            }
            if state.snapshot_busy {
                return Err(ProfilerCollectorError::TransitionConflict);
            }
            state.generation
        };
        let start = self.profiler_observation(generation)?;
        let mut state = self.state().profiler.borrow_mut();
        if state.generation != generation {
            return Err(ProfilerCollectorError::TransitionConflict);
        }
        let collector = state
            .collector
            .as_mut()
            .ok_or(ProfilerCollectorError::NotRunning)?;
        if collector.fault.is_some() {
            return Err(ProfilerCollectorError::Invalidated);
        }
        if !collector.running {
            return Err(ProfilerCollectorError::NotRunning);
        }
        if let Some(parent) = parent {
            if parent.session != self.local_identity()
                || parent.generation != generation
                || !collector
                    .invocations
                    .get(parent.ordinal)
                    .is_some_and(|entry| entry.id == parent && entry.active)
            {
                return Err(ProfilerCollectorError::InvalidParent);
            }
        }
        let id = ProfilerInvocationId {
            session: self.local_identity(),
            generation,
            ordinal: collector.invocations.len(),
        };
        if collector
            .invocations
            .try_push(Invocation {
                id,
                parent,
                start: start.clone(),
                elapsed: None,
                control_elapsed: None,
                active: true,
                failed: false,
                semantic: None,
                open_line: None,
                last_line: None,
                last_pc: None,
                line_sites: false,
                script: false,
                script_definition: None,
            })
            .is_err()
        {
            if !collector.truncate_selected(ProfilerTruncatedBy::Invocations) {
                collector.fault = Some(ProfilerFault::Capacity);
                collector.running = false;
            }
            return Err(ProfilerCollectorError::CapacityExhausted);
        }
        collector.history(id, false, &start);
        Ok(ProfilerInvocationGuard {
            state: std::rc::Rc::downgrade(self.state()),
            id,
            finished: false,
        })
    }

    /// Rust lifecycle diagnostics, not the MATLAB profile('info') schema.
    pub fn profiler_collector_status(&self) -> Option<ProfilerCollectorStatus> {
        let state = self.state().profiler.borrow();
        state
            .collector
            .as_ref()
            .map(|collector| ProfilerCollectorStatus {
                running: collector.running,
                fault: collector.fault,
                invocations: collector.invocations.len(),
                active: collector.active(),
                history: collector.history.len(),
                history_truncated: collector.history_truncated,
                truncated_by: collector.truncated_by,
                completed: collector
                    .invocations
                    .iter()
                    .filter(|entry| entry.elapsed.is_some())
                    .count(),
                control_stopped: collector
                    .invocations
                    .iter()
                    .filter(|entry| entry.control_elapsed.is_some())
                    .count(),
                failed: collector
                    .invocations
                    .iter()
                    .filter(|entry| entry.failed)
                    .count(),
                semantic: collector
                    .invocations
                    .iter()
                    .filter(|entry| entry.semantic.is_some())
                    .count(),
                source_backed: collector
                    .invocations
                    .iter()
                    .filter(|entry| {
                        entry
                            .semantic
                            .as_ref()
                            .is_some_and(|identity| identity.source_facts().is_some())
                            || entry
                                .script_definition
                                .as_ref()
                                .is_some_and(|definition| definition.source_ref().is_some())
                    })
                    .count(),
                parented: collector
                    .invocations
                    .iter()
                    .filter(|entry| entry.parent.is_some())
                    .count(),
                line_records: collector.lines.len(),
                line_sites: collector
                    .invocations
                    .iter()
                    .filter(|entry| entry.line_sites)
                    .count(),
                open_lines: collector
                    .invocations
                    .iter()
                    .filter(|entry| entry.active && entry.open_line.is_some())
                    .count(),
                abandoned_lines: collector
                    .invocations
                    .iter()
                    .filter(|entry| !entry.active && entry.open_line.is_some())
                    .count(),
                unidentified_scripts: collector
                    .invocations
                    .iter()
                    .filter(|entry| entry.script && entry.script_definition.is_none())
                    .count(),
            })
    }

    /// Read one existing event without sampling another clock or growing storage.
    pub fn profiler_history_observation(&self, index: usize) -> Option<ProfilerHistoryObservation> {
        let state = self.state().profiler.borrow();
        let event = state.collector.as_ref()?.history.get(index)?;
        Some(ProfilerHistoryObservation {
            invocation_ordinal: event.invocation.ordinal,
            is_exit: event.exit,
            timestamp: event.timestamp.clone(),
        })
    }

    /// A real script lifetime without a fabricated function definition/name.
    /// The VM owns entry and completion; scripts have no FunctionTable index
    /// until the immutable compiler-product owner supplies a stable identity.
    pub fn enter_unidentified_profiler_script(
        self,
    ) -> Result<(Self, RuntimeProfilerFrame), crate::RuntimeError> {
        let (runtime, frame) = self.enter_unidentified_profiler_frame()?;
        if let Some(guard) = &frame.guard {
            runtime
                .state()
                .profiler
                .borrow_mut()
                .collector
                .as_mut()
                .unwrap()
                .invocations[guard.id.ordinal]
                .script = true;
        }
        Ok((runtime, frame))
    }

    /// A directly executed body without a canonical retained definition receipt.
    /// Mutable active-function metadata and display strings issue no identity.
    pub fn enter_unidentified_profiler_frame(
        mut self,
    ) -> Result<(Self, RuntimeProfilerFrame), crate::RuntimeError> {
        let Some(guard) = self.admit_profiler_frame()? else {
            return Ok(self.unobserved_profiler_frame());
        };
        self.fields_mut().profiler_parent = Some(guard.id);
        let frame = self.own_profiler_frame(guard);
        Ok((self, frame))
    }

    /// Stopped or invalidated collectors issue no new frame observations.
    /// Their fault remains available to the embedding; no healthy snapshot is implied.
    pub fn profiler_observes_semantic_frames(&self) -> bool {
        self.state()
            .profiler
            .borrow()
            .collector
            .as_ref()
            .is_some_and(|collector| collector.running)
    }

    /// Refuse another observation before acquiring definition/source metadata
    /// when the selected collector has no invocation slot. Check the original
    /// clock and resource authority before changing the collector's state.
    pub fn profiler_may_enter_frame(&self) -> Result<bool, crate::RuntimeError> {
        let generation = {
            let state = self.state().profiler.borrow();
            let Some(collector) = &state.collector else {
                return Ok(false);
            };
            if !collector.running {
                return Ok(false);
            }
            if collector.frame_epoch.is_none()
                || collector.invocations.len() < collector.invocations.capacity()
            {
                return Ok(true);
            }
            state.generation
        };
        let _sample = self
            .profiler_observation(generation)
            .map_err(collection_error)?;
        let mut state = self.state().profiler.borrow_mut();
        if state.generation != generation || state.snapshot_busy {
            return Err(collection_error(ProfilerCollectorError::TransitionConflict));
        }
        let collector = state
            .collector
            .as_mut()
            .ok_or_else(|| collection_error(ProfilerCollectorError::NotRunning))?;
        if !collector.running
            || collector.fault.is_some()
            || !collector.truncate_selected(ProfilerTruncatedBy::Invocations)
        {
            return Err(collection_error(ProfilerCollectorError::TransitionConflict));
        }
        Ok(false)
    }

    /// The VM supplies the exact immutable body it is about to enter. These
    /// leases retain observation provenance; they grant no callable authority.
    /// Missing legacy source metadata stays absent rather than using a name.
    pub fn enter_semantic_profiler_frame(
        mut self,
        definition: runmat_value::FunctionDefinitionLease,
        source: Option<(
            crate::source_context::SelectedProgramSourceOwner,
            crate::source_context::RuntimeSourceRef,
        )>,
    ) -> Result<(Self, RuntimeProfilerFrame), crate::RuntimeError> {
        if let Some((owner, source)) = &source {
            if !owner.is_issued_in(&self) || !owner.owns_source(*source) {
                return Err(collection_error(
                    ProfilerCollectorError::InvalidSemanticSource,
                ));
            }
        }
        let Some(guard) = self.admit_profiler_frame()? else {
            return Ok(self.unobserved_profiler_frame());
        };
        {
            let mut state = self.state().profiler.borrow_mut();
            let collector = state
                .collector
                .as_mut()
                .expect("issued invocation has collector");
            collector.invocations[guard.id.ordinal].semantic = Some(SemanticIdentity {
                _definition: DefinitionIdentity::Function(definition),
                source,
            });
        }
        self.fields_mut().profiler_parent = Some(guard.id);
        let frame = self.own_profiler_frame(guard);
        Ok((self, frame))
    }

    fn own_profiler_frame(&self, guard: ProfilerInvocationGuard) -> RuntimeProfilerFrame {
        let epoch = self
            .state()
            .profiler
            .borrow()
            .collector
            .as_ref()
            .and_then(|collector| collector.frame_epoch.clone());
        RuntimeProfilerFrame {
            guard: Some(guard),
            epoch,
        }
    }

    fn admit_profiler_frame(&self) -> Result<Option<ProfilerInvocationGuard>, crate::RuntimeError> {
        match self.begin_profiler_invocation(self.profiler_parent_for_new_frame()) {
            Ok(guard) => Ok(Some(guard)),
            Err(ProfilerCollectorError::CapacityExhausted | ProfilerCollectorError::NotRunning)
                if self
                    .state()
                    .profiler
                    .borrow()
                    .collector
                    .as_ref()
                    .is_some_and(|collector| collector.truncated_by.is_some()) =>
            {
                Ok(None)
            }
            Err(error) => Err(collection_error(error)),
        }
    }

    fn unobserved_profiler_frame(self) -> (Self, RuntimeProfilerFrame) {
        (
            self.without_profiler_parent(),
            RuntimeProfilerFrame {
                guard: None,
                epoch: None,
            },
        )
    }

    fn profiler_parent_for_new_frame(&self) -> Option<ProfilerInvocationId> {
        let parent = self.profiler_parent?;
        let state = self.state().profiler.borrow();
        if state.control_budget.is_some() && parent.session == self.local_identity() {
            if parent.generation < state.generation {
                return None;
            }
            if state
                .collector
                .as_ref()
                .and_then(|collector| collector.invocations.get(parent.ordinal))
                .is_some_and(|entry| entry.id == parent && entry.control_elapsed.is_some())
            {
                return None;
            }
        }
        Some(parent)
    }

    pub(super) fn without_profiler_parent(mut self) -> Self {
        self.fields_mut().profiler_parent = None;
        self
    }

    /// The last admitted configuration, which persists after clearing data.
    pub fn profiler_configuration(&self) -> Option<(ProfilerCapacities, ProfilerHistoryMode)> {
        self.state().profiler.borrow().configuration
    }

    /// Control preparation must not invalidate the established observations
    /// when the proposed transition cannot obtain its original clock/grant.
    fn sample_profiler_observation(
        &self,
        generation: u64,
    ) -> Result<RuntimePhysicalClockObservation, ProfilerCollectorError> {
        let (clock, allocation) = {
            let state = self.state().profiler.borrow();
            if state.generation != generation {
                return Err(ProfilerCollectorError::TransitionConflict);
            }
            let collector = state
                .collector
                .as_ref()
                .ok_or(ProfilerCollectorError::NotRunning)?;
            (collector.clock.clone(), collector.allocation.clone())
        };
        self.profiler_control_authority(allocation.as_ref())?;
        let selected = self
            .service_ports()
            .physical_observation_clock(clock.mode())
            .map_err(ProfilerCollectorError::ClockSelection)?
            .ok_or(ProfilerCollectorError::UnavailableClock)?;
        if selected.domain() != clock.domain() {
            return Err(ProfilerCollectorError::TransitionConflict);
        }
        let observation = clock
            .observe()
            .ok_or(ProfilerCollectorError::ObservationFailed)?;
        self.profiler_control_authority(allocation.as_ref())?;
        Ok(observation)
    }

    fn profiler_control_authority(
        &self,
        original: Option<&HostControlAllocationOwner>,
    ) -> Result<(), ProfilerCollectorError> {
        if self.cancellation().is_cancelled() {
            return Err(ProfilerCollectorError::Cancelled);
        }
        if HostControlAllocationOwner::capture(self)?.is_some() != original.is_some() {
            return Err(HostAllocationError::StaleAuthority.into());
        }
        if let Some(owner) = original {
            owner.checkpoint(self)?;
            owner.check_current()?;
        }
        // Selection/checkpoint service callbacks may cancel even an unbounded
        // invocation. There is no service callback after this publication fence.
        if self.cancellation().is_cancelled() {
            return Err(ProfilerCollectorError::Cancelled);
        }
        Ok(())
    }

    fn profiler_observation(
        &self,
        generation: u64,
    ) -> Result<RuntimePhysicalClockObservation, ProfilerCollectorError> {
        let result = self.sample_profiler_observation(generation);
        if result.is_err() {
            let mut state = self.state().profiler.borrow_mut();
            if state.generation == generation {
                if let Some(collector) = &mut state.collector {
                    collector.fault.get_or_insert(
                        if matches!(&result, Err(ProfilerCollectorError::Cancelled)) {
                            ProfilerFault::Cancelled
                        } else if matches!(&result, Err(ProfilerCollectorError::ObservationFailed))
                        {
                            ProfilerFault::Clock
                        } else {
                            ProfilerFault::Authority
                        },
                    );
                    collector.running = false;
                }
            }
        }
        result
    }
}

#[cfg(test)]
mod tests;
