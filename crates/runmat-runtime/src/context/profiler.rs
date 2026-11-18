//! Private bounded invocation lifecycle; no language controls or VM producer.
use super::{
    host_allocation::{HostAllocationError, HostControlAllocationOwner, HostControlVec},
    RuntimeContext, RuntimeContextLocalId, RuntimeContextState, RuntimeObservationClockMode,
    RuntimePhysicalClockObservation, RuntimePhysicalObservationClock,
};
use std::{rc::Weak, time::Duration};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ProfilerHistoryMode {
    None,
    Sequence,
    Timestamp,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct ProfilerCapacities {
    pub(crate) invocations: usize,
    pub(crate) history: usize,
}

#[derive(Debug)]
pub(crate) enum ProfilerCollectorError {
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
pub(crate) enum ProfilerFault {
    Abandoned,
    Capacity,
    Clock,
    Authority,
    Cancelled,
}

struct Invocation {
    id: ProfilerInvocationId,
    parent: Option<ProfilerInvocationId>,
    start: RuntimePhysicalClockObservation,
    elapsed: Option<Duration>,
    active: bool,
}
struct HistoryEvent {
    invocation: ProfilerInvocationId,
    exit: bool,
    timestamp: Option<RuntimePhysicalClockObservation>,
}
struct Collector {
    clock: RuntimePhysicalObservationClock,
    allocation: Option<HostControlAllocationOwner>,
    invocations: HostControlVec<Invocation>,
    history: HostControlVec<HistoryEvent>,
    history_mode: ProfilerHistoryMode,
    history_truncated: bool,
    running: bool,
    fault: Option<ProfilerFault>,
}
impl Collector {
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
pub(crate) struct PreparedProfilerCollector {
    session: RuntimeContextLocalId,
    revision: u64,
    configuration: (ProfilerCapacities, ProfilerHistoryMode),
    collector: Collector,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct ProfilerCollectorStatus {
    pub(crate) running: bool,
    pub(crate) fault: Option<ProfilerFault>,
    pub(crate) invocations: usize,
    pub(crate) active: usize,
    pub(crate) history: usize,
    pub(crate) history_truncated: bool,
}

/// Weak session ownership avoids a context/guard cycle and cannot retain the
/// collector backing after clear or session teardown. Drop never invents exit.
pub(crate) struct ProfilerInvocationGuard {
    state: Weak<RuntimeContextState>,
    id: ProfilerInvocationId,
    finished: bool,
}
impl ProfilerInvocationGuard {
    pub(crate) fn id(&self) -> ProfilerInvocationId {
        self.id
    }

    pub(crate) fn finish(
        mut self,
        runtime: &RuntimeContext,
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
    pub(crate) fn prepare_profiler_collector(
        &self,
        capacities: ProfilerCapacities,
        history_mode: ProfilerHistoryMode,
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
            .physical_observation_clock(RuntimeObservationClockMode::Performance)
            .map_err(ProfilerCollectorError::ClockSelection)?
            .ok_or(ProfilerCollectorError::UnavailableClock)?;
        let allocation = HostControlAllocationOwner::capture(self)?;
        let invocations =
            HostControlVec::with_capacity(capacities.invocations, allocation.as_ref())?;
        let history = HostControlVec::with_capacity(capacities.history, allocation.as_ref())?;
        if let Some(owner) = &allocation {
            owner.checkpoint(self)?;
        }
        Ok(PreparedProfilerCollector {
            session: self.local_identity(),
            revision,
            configuration: (capacities, history_mode),
            collector: Collector {
                clock,
                allocation,
                invocations,
                history,
                history_mode,
                history_truncated: false,
                running: true,
                fault: None,
            },
        })
    }

    pub(crate) fn commit_profiler_collector(
        &self,
        prepared: PreparedProfilerCollector,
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
            .physical_observation_clock(RuntimeObservationClockMode::Performance)
            .map_err(ProfilerCollectorError::ClockSelection)?
            .ok_or(ProfilerCollectorError::UnavailableClock)?;
        if clock.domain() != prepared.collector.clock.domain() {
            return Err(ProfilerCollectorError::TransitionConflict);
        }
        // Prove clock availability before replacing any previous statistics.
        clock
            .observe()
            .ok_or(ProfilerCollectorError::ObservationFailed)?;
        let retired = {
            let mut state = self.state().profiler.borrow_mut();
            if prepared.revision != state.revision {
                return Err(ProfilerCollectorError::TransitionConflict);
            }
            if state
                .collector
                .as_ref()
                .is_some_and(|collector| collector.active() != 0)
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
            state.collector.replace(prepared.collector)
        };
        drop(retired);
        Ok(())
    }

    pub(crate) fn clear_profiler_collector(&self) -> Result<(), ProfilerCollectorError> {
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
            state.collector.take()
        };
        drop(retired);
        Ok(())
    }

    pub(crate) fn set_profiler_running(&self, running: bool) -> Result<(), ProfilerCollectorError> {
        let generation = self.state().profiler.borrow().generation;
        self.profiler_observation(generation)?;
        let mut state = self.state().profiler.borrow_mut();
        if state.generation != generation {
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
        collector.running = running;
        state.revision = revision;
        Ok(())
    }

    pub(crate) fn begin_profiler_invocation(
        &self,
        parent: Option<ProfilerInvocationId>,
    ) -> Result<ProfilerInvocationGuard, ProfilerCollectorError> {
        let generation = self.state().profiler.borrow().generation;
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
                active: true,
            })
            .is_err()
        {
            collector.fault = Some(ProfilerFault::Capacity);
            collector.running = false;
            return Err(ProfilerCollectorError::CapacityExhausted);
        }
        collector.history(id, false, &start);
        Ok(ProfilerInvocationGuard {
            state: std::rc::Rc::downgrade(self.state()),
            id,
            finished: false,
        })
    }

    pub(crate) fn profiler_collector_status(&self) -> Option<ProfilerCollectorStatus> {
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
            })
    }

    pub(crate) fn profiler_configuration(
        &self,
    ) -> Option<(ProfilerCapacities, ProfilerHistoryMode)> {
        self.state().profiler.borrow().configuration
    }

    fn profiler_observation(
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
        let result = (|| {
            if self.cancellation().is_cancelled() {
                return Err(ProfilerCollectorError::Cancelled);
            }
            if let Some(owner) = &allocation {
                owner.checkpoint(self)?;
            }
            let selected = self
                .service_ports()
                .physical_observation_clock(RuntimeObservationClockMode::Performance)
                .map_err(ProfilerCollectorError::ClockSelection)?
                .ok_or(ProfilerCollectorError::UnavailableClock)?;
            if selected.domain() != clock.domain() {
                return Err(ProfilerCollectorError::TransitionConflict);
            }
            clock
                .observe()
                .ok_or(ProfilerCollectorError::ObservationFailed)
        })();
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
