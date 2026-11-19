//! One admitted, bounded control turn closes intervals, not function bodies.
use super::*;

pub struct ProfilerLiveStopReceipt {
    pub stopped_invocations: usize,
    pub stopped_lines: usize,
    pub observation: RuntimePhysicalClockObservation,
}

struct StopInterval {
    id: ProfilerInvocationId,
    elapsed: Duration,
}

impl RuntimeContext {
    /// Stop selected live observations at one actual original-domain sample.
    /// Normal function and instruction exits remain distinct from these stops.
    /// Work is bounded by the selected collector; no callback, allocation or
    /// suspension occurs while its preflight/commit borrow is held.
    pub fn stop_selected_profiler_at_control_boundary(
        &self,
    ) -> Result<ProfilerLiveStopReceipt, ProfilerCollectorError> {
        self.stop_selected_profiler_with_capture(None)
    }

    pub(super) fn stop_selected_profiler_with_capture(
        &self,
        captured: Option<&CapturedHostAllocation>,
    ) -> Result<ProfilerLiveStopReceipt, ProfilerCollectorError> {
        if self.profiler_control_budget().is_none() {
            return Err(ProfilerCollectorError::TransitionConflict);
        }
        let (generation, revision, active, line_count, original_owner) = {
            let state = self.state().profiler.borrow();
            let collector = state
                .collector
                .as_ref()
                .ok_or(ProfilerCollectorError::NotRunning)?;
            if state.snapshot_busy || !collector.running || collector.frame_epoch.is_none() {
                return Err(ProfilerCollectorError::TransitionConflict);
            }
            if collector.fault.is_some() {
                return Err(ProfilerCollectorError::Invalidated);
            }
            (
                state.generation,
                state.revision,
                collector.active(),
                collector.lines.len(),
                collector.allocation.clone(),
            )
        };
        let owner = match captured {
            Some(captured) => captured.control_owner(),
            None => HostControlAllocationOwner::capture(self)?,
        };
        if owner.is_some() != original_owner.is_some() {
            return Err(HostAllocationError::StaleAuthority.into());
        }
        if let Some(original) = &original_owner {
            original.checkpoint(self)?;
        }
        let mut intervals = HostControlVec::with_capacity(active, owner.as_ref())?;
        let mut line_deltas = HostControlVec::with_capacity(line_count, owner.as_ref())?;
        for _ in 0..line_count {
            line_deltas
                .try_push(None)
                .map_err(|_| ProfilerCollectorError::CapacityExhausted)?;
        }
        let observation = match captured {
            Some(_) => self.sample_profiler_observation(generation),
            None => self.profiler_observation(generation),
        }?;
        if let Some(owner) = &owner {
            owner.checkpoint(self)?;
        }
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
        if !collector.running
            || collector.fault.is_some()
            || collector.active() != active
            || collector.lines.len() != line_count
        {
            return Err(ProfilerCollectorError::TransitionConflict);
        }
        for (ordinal, entry) in collector
            .invocations
            .iter()
            .enumerate()
            .filter(|(_, entry)| entry.active)
        {
            if entry.id.session != self.local_identity()
                || entry.id.generation != generation
                || entry.id.ordinal != ordinal
                || entry.elapsed.is_some()
                || entry.control_elapsed.is_some()
            {
                return Err(ProfilerCollectorError::TransitionConflict);
            }
            let elapsed = observation
                .checked_elapsed_since(&entry.start)
                .map_err(|_| ProfilerCollectorError::ObservationFailed)?;
            intervals
                .try_push(StopInterval {
                    id: entry.id,
                    elapsed,
                })
                .map_err(|_| ProfilerCollectorError::CapacityExhausted)?;
            if let Some(open) = &entry.open_line {
                lines::plan_control_stop(collector, open, &observation, &mut line_deltas)?;
            }
        }
        if self.cancellation().is_cancelled() {
            return Err(ProfilerCollectorError::Cancelled);
        }
        // These checks read existing grant state only; no host callbacks run.
        if let Some(original) = &original_owner {
            original.check_current()?;
        }
        if let Some(owner) = &owner {
            owner.check_current()?;
        }
        let stopped_lines = lines::apply_control_stops(collector, &line_deltas);
        for interval in intervals.iter() {
            let entry = &mut collector.invocations[interval.id.ordinal];
            entry.control_elapsed = Some(interval.elapsed);
            entry.active = false;
            entry.open_line = None;
        }
        collector.frame_epoch.as_ref().unwrap().get().retire();
        collector.running = false;
        state.revision = revision;
        Ok(ProfilerLiveStopReceipt {
            stopped_invocations: intervals.len(),
            stopped_lines,
            observation,
        })
    }
}
