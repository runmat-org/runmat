//! Parsed Rust control requests. Language ABI/publication remains separate.
use super::*;
use crate::context::host_allocation::CapturedHostAllocation;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ProfilerOptions {
    pub history: ProfilerHistoryMode,
    pub history_size: usize,
    pub timer: RuntimeObservationClockMode,
}
impl Default for ProfilerOptions {
    fn default() -> Self {
        Self {
            history: ProfilerHistoryMode::Timestamp,
            history_size: 5_000_000,
            timer: RuntimeObservationClockMode::Performance,
        }
    }
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ProfilerAction {
    On,
    Off,
    Clear,
    Resume,
    Info,
    Status,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ProfilerControlRequest {
    pub action: Option<ProfilerAction>,
    history: Option<ProfilerHistoryMode>,
    history_size: Option<usize>,
    timer: Option<RuntimeObservationClockMode>,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ProfilerControlParseError {
    Empty,
    UnknownToken,
    DuplicateOption,
    MissingHistorySize,
    UnsupportedHistorySize,
    UnsupportedCombination,
}
impl ProfilerControlRequest {
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) const fn current_report() -> Self {
        Self {
            action: Some(ProfilerAction::Info),
            history: None,
            history_size: None,
            timer: None,
        }
    }

    /// Exact documented tokens only. Numeric/value conversion and command-form
    /// coercion belong to the future language adapter, not this owner.
    pub fn parse(tokens: &[&str]) -> Result<Self, ProfilerControlParseError> {
        Self::parse_tokens(tokens.iter().copied())
    }
    pub(super) fn parse_tokens<'a>(
        tokens: impl Iterator<Item = &'a str>,
    ) -> Result<Self, ProfilerControlParseError> {
        use ProfilerControlParseError as E;
        let mut tokens = tokens.enumerate().peekable();
        if tokens.peek().is_none() {
            return Err(E::Empty);
        }
        let mut request = Self {
            action: None,
            history: None,
            history_size: None,
            timer: None,
        };
        while let Some((index, token)) = tokens.next() {
            let action = match token {
                "on" => Some(ProfilerAction::On),
                "off" => Some(ProfilerAction::Off),
                "clear" => Some(ProfilerAction::Clear),
                "resume" => Some(ProfilerAction::Resume),
                "info" => Some(ProfilerAction::Info),
                "status" => Some(ProfilerAction::Status),
                _ => None,
            };
            if let Some(action) = action {
                if index != 0 {
                    return Err(E::UnsupportedCombination);
                }
                request.action = Some(action);
                continue;
            }
            match token {
                "-nohistory" | "-history" | "-timestamp" => {
                    if request.history.is_some() {
                        return Err(E::DuplicateOption);
                    }
                    request.history = Some(match token {
                        "-nohistory" => ProfilerHistoryMode::None,
                        "-history" => ProfilerHistoryMode::Sequence,
                        _ => ProfilerHistoryMode::Timestamp,
                    });
                }
                "-historysize" => {
                    if request.history_size.is_some() {
                        return Err(E::DuplicateOption);
                    }
                    let (_, value) = tokens.next().ok_or(E::MissingHistorySize)?;
                    if value.is_empty() || !value.bytes().all(|byte| byte.is_ascii_digit()) {
                        return Err(E::UnsupportedHistorySize);
                    }
                    let value = value
                        .parse::<usize>()
                        .map_err(|_| E::UnsupportedHistorySize)?;
                    if value == 0 {
                        return Err(E::UnsupportedHistorySize);
                    }
                    request.history_size = Some(value);
                }
                "-timer" => {
                    if request.timer.is_some() {
                        return Err(E::DuplicateOption);
                    }
                    request.timer = Some(match tokens.next().map(|(_, value)| value) {
                        Some("performance") => RuntimeObservationClockMode::Performance,
                        Some("processor") => RuntimeObservationClockMode::Processor,
                        Some("real") => RuntimeObservationClockMode::Real,
                        Some("cpu") => RuntimeObservationClockMode::Cpu,
                        _ => return Err(E::UnknownToken),
                    });
                }
                _ => return Err(E::UnknownToken),
            }
        }
        if request.has_options()
            && request.action.is_some_and(|action| {
                !matches!(action, ProfilerAction::On | ProfilerAction::Resume)
            })
        {
            return Err(E::UnsupportedCombination);
        }
        Ok(request)
    }
    fn has_options(&self) -> bool {
        self.history.is_some() || self.history_size.is_some() || self.timer.is_some()
    }
    fn options(&self, mut options: ProfilerOptions) -> ProfilerOptions {
        if let Some(value) = self.history {
            options.history = value;
        }
        if let Some(value) = self.history_size {
            options.history_size = value;
        }
        if let Some(value) = self.timer {
            options.timer = value;
        }
        options
    }
}
/// An embedding limit is not an allocation grant. Every backing still needs the
/// selected HostControlAllocationOwner's exact admission.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ProfilerControlBudget {
    pub invocations: usize,
    pub lines: usize,
    pub maximum_history: usize,
}

const STANDARD_NATIVE_BUDGET: ProfilerControlBudget = ProfilerControlBudget {
    invocations: 65_536,
    lines: 65_536,
    maximum_history: 5_000_000,
};
pub struct ProfilerControlStatus {
    pub options: ProfilerOptions,
    pub collector: Option<ProfilerCollectorStatus>,
}
#[allow(clippy::large_enum_variant)]
pub enum ProfilerControlResult {
    Changed,
    Status(ProfilerControlStatus),
    Info(ProfilerSnapshot),
}

impl RuntimeContext {
    /// Ordinary native root sessions may choose the bounded default on first
    /// use. An explicit embedding budget selected before that still wins.
    /// This capability allocates no collector or history backing.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn enable_native_profiler_control_defaults(&self) {
        if self.startup_mode() == super::super::RuntimeStartupMode::Standard {
            self.state().profiler.borrow_mut().native_control_defaults = true;
        }
    }

    pub(super) fn use_native_profiler_control_defaults(
        &self,
        captured: &CapturedHostAllocation,
    ) -> Result<Option<ProfilerControlBudget>, ProfilerCollectorError> {
        if !self.state().profiler.borrow().native_control_defaults
            || captured.control_owner().is_some()
        {
            return Ok(None);
        }
        captured.check(self)?;
        self.publish_profiler_control_budget(STANDARD_NATIVE_BUDGET)?;
        Ok(Some(STANDARD_NATIVE_BUDGET))
    }

    /// Select this session's immutable language-control ceiling before a
    /// collector exists. These numbers grant no memory or clock authority.
    pub fn install_profiler_control_budget(
        &self,
        budget: ProfilerControlBudget,
    ) -> Result<(), ProfilerCollectorError> {
        if budget.invocations == 0
            || std::alloc::Layout::array::<Invocation>(budget.invocations).is_err()
            || std::alloc::Layout::array::<HistoryEvent>(budget.maximum_history).is_err()
            || std::alloc::Layout::array::<lines::LineRecord>(budget.lines).is_err()
        {
            return Err(ProfilerCollectorError::InvalidCapacities);
        }
        if self.cancellation().is_cancelled() {
            return Err(ProfilerCollectorError::Cancelled);
        }
        if let Some(owner) = HostControlAllocationOwner::capture(self)? {
            owner.checkpoint(self)?;
        }
        self.publish_profiler_control_budget(budget)
    }

    fn publish_profiler_control_budget(
        &self,
        budget: ProfilerControlBudget,
    ) -> Result<(), ProfilerCollectorError> {
        let mut state = self.state().profiler.borrow_mut();
        if let Some(selected) = state.control_budget {
            return if selected == budget {
                Ok(())
            } else {
                Err(ProfilerCollectorError::TransitionConflict)
            };
        }
        if state.snapshot_busy || state.collector.is_some() {
            return Err(ProfilerCollectorError::TransitionConflict);
        }
        let revision = state
            .revision
            .checked_add(1)
            .ok_or(ProfilerCollectorError::IdentityExhausted)?;
        state.control_budget = Some(budget);
        state.revision = revision;
        Ok(())
    }

    pub fn profiler_control_budget(&self) -> Option<ProfilerControlBudget> {
        self.state().profiler.borrow().control_budget
    }

    pub fn profiler_control_status(&self) -> ProfilerControlStatus {
        ProfilerControlStatus {
            options: self.state().profiler.borrow().options,
            collector: self.profiler_collector_status(),
        }
    }
    /// Actual session transitions, without a MATLAB output schema or registered
    /// command. Selected live frames use explicit control-stop evidence;
    /// raw embedding frames and history reinterpretation remain fenced.
    pub async fn control_profiler(
        &self,
        request: ProfilerControlRequest,
        budget: ProfilerControlBudget,
    ) -> Result<ProfilerControlResult, ProfilerCollectorError> {
        self.control_profiler_with_capture(request, budget, None)
            .await
    }

    pub(super) async fn control_profiler_with_capture(
        &self,
        request: ProfilerControlRequest,
        budget: ProfilerControlBudget,
        captured: Option<&CapturedHostAllocation>,
    ) -> Result<ProfilerControlResult, ProfilerCollectorError> {
        let budget =
            self.profiler_control_budget()
                .map_or(budget, |selected| ProfilerControlBudget {
                    invocations: budget.invocations.min(selected.invocations),
                    lines: budget.lines.min(selected.lines),
                    maximum_history: budget.maximum_history.min(selected.maximum_history),
                });
        let before = self.profiler_control_status();
        let options = request.options(before.options);
        if request.has_options() && before.collector.is_some_and(|status| status.running) {
            return Err(ProfilerCollectorError::TransitionConflict);
        }
        if options.timer != RuntimeObservationClockMode::Performance {
            return Err(ProfilerCollectorError::UnavailableClock);
        }
        if let Some(captured) = captured {
            captured.check(self)?;
        }
        match request.action {
            Some(ProfilerAction::Status) => return Ok(ProfilerControlResult::Status(before)),
            Some(ProfilerAction::Clear) => {
                self.clear_profiler_collector()?;
            }
            Some(ProfilerAction::Off) => {
                if before.collector.is_some_and(|status| status.running) {
                    if self.profiler_control_budget().is_some()
                        && before.collector.is_some_and(|status| status.active != 0)
                    {
                        self.stop_selected_profiler_with_capture(captured)?;
                    } else {
                        self.set_profiler_running_with_capture(false, captured)?;
                    }
                }
            }
            Some(ProfilerAction::Info) => {
                if before.collector.is_some_and(|status| status.running) {
                    if self.profiler_control_budget().is_some()
                        && before.collector.is_some_and(|status| status.active != 0)
                    {
                        self.stop_selected_profiler_with_capture(captured)?;
                    } else {
                        self.set_profiler_running_with_capture(false, captured)?;
                    }
                }
                let snapshot = match captured {
                    Some(captured) => self.snapshot_stopped_profiler_captured(captured).await,
                    None => self.snapshot_stopped_profiler().await,
                }?;
                return Ok(ProfilerControlResult::Info(snapshot));
            }
            Some(ProfilerAction::Resume) if before.collector.is_some() => {
                if options != before.options {
                    self.configure_stopped_profiler(
                        options,
                        budget.maximum_history,
                        true,
                        captured,
                    )
                    .await?;
                } else {
                    self.set_profiler_running_with_capture(true, captured)?;
                }
            }
            Some(ProfilerAction::On | ProfilerAction::Resume) => {
                let history = if options.history == ProfilerHistoryMode::None {
                    0
                } else {
                    options.history_size
                };
                if history > budget.maximum_history {
                    return Err(ProfilerCollectorError::InvalidCapacities);
                }
                let mut prepared = self.prepare_profiler_collector_with_capture(
                    ProfilerCapacities {
                        invocations: budget.invocations,
                        history,
                        lines: budget.lines,
                    },
                    options.history,
                    captured,
                )?;
                prepared.options = Some(options);
                self.commit_profiler_collector_owned(
                    prepared,
                    request.action == Some(ProfilerAction::On)
                        && self.profiler_control_budget().is_some(),
                    captured,
                )?;
            }
            None if before.collector.is_some() => {
                self.configure_stopped_profiler(options, budget.maximum_history, false, captured)
                    .await?;
            }
            None => {
                let mut state = self.state().profiler.borrow_mut();
                if state.snapshot_busy || state.collector.is_some() {
                    return Err(ProfilerCollectorError::TransitionConflict);
                }
                let revision = state
                    .revision
                    .checked_add(1)
                    .ok_or(ProfilerCollectorError::IdentityExhausted)?;
                state.options = options;
                state.revision = revision;
            }
        }
        Ok(ProfilerControlResult::Changed)
    }

    /// Preserve stopped observations while changing settings and optionally
    /// resuming in the same commit. Mode changes require no retained observations.
    async fn configure_stopped_profiler(
        &self,
        options: ProfilerOptions,
        maximum_history: usize,
        resume: bool,
        captured: Option<&CapturedHostAllocation>,
    ) -> Result<(), ProfilerCollectorError> {
        let capacity = if options.history == ProfilerHistoryMode::None {
            0
        } else {
            options.history_size
        };
        if capacity > maximum_history {
            return Err(ProfilerCollectorError::InvalidCapacities);
        }
        if self.cancellation().is_cancelled() {
            return Err(ProfilerCollectorError::Cancelled);
        }
        let (gate, original_owner, old_capacity, retained, rotate_epoch) = {
            let mut state = self.state().profiler.borrow_mut();
            if state.snapshot_busy || options.timer != state.options.timer {
                return Err(ProfilerCollectorError::TransitionConflict);
            }
            let collector = state
                .collector
                .as_ref()
                .ok_or(ProfilerCollectorError::NotRunning)?;
            if collector.running {
                return Err(ProfilerCollectorError::TransitionConflict);
            }
            if collector.active() != 0 {
                return Err(ProfilerCollectorError::ActiveInvocations);
            }
            if collector.fault.is_some() {
                return Err(ProfilerCollectorError::Invalidated);
            }
            if resume && collector.truncated_by.is_some() {
                return Err(ProfilerCollectorError::CapacityExhausted);
            }
            if options.history != collector.history_mode
                && (!collector.invocations.is_empty()
                    || !collector.lines.is_empty()
                    || !collector.history.is_empty()
                    || collector.history_truncated)
            {
                return Err(ProfilerCollectorError::TransitionConflict);
            }
            if capacity < collector.history.len() {
                return Err(ProfilerCollectorError::InvalidCapacities);
            }
            if collector.history_truncated && capacity != collector.history.capacity() {
                return Err(ProfilerCollectorError::TransitionConflict);
            }
            let original_owner = collector.allocation.clone();
            let old_capacity = collector.history.capacity();
            let retained = collector.history.len();
            let rotate_epoch = resume
                && collector
                    .frame_epoch
                    .as_ref()
                    .is_some_and(|epoch| epoch.get().is_retired());
            state.snapshot_busy = true;
            (
                snapshot::SnapshotGate {
                    state: std::rc::Rc::downgrade(self.state()),
                    generation: state.generation,
                    revision: state.revision,
                },
                original_owner,
                old_capacity,
                retained,
                rotate_epoch,
            )
        };
        let owner = match captured {
            Some(captured) => captured.control_owner(),
            None => HostControlAllocationOwner::capture(self)?,
        };
        // A changed host policy cannot adopt uncharged collector backing or
        // enlarge its original grant under an unbounded successor context.
        if owner.is_some() != original_owner.is_some() {
            return Err(HostAllocationError::StaleAuthority.into());
        }
        let check_original = || {
            if let Some(original) = &original_owner {
                original.checkpoint(self)?;
            }
            if let Some(captured) = captured {
                captured.check(self)?;
            }
            Ok::<_, ProfilerCollectorError>(())
        };
        check_original()?;
        let mut cooperation = self.cpu_cooperation();
        snapshot::checkpoint(self, owner.as_ref(), &mut cooperation).await?;
        check_original()?;
        gate.check(&self.state().profiler.borrow())?;
        let replacement = if capacity != old_capacity {
            let mut history = HostControlVec::with_capacity(capacity, owner.as_ref())?;
            for index in 0..retained {
                snapshot::checkpoint(self, owner.as_ref(), &mut cooperation).await?;
                check_original()?;
                let event = {
                    let state = self.state().profiler.borrow();
                    gate.check(&state)?;
                    let entry = &state.collector.as_ref().unwrap().history[index];
                    HistoryEvent {
                        invocation: entry.invocation,
                        exit: entry.exit,
                        timestamp: entry.timestamp.clone(),
                    }
                };
                history
                    .try_push(event)
                    .map_err(|_| ProfilerCollectorError::CapacityExhausted)?;
            }
            Some(history)
        } else {
            None
        };
        snapshot::checkpoint(self, owner.as_ref(), &mut cooperation).await?;
        check_original()?;
        let epoch = if rotate_epoch {
            ProfilerFrameEpoch::prepare(self, original_owner.as_ref())?
        } else {
            None
        };
        if resume {
            // No settings or running state are published until this original
            // clock and the replacement epoch have both been admitted.
            self.sample_profiler_observation(gate.generation)?;
            check_original()?;
            if let Some(owner) = &owner {
                owner.checkpoint(self)?;
            }
            self.profiler_control_authority(original_owner.as_ref())?;
        }
        if let Some(captured) = captured {
            captured.check(self)?;
        }
        let retired = {
            let mut state = self.state().profiler.borrow_mut();
            gate.check(&state)?;
            let revision = state
                .revision
                .checked_add(1)
                .ok_or(ProfilerCollectorError::IdentityExhausted)?;
            let generation = state.generation;
            let collector = state.collector.as_mut().unwrap();
            let retired_history =
                replacement.map(|history| std::mem::replace(&mut collector.history, history));
            let retired_epoch = epoch.and_then(|epoch| {
                epoch.get().issue(generation);
                collector.frame_epoch.replace(epoch)
            });
            collector.history_mode = options.history;
            if resume {
                collector.running = true;
            }
            // Invocation/line backing, identity generation, timestamps and
            // truncation evidence stay with their existing owners.
            let configuration = state.configuration.as_mut().unwrap();
            configuration.0.history = capacity;
            configuration.1 = options.history;
            state.options = options;
            state.revision = revision;
            state.snapshot_busy = false;
            (retired_history, retired_epoch)
        };
        drop(retired);
        Ok(())
    }
}
