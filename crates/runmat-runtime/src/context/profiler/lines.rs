//! Bounded ordinary-dispatch intervals and explicit optimized coverage gaps.
use super::*;
use std::sync::Arc;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ProfilerLineKind {
    SourceLine(u64),
    /// Half-open VM span with no per-instruction line measurements.
    UnavailableVmSpan {
        start: usize,
        end: usize,
    },
}

/// Source provenance supplied by the selected immutable bytecode projection.
/// A standalone span (for example a branch condition) is not a MIR statement.
#[derive(Clone, Copy)]
pub enum ProfilerLineInstructionSite {
    StatementEntry((usize, usize)),
    StatementBody((usize, usize)),
    OutsideStatement((usize, usize)),
    Unmapped,
}
impl ProfilerLineInstructionSite {
    fn span(self) -> Option<(usize, usize)> {
        match self {
            Self::StatementEntry(span)
            | Self::StatementBody(span)
            | Self::OutsideStatement(span) => Some(span),
            Self::Unmapped => None,
        }
    }
}

/// Ordinary dispatch at compiler-backed statement sites on this source line.
/// These are not MATLAB ExecutedLines counts or durations. Multiple statements
/// can start on the same line; a source-mapped non-statement instruction is
/// excluded. Elapsed time can include nested calls and excludes open intervals.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ProfilerStatementLineEvidence {
    pub entries: u64,
    pub instructions_started: u64,
    pub instructions_completed: u64,
    pub completed_elapsed: Duration,
}
impl ProfilerStatementLineEvidence {
    fn start(&mut self, is_entry: bool) -> Option<()> {
        let entries = self.entries.checked_add(u64::from(is_entry))?;
        let started = self.instructions_started.checked_add(1)?;
        self.entries = entries;
        self.instructions_started = started;
        Some(())
    }

    fn finish(&mut self, elapsed: Duration) -> Option<()> {
        let completed = self.instructions_completed.checked_add(1)?;
        let elapsed = self.completed_elapsed.checked_add(elapsed)?;
        self.instructions_completed = completed;
        self.completed_elapsed = elapsed;
        Some(())
    }
}

#[derive(Clone)]
pub(super) struct LineRecord {
    identity: SemanticIdentity,
    first_invocation: ProfilerInvocationId,
    kind: ProfilerLineKind,
    visits: u64,
    started: u64,
    completed: u64,
    failed: u64,
    elapsed: Duration,
    statement: ProfilerStatementLineEvidence,
    control_stopped: u64,
    control_elapsed: Duration,
}
impl LineRecord {
    pub(super) fn observation(&self) -> ProfilerLineObservation {
        ProfilerLineObservation {
            record: self.clone(),
            next_for_function: None,
        }
    }
}
pub(super) struct OpenLine {
    record: usize,
    sequence: u64,
    start: RuntimePhysicalClockObservation,
    in_statement: bool,
}

/// Retained Rust observation, not MATLAB ExecutedLines or execution authority.
/// Duration includes only completed instruction intervals and may overlap
/// child-call intervals. An unavailable span has no duration or instruction count.
pub struct ProfilerLineObservation {
    record: LineRecord,
    pub(super) next_for_function: Option<usize>,
}
impl ProfilerLineObservation {
    pub(super) fn first_invocation(&self) -> ProfilerInvocationId {
        self.record.first_invocation
    }
    pub(super) fn matches_identity(&self, identity: &SemanticIdentity) -> bool {
        same_identity(&self.record.identity, identity)
    }
    pub fn control_stopped_instructions(&self) -> Option<u64> {
        matches!(self.record.kind, ProfilerLineKind::SourceLine(_))
            .then_some(self.record.control_stopped)
    }
    pub fn control_stopped_elapsed(&self) -> Option<Duration> {
        matches!(self.record.kind, ProfilerLineKind::SourceLine(_))
            .then_some(self.record.control_elapsed)
    }
    pub fn kind(&self) -> ProfilerLineKind {
        self.record.kind
    }
    pub fn visits(&self) -> u64 {
        self.record.visits
    }
    pub fn instructions(&self) -> Option<(u64, u64, u64)> {
        matches!(self.record.kind, ProfilerLineKind::SourceLine(_)).then_some((
            self.record.started,
            self.record.completed,
            self.record.failed,
        ))
    }
    pub fn completed_elapsed(&self) -> Option<Duration> {
        matches!(self.record.kind, ProfilerLineKind::SourceLine(_)).then_some(self.record.elapsed)
    }
    pub fn statement_evidence(&self) -> Option<ProfilerStatementLineEvidence> {
        matches!(self.record.kind, ProfilerLineKind::SourceLine(_)).then_some(self.record.statement)
    }
    pub fn matches_definition(
        &self,
        definition: &Arc<runmat_value::FunctionDefinitionOwner>,
    ) -> bool {
        self.record.identity._definition.matches(definition.into())
    }
    pub fn matches_script(&self, definition: &ProfilerScriptDefinition) -> bool {
        self.record.identity._definition.matches(definition.into())
    }
    pub fn source_facts(&self) -> Option<ProfilerDefinitionSource<'_>> {
        self.record.identity.source_facts()
    }
    pub fn same_source_as(&self, other: &Self) -> bool {
        same_source(&self.record.identity, &other.record.identity)
    }
}

fn same_source(left: &SemanticIdentity, right: &SemanticIdentity) -> bool {
    match (&left.source, &right.source) {
        (Some((a, ar)), Some((b, br))) => ar == br && a.same_issuance(b),
        _ => left
            .source_reference()
            .zip(right.source_reference())
            .is_some_and(|(left, right)| left == right),
    }
}
pub(super) fn same_identity(left: &SemanticIdentity, right: &SemanticIdentity) -> bool {
    left._definition.same_definition(&right._definition)
        && (same_source(left, right)
            || (left.source_reference().is_none() && right.source_reference().is_none()))
}
fn fault(
    collector: &mut Collector,
    cause: ProfilerFault,
    error: ProfilerCollectorError,
) -> crate::RuntimeError {
    collector.fault.get_or_insert(cause);
    collector.running = false;
    collection_error(error)
}

pub(super) struct ControlLineDelta {
    stopped: u64,
    elapsed: Duration,
    added: usize,
}

pub(super) fn plan_control_stop(
    collector: &Collector,
    open: &OpenLine,
    end: &RuntimePhysicalClockObservation,
    plans: &mut [Option<ControlLineDelta>],
) -> Result<(), ProfilerCollectorError> {
    let row = collector
        .lines
        .get(open.record)
        .ok_or(ProfilerCollectorError::InvalidLineMetadata)?;
    if open.sequence == 0 || open.sequence > row.started {
        return Err(ProfilerCollectorError::InvalidLineMetadata);
    }
    let elapsed = end
        .checked_elapsed_since(&open.start)
        .map_err(|_| ProfilerCollectorError::ObservationFailed)?;
    let slot = plans
        .get_mut(open.record)
        .ok_or(ProfilerCollectorError::TransitionConflict)?;
    let (stopped, previous, added) = slot
        .as_ref()
        .map_or((row.control_stopped, row.control_elapsed, 0), |delta| {
            (delta.stopped, delta.elapsed, delta.added)
        });
    *slot = Some(ControlLineDelta {
        stopped: stopped
            .checked_add(1)
            .ok_or(ProfilerCollectorError::ArithmeticOverflow)?,
        elapsed: previous
            .checked_add(elapsed)
            .ok_or(ProfilerCollectorError::ArithmeticOverflow)?,
        added: added
            .checked_add(1)
            .ok_or(ProfilerCollectorError::ArithmeticOverflow)?,
    });
    Ok(())
}

pub(super) fn apply_control_stops(
    collector: &mut Collector,
    plans: &[Option<ControlLineDelta>],
) -> usize {
    let mut stopped = 0;
    for (index, delta) in plans.iter().enumerate() {
        if let Some(delta) = delta {
            collector.lines[index].control_stopped = delta.stopped;
            collector.lines[index].control_elapsed = delta.elapsed;
            stopped += delta.added;
        }
    }
    stopped
}

impl RuntimeContext {
    fn line_authority(&self, id: ProfilerInvocationId) -> Result<(), crate::RuntimeError> {
        let owner = {
            let state = self.state().profiler.borrow();
            if state.generation != id.generation {
                return Err(collection_error(ProfilerCollectorError::TransitionConflict));
            }
            state
                .collector
                .as_ref()
                .ok_or_else(|| collection_error(ProfilerCollectorError::NotRunning))?
                .allocation
                .clone()
        };
        let check = if self.cancellation().is_cancelled() {
            Err(ProfilerCollectorError::Cancelled)
        } else {
            owner.as_ref().map_or(Ok(()), |owner| {
                owner
                    .checkpoint(self)
                    .map_err(ProfilerCollectorError::Allocation)
            })
        };
        if let Err(error) = check {
            let mut state = self.state().profiler.borrow_mut();
            if state.generation == id.generation {
                if let Some(collector) = &mut state.collector {
                    collector.fault.get_or_insert(
                        if matches!(&error, ProfilerCollectorError::Cancelled) {
                            ProfilerFault::Cancelled
                        } else {
                            ProfilerFault::Authority
                        },
                    );
                    collector.running = false;
                }
            }
            return Err(collection_error(error));
        }
        Ok(())
    }
    fn line_frame(&self, definition: ProfilerDefinitionTarget<'_>) -> Option<ProfilerInvocationId> {
        let id = self.profiler_parent?;
        let state = self.state().profiler.borrow();
        if id.generation != state.generation {
            return None;
        }
        let collector = state.collector.as_ref()?;
        if !collector.running || collector.lines.capacity() == 0 {
            return None;
        }
        let entry = collector.invocations.get(id.ordinal)?;
        (entry.id == id && entry.active && entry.semantic.as_ref()?._definition.matches(definition))
            .then_some(id)
    }
    pub fn profiler_observes_lines_for_definition<'a>(
        &self,
        definition: impl Into<ProfilerDefinitionTarget<'a>>,
    ) -> bool {
        self.line_frame(definition.into()).is_some()
    }
    pub fn profiler_definition_has_line_source<'a>(
        &self,
        definition: impl Into<ProfilerDefinitionTarget<'a>>,
    ) -> bool {
        let Some(id) = self.line_frame(definition.into()) else {
            return false;
        };
        self.state()
            .profiler
            .borrow()
            .collector
            .as_ref()
            .unwrap()
            .invocations[id.ordinal]
            .semantic
            .as_ref()
            .unwrap()
            .source_facts()
            .is_some()
    }
    pub fn profiler_install_line_sites<'a>(
        &self,
        definition: impl Into<ProfilerDefinitionTarget<'a>>,
    ) {
        if let Some(id) = self.line_frame(definition.into()) {
            self.state()
                .profiler
                .borrow_mut()
                .collector
                .as_mut()
                .unwrap()
                .invocations[id.ordinal]
                .line_sites = true;
        }
    }
    pub fn invalidate_profiler_line_metadata(&self) {
        let Some(id) = self.profiler_parent else {
            return;
        };
        let mut state = self.state().profiler.borrow_mut();
        if id.generation != state.generation {
            return;
        }
        if let Some(collector) = &mut state.collector {
            if !collector.running
                || !collector
                    .invocations
                    .get(id.ordinal)
                    .is_some_and(|entry| entry.id == id && entry.active)
            {
                return;
            }
            collector.fault.get_or_insert(ProfilerFault::Metadata);
            collector.running = false;
        }
    }

    /// Called only at an ordinary dispatch site, after fast-path selection.
    /// Unmapped instructions have no physical source line.
    pub fn profiler_begin_line_instruction<'a>(
        &self,
        definition: impl Into<ProfilerDefinitionTarget<'a>>,
        pc: usize,
        site: ProfilerLineInstructionSite,
    ) -> Result<bool, crate::RuntimeError> {
        let Some(id) = self.line_frame(definition.into()) else {
            return Ok(false);
        };
        let Some(span) = site.span() else {
            self.line_authority(id)?;
            let mut state = self.state().profiler.borrow_mut();
            if state.generation != id.generation {
                return Err(collection_error(ProfilerCollectorError::TransitionConflict));
            }
            let collector = state.collector.as_mut().unwrap();
            if !collector.running || collector.fault.is_some() {
                return Err(collection_error(ProfilerCollectorError::Invalidated));
            }
            let entry = &mut collector.invocations[id.ordinal];
            entry.last_line = None;
            entry.last_pc = Some(pc);
            return Ok(false);
        };
        let line = {
            let state = self.state().profiler.borrow();
            let identity = state.collector.as_ref().unwrap().invocations[id.ordinal]
                .semantic
                .as_ref()
                .unwrap();
            let text = identity.source_facts().map(|info| info.text());
            text.filter(|text| {
                span.0 < span.1
                    && span.1 <= text.len()
                    && text.is_char_boundary(span.0)
                    && text.is_char_boundary(span.1)
            })
            .and_then(|text| {
                crate::CallFrameDiagnosticSource::line_column_from_text(text, Some(span))
            })
            .map(|(line, _)| line)
        };
        let Some(line) = line else {
            self.invalidate_profiler_line_metadata();
            return Err(collection_error(
                ProfilerCollectorError::InvalidLineMetadata,
            ));
        };
        // No collector borrow survives selected clock/service callbacks.
        let start = self
            .profiler_observation(id.generation)
            .map_err(collection_error)?;
        let mut state = self.state().profiler.borrow_mut();
        if state.generation != id.generation {
            return Err(collection_error(ProfilerCollectorError::TransitionConflict));
        }
        let collector = state
            .collector
            .as_mut()
            .ok_or_else(|| collection_error(ProfilerCollectorError::NotRunning))?;
        if !collector.running || collector.fault.is_some() {
            return Err(collection_error(ProfilerCollectorError::Invalidated));
        }
        let entry = &collector.invocations[id.ordinal];
        if entry.open_line.is_some() {
            return Err(fault(
                collector,
                ProfilerFault::IncompleteLine,
                ProfilerCollectorError::IncompleteLine,
            ));
        }
        let identity = entry.semantic.as_ref().unwrap();
        let kind = ProfilerLineKind::SourceLine(line);
        let index = collector
            .lines
            .iter()
            .position(|row| row.kind == kind && same_identity(&row.identity, identity));
        let visit =
            entry.last_line != Some(line) || entry.last_pc.is_none_or(|previous| pc <= previous);
        let (old_visits, old_started, mut statement) =
            index.map_or_else(Default::default, |index| {
                (
                    collector.lines[index].visits,
                    collector.lines[index].started,
                    collector.lines[index].statement,
                )
            });
        let at_statement_entry = matches!(site, ProfilerLineInstructionSite::StatementEntry(_));
        let in_statement =
            at_statement_entry || matches!(site, ProfilerLineInstructionSite::StatementBody(_));
        let Some(visits) = old_visits.checked_add(u64::from(visit)) else {
            return Err(fault(
                collector,
                ProfilerFault::Arithmetic,
                ProfilerCollectorError::ArithmeticOverflow,
            ));
        };
        let Some(started) = old_started.checked_add(1) else {
            return Err(fault(
                collector,
                ProfilerFault::Arithmetic,
                ProfilerCollectorError::ArithmeticOverflow,
            ));
        };
        if in_statement && statement.start(at_statement_entry).is_none() {
            return Err(fault(
                collector,
                ProfilerFault::Arithmetic,
                ProfilerCollectorError::ArithmeticOverflow,
            ));
        }
        let index = match index {
            Some(index) => index,
            None => {
                let index = collector.lines.len();
                let row = LineRecord {
                    identity: identity.clone(),
                    first_invocation: id,
                    kind,
                    visits: 0,
                    started: 0,
                    completed: 0,
                    failed: 0,
                    elapsed: Duration::ZERO,
                    statement: ProfilerStatementLineEvidence::default(),
                    control_stopped: 0,
                    control_elapsed: Duration::ZERO,
                };
                if collector.lines.try_push(row).is_err() {
                    if collector.truncate_selected(ProfilerTruncatedBy::Lines) {
                        return Ok(false);
                    }
                    return Err(fault(
                        collector,
                        ProfilerFault::Capacity,
                        ProfilerCollectorError::CapacityExhausted,
                    ));
                }
                index
            }
        };
        collector.lines[index].visits = visits;
        collector.lines[index].started = started;
        collector.lines[index].statement = statement;
        let entry = &mut collector.invocations[id.ordinal];
        entry.open_line = Some(OpenLine {
            record: index,
            sequence: started,
            start,
            in_statement,
        });
        entry.last_line = Some(line);
        entry.last_pc = Some(pc);
        Ok(true)
    }

    pub fn profiler_finish_line_instruction(
        &self,
        failed: bool,
    ) -> Result<(), crate::RuntimeError> {
        let id = self
            .profiler_parent
            .ok_or_else(|| collection_error(ProfilerCollectorError::TransitionConflict))?;
        let expected = {
            let state = self.state().profiler.borrow();
            if state.generation != id.generation {
                if state.control_budget.is_some()
                    && id.session == self.local_identity()
                    && id.generation < state.generation
                {
                    return Ok(());
                }
                return Err(collection_error(ProfilerCollectorError::TransitionConflict));
            }
            state
                .collector
                .as_ref()
                .filter(|collector| collector.running)
                .and_then(|collector| collector.invocations.get(id.ordinal))
                .filter(|entry| entry.id == id && entry.active)
                .and_then(|entry| entry.open_line.as_ref())
                .map(|open| (open.record, open.sequence))
        };
        let Some(expected) = expected else {
            return Ok(());
        };
        let end = self
            .profiler_observation(id.generation)
            .map_err(collection_error)?;
        let mut state = self.state().profiler.borrow_mut();
        if state.generation != id.generation {
            return Err(collection_error(ProfilerCollectorError::TransitionConflict));
        }
        let collector = state
            .collector
            .as_mut()
            .ok_or_else(|| collection_error(ProfilerCollectorError::NotRunning))?;
        if !collector.running || collector.fault.is_some() {
            return Err(collection_error(ProfilerCollectorError::Invalidated));
        }
        let open = collector.invocations[id.ordinal]
            .open_line
            .as_ref()
            .ok_or_else(|| collection_error(ProfilerCollectorError::TransitionConflict))?;
        if (open.record, open.sequence) != expected {
            return Err(collection_error(ProfilerCollectorError::TransitionConflict));
        }
        let Ok(elapsed) = end.checked_elapsed_since(&open.start) else {
            return Err(fault(
                collector,
                ProfilerFault::Clock,
                ProfilerCollectorError::ObservationFailed,
            ));
        };
        let row = &collector.lines[expected.0];
        let mut statement = row.statement;
        if open.in_statement && statement.finish(elapsed).is_none() {
            return Err(fault(
                collector,
                ProfilerFault::Arithmetic,
                ProfilerCollectorError::ArithmeticOverflow,
            ));
        }
        let values = row
            .completed
            .checked_add(1)
            .zip(row.failed.checked_add(u64::from(failed)))
            .zip(row.elapsed.checked_add(elapsed));
        let Some(((completed, failed), elapsed)) = values else {
            return Err(fault(
                collector,
                ProfilerFault::Arithmetic,
                ProfilerCollectorError::ArithmeticOverflow,
            ));
        };
        let row = &mut collector.lines[expected.0];
        row.completed = completed;
        row.failed = failed;
        row.elapsed = elapsed;
        row.statement = statement;
        collector.invocations[id.ordinal].open_line = None;
        Ok(())
    }

    /// Existing region observation owners report actual skipped spans. This
    /// records missing coverage without sampling or assigning region time.
    pub fn profiler_unavailable_line_span<'a>(
        &self,
        definition: impl Into<ProfilerDefinitionTarget<'a>>,
        start: usize,
        end: usize,
    ) -> Result<(), crate::RuntimeError> {
        let Some(id) = self.line_frame(definition.into()) else {
            return Ok(());
        };
        self.line_authority(id)?;
        let mut state = self.state().profiler.borrow_mut();
        if state.generation != id.generation {
            return Err(collection_error(ProfilerCollectorError::TransitionConflict));
        }
        let collector = state.collector.as_mut().unwrap();
        if !collector.running || collector.fault.is_some() {
            return Err(collection_error(ProfilerCollectorError::Invalidated));
        }
        if start >= end || collector.invocations[id.ordinal].open_line.is_some() {
            return Err(fault(
                collector,
                ProfilerFault::Metadata,
                ProfilerCollectorError::InvalidLineMetadata,
            ));
        }
        let identity = collector.invocations[id.ordinal].semantic.as_ref().unwrap();
        let kind = ProfilerLineKind::UnavailableVmSpan { start, end };
        if let Some(index) = collector
            .lines
            .iter()
            .position(|row| row.kind == kind && same_identity(&row.identity, identity))
        {
            let Some(visits) = collector.lines[index].visits.checked_add(1) else {
                return Err(fault(
                    collector,
                    ProfilerFault::Arithmetic,
                    ProfilerCollectorError::ArithmeticOverflow,
                ));
            };
            collector.lines[index].visits = visits;
        } else {
            let row = LineRecord {
                identity: identity.clone(),
                first_invocation: id,
                kind,
                visits: 1,
                started: 0,
                completed: 0,
                failed: 0,
                elapsed: Duration::ZERO,
                statement: ProfilerStatementLineEvidence::default(),
                control_stopped: 0,
                control_elapsed: Duration::ZERO,
            };
            if collector.lines.try_push(row).is_err() {
                if collector.truncate_selected(ProfilerTruncatedBy::Lines) {
                    return Ok(());
                }
                return Err(fault(
                    collector,
                    ProfilerFault::Capacity,
                    ProfilerCollectorError::CapacityExhausted,
                ));
            }
        }
        let entry = &mut collector.invocations[id.ordinal];
        entry.last_line = None;
        entry.last_pc = Some(end);
        Ok(())
    }
    /// Clones only already-retained leases; no backing allocation or time read.
    pub fn profiler_line_observation(&self, index: usize) -> Option<ProfilerLineObservation> {
        self.state()
            .profiler
            .borrow()
            .collector
            .as_ref()?
            .lines
            .get(index)
            .map(|record| ProfilerLineObservation {
                record: record.clone(),
            })
    }
}
