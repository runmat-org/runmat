//! Immutable observations with independently admitted storage; no MATLAB schema.
use super::*;
use crate::context::host_allocation::CapturedHostAllocation;

pub struct ProfilerFunctionTotals {
    identity: SemanticIdentity,
    metadata:
        Option<runmat_execution::resource::ExactShared<runmat_value::FunctionObservationMetadata>>,
    pub calls: usize,
    pub completed: usize,
    pub control_stopped_calls: usize,
    /// Inclusive intervals stopped by control, not normal completed calls.
    pub control_stopped_elapsed: Duration,
    pub failed: usize,
    pub recursive_calls: usize,
    /// At least one exact invocation chain returned to this definition with
    /// this function as a member of the cycle.
    pub observed_recursion: bool,
    /// Sum of completed inclusive invocation intervals, including recursion.
    pub inclusive_elapsed: Duration,
    /// Completed intervals whose definition is absent from their ancestor chain.
    pub nonrecursive_elapsed: Duration,
    /// Sum of observed direct child intervals; this is not exclusive-time subtraction.
    pub child_elapsed: Duration,
}
impl ProfilerFunctionTotals {
    pub fn definition_metadata(&self) -> Option<&runmat_value::FunctionObservationMetadata> {
        self.metadata.as_ref().map(|metadata| metadata.get())
    }
    pub fn matches_definition(
        &self,
        definition: &std::sync::Arc<runmat_value::FunctionDefinitionOwner>,
    ) -> bool {
        self.identity._definition.matches(definition.into())
    }
    pub fn has_selected_source(&self) -> bool {
        self.identity.source_facts().is_some()
    }
    pub fn script_definition(&self) -> Option<&ProfilerScriptDefinition> {
        match &self.identity._definition {
            DefinitionIdentity::Script(definition) => Some(definition),
            _ => None,
        }
    }
    /// Exact retained source facts, without inferring MATLAB function names.
    pub fn source_facts(&self) -> Option<ProfilerDefinitionSource<'_>> {
        self.identity.source_facts()
    }
}

/// Indices address this snapshot's function table, not executable function IDs.
pub struct ProfilerCallEdge {
    pub parent: usize,
    pub child: usize,
    pub calls: usize,
    pub completed: usize,
    pub elapsed: Duration,
    pub control_stopped_calls: usize,
    pub control_stopped_elapsed: Duration,
}
pub struct ProfilerSnapshotHistoryObservation {
    pub invocation_ordinal: usize,
    pub function: Option<usize>,
    pub exit: bool,
    pub timestamp: Option<RuntimePhysicalClockObservation>,
}
/// Frozen lifecycle data keeps parent links even for unnamed script frames.
/// Ordinals address this snapshot only; missing elapsed means no observed exit.
pub struct ProfilerInvocationObservation {
    pub ordinal: usize,
    pub parent: Option<usize>,
    pub function: Option<usize>,
    pub completed_elapsed: Option<Duration>,
    pub control_stopped_elapsed: Option<Duration>,
    pub failed: bool,
    pub unidentified_script: bool,
    script_definition: Option<ProfilerScriptDefinition>,
}
impl ProfilerInvocationObservation {
    pub fn script_definition(&self) -> Option<&ProfilerScriptDefinition> {
        self.script_definition.as_ref()
    }
}
pub struct ProfilerSnapshot {
    pub(super) context: RuntimeContextLocalId,
    functions: HostControlVec<ProfilerFunctionTotals>,
    edges: HostControlVec<ProfilerCallEdge>,
    history: HostControlVec<ProfilerSnapshotHistoryObservation>,
    lines: HostControlVec<ProfilerLineObservation>,
    invocations: HostControlVec<ProfilerInvocationObservation>,
    indirect_recursion: bool,
    pub status: ProfilerCollectorStatus,
    pub history_mode: ProfilerHistoryMode,
    pub clock_domain: super::super::RuntimeObservationClockDomain,
}
impl ProfilerSnapshot {
    pub fn has_indirect_recursion(&self) -> bool {
        self.indirect_recursion
    }
    pub fn functions(&self) -> &[ProfilerFunctionTotals] {
        &self.functions
    }
    pub fn edges(&self) -> &[ProfilerCallEdge] {
        &self.edges
    }
    pub fn history(&self) -> &[ProfilerSnapshotHistoryObservation] {
        &self.history
    }
    pub fn lines(&self) -> &[ProfilerLineObservation] {
        &self.lines
    }
    pub fn invocations(&self) -> &[ProfilerInvocationObservation] {
        &self.invocations
    }
    /// Current instrumentation does not cover every language entry route.
    pub fn complete_call_coverage(&self) -> bool {
        false
    }
    /// Internal instruction visits are not qualified MATLAB ExecutedLines counts.
    pub fn matlab_line_counts_qualified(&self) -> bool {
        false
    }
    pub fn clock_precision(&self) -> Option<Duration> {
        self.clock_domain.nominal_resolution()
    }
    pub fn clock_speed_hz(&self) -> Option<f64> {
        None
    }
}
struct FrozenInvocation {
    id: ProfilerInvocationId,
    parent: Option<ProfilerInvocationId>,
    semantic: Option<SemanticIdentity>,
    elapsed: Option<Duration>,
    control_elapsed: Option<Duration>,
    failed: bool,
    script: bool,
    script_definition: Option<ProfilerScriptDefinition>,
    metadata:
        Option<runmat_execution::resource::ExactShared<runmat_value::FunctionObservationMetadata>>,
}
pub(super) struct SnapshotGate {
    pub(super) state: Weak<RuntimeContextState>,
    pub(super) generation: u64,
    pub(super) revision: u64,
}
impl SnapshotGate {
    pub(super) fn check(&self, state: &ProfilerSessionState) -> Result<(), ProfilerCollectorError> {
        if state.generation != self.generation
            || state.revision != self.revision
            || !state.snapshot_busy
        {
            Err(ProfilerCollectorError::TransitionConflict)
        } else {
            Ok(())
        }
    }
}
impl Drop for SnapshotGate {
    fn drop(&mut self) {
        if let Some(state) = self.state.upgrade() {
            let mut state = state.profiler.borrow_mut();
            if self.check(&state).is_ok() {
                state.snapshot_busy = false;
            }
        }
    }
}
pub(super) async fn checkpoint(
    runtime: &RuntimeContext,
    owner: Option<&HostControlAllocationOwner>,
    cooperation: &mut crate::execution::CpuCooperationBudget,
) -> Result<(), ProfilerCollectorError> {
    cooperation.checkpoint(1).await.map_err(|error| {
        ProfilerCollectorError::Cooperation(error.into_runtime_error_in_context(Some(runtime)))
    })?;
    if runtime.cancellation().is_cancelled() {
        return Err(ProfilerCollectorError::Cancelled);
    }
    if let Some(owner) = owner {
        owner.checkpoint(runtime)?;
    }
    Ok(())
}

fn check_capture(
    runtime: &RuntimeContext,
    captured: &CapturedHostAllocation,
) -> Result<(), ProfilerCollectorError> {
    captured.check(runtime).map_err(|cause| match cause {
        HostAllocationError::Cancelled => ProfilerCollectorError::Cancelled,
        other => ProfilerCollectorError::Allocation(other),
    })
}

async fn checkpoint_snapshot(
    runtime: &RuntimeContext,
    captured: &CapturedHostAllocation,
    cooperation: &mut crate::execution::CpuCooperationBudget,
) -> Result<(), ProfilerCollectorError> {
    let turn = cooperation.checkpoint(1).await;
    check_capture(runtime, captured)?;
    turn.map_err(|error| {
        ProfilerCollectorError::Cooperation(error.into_runtime_error_in_context(Some(runtime)))
    })
}
fn push<T>(vec: &mut HostControlVec<T>, value: T) -> Result<(), ProfilerCollectorError> {
    vec.try_push(value)
        .map_err(|_| ProfilerCollectorError::CapacityExhausted)
}
fn add(left: Duration, right: Duration) -> Result<Duration, ProfilerCollectorError> {
    left.checked_add(right)
        .ok_or(ProfilerCollectorError::ArithmeticOverflow)
}

impl RuntimeContext {
    /// Freeze stopped observations. Admission uses the current invocation, not a
    /// renewal of the original collector's mutable allocation authority.
    /// A concurrent clear invalidates copying; after copying, aggregation owns
    /// everything it reads and the live collector can be cleared or resumed.
    pub async fn snapshot_stopped_profiler(
        &self,
    ) -> Result<ProfilerSnapshot, ProfilerCollectorError> {
        let captured = CapturedHostAllocation::capture(self)?;
        self.snapshot_stopped_profiler_captured(&captured).await
    }

    pub(super) async fn snapshot_stopped_profiler_captured(
        &self,
        captured: &CapturedHostAllocation,
    ) -> Result<ProfilerSnapshot, ProfilerCollectorError> {
        check_capture(self, captured)?;
        let status = self
            .profiler_collector_status()
            .ok_or(ProfilerCollectorError::NotRunning)?;
        let (gate, history_mode, domain) = {
            let mut state = self.state().profiler.borrow_mut();
            if state.snapshot_busy {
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
            let mode = collector.history_mode;
            let domain = collector.clock.domain().clone();
            state.snapshot_busy = true;
            (
                SnapshotGate {
                    state: std::rc::Rc::downgrade(self.state()),
                    generation: state.generation,
                    revision: state.revision,
                },
                mode,
                domain,
            )
        };
        let owner = captured.control_owner();
        let mut cooperation = self.cpu_cooperation();
        checkpoint_snapshot(self, captured, &mut cooperation).await?;
        let mut invocations: HostControlVec<FrozenInvocation> =
            HostControlVec::with_capacity(status.invocations, owner.as_ref())?;
        let mut mapping: HostControlVec<Option<usize>> =
            HostControlVec::with_capacity(status.invocations, owner.as_ref())?;
        let mut snapshot = ProfilerSnapshot {
            context: self.local_identity(),
            functions: HostControlVec::with_capacity(status.semantic, owner.as_ref())?,
            edges: HostControlVec::with_capacity(status.parented, owner.as_ref())?,
            history: HostControlVec::with_capacity(status.history, owner.as_ref())?,
            lines: HostControlVec::with_capacity(status.line_records, owner.as_ref())?,
            invocations: HostControlVec::with_capacity(status.invocations, owner.as_ref())?,
            indirect_recursion: false,
            status,
            history_mode,
            clock_domain: domain,
        };
        for index in 0..status.invocations {
            checkpoint_snapshot(self, captured, &mut cooperation).await?;
            let state = self.state().profiler.borrow();
            gate.check(&state)?;
            let entry = &state.collector.as_ref().unwrap().invocations[index];
            push(
                &mut invocations,
                FrozenInvocation {
                    id: entry.id,
                    parent: entry.parent,
                    semantic: entry.semantic.clone(),
                    elapsed: entry.elapsed,
                    control_elapsed: entry.control_elapsed,
                    failed: entry.failed,
                    script: entry.script,
                    script_definition: entry.script_definition.clone(),
                    metadata: entry.semantic.as_ref().and_then(|identity| {
                        match &identity._definition {
                            DefinitionIdentity::Function(definition) => {
                                definition.observation_metadata_owner()
                            }
                            DefinitionIdentity::Script(_) => None,
                        }
                    }),
                },
            )?;
        }
        // Copy history without inventing exits or timestamps for missing events.
        let mut history = HostControlVec::with_capacity(status.history, owner.as_ref())?;
        for index in 0..status.history {
            checkpoint_snapshot(self, captured, &mut cooperation).await?;
            let state = self.state().profiler.borrow();
            gate.check(&state)?;
            let entry = &state.collector.as_ref().unwrap().history[index];
            push(
                &mut history,
                HistoryEvent {
                    invocation: entry.invocation,
                    exit: entry.exit,
                    timestamp: entry.timestamp.clone(),
                },
            )?;
        }
        for index in 0..status.line_records {
            checkpoint_snapshot(self, captured, &mut cooperation).await?;
            let state = self.state().profiler.borrow();
            gate.check(&state)?;
            push(
                &mut snapshot.lines,
                state.collector.as_ref().unwrap().lines[index].observation(),
            )?;
        }
        {
            gate.check(&self.state().profiler.borrow())?;
        }
        drop(gate);
        for (ordinal, invocation) in invocations.iter().enumerate() {
            checkpoint_snapshot(self, captured, &mut cooperation).await?;
            if invocation.id.ordinal != ordinal {
                return Err(ProfilerCollectorError::InvalidParent);
            }
            if let Some(parent) = invocation.parent {
                if parent.ordinal >= ordinal || invocations[parent.ordinal].id != parent {
                    return Err(ProfilerCollectorError::InvalidParent);
                }
            }
            // A measured direct child still contributes time when its semantic
            // identity is unavailable; only its function edge remains absent.
            if let (Some(parent), Some(elapsed)) = (
                invocation.parent.and_then(|parent| mapping[parent.ordinal]),
                invocation.elapsed,
            ) {
                snapshot.functions[parent].child_elapsed =
                    add(snapshot.functions[parent].child_elapsed, elapsed)?;
            }
            let Some(identity) = &invocation.semantic else {
                push(&mut mapping, None)?;
                continue;
            };
            let mut selected = None;
            for (index, function) in snapshot.functions.iter().enumerate() {
                checkpoint_snapshot(self, captured, &mut cooperation).await?;
                if lines::same_identity(identity, &function.identity) {
                    selected = Some(index);
                    break;
                }
            }
            let index = match selected {
                Some(index) => index,
                None => {
                    let index = snapshot.functions.len();
                    push(
                        &mut snapshot.functions,
                        ProfilerFunctionTotals {
                            identity: identity.clone(),
                            metadata: invocation.metadata.clone(),
                            calls: 0,
                            completed: 0,
                            control_stopped_calls: 0,
                            control_stopped_elapsed: Duration::ZERO,
                            failed: 0,
                            recursive_calls: 0,
                            observed_recursion: false,
                            inclusive_elapsed: Duration::ZERO,
                            nonrecursive_elapsed: Duration::ZERO,
                            child_elapsed: Duration::ZERO,
                        },
                    )?;
                    index
                }
            };
            push(&mut mapping, Some(index))?;
            let mut ancestor = invocation.parent;
            let mut repeated_ancestor = None;
            let mut intervening_definition = false;
            while let Some(parent) = ancestor {
                checkpoint_snapshot(self, captured, &mut cooperation).await?;
                if mapping[parent.ordinal] == Some(index) {
                    repeated_ancestor = Some(parent);
                    snapshot.indirect_recursion |= intervening_definition;
                    break;
                }
                intervening_definition = true;
                ancestor = invocations[parent.ordinal].parent;
            }
            let recursive = repeated_ancestor.is_some();
            if let Some(repeated) = repeated_ancestor {
                // A -> B -> A proves that both A and B took part. A caller
                // above the repeated ancestor is not part of this cycle.
                snapshot.functions[index].observed_recursion = true;
                let mut member = invocation.parent;
                while let Some(entry) = member {
                    if entry == repeated {
                        break;
                    }
                    checkpoint_snapshot(self, captured, &mut cooperation).await?;
                    if let Some(row) = mapping[entry.ordinal] {
                        snapshot.functions[row].observed_recursion = true;
                    }
                    member = invocations[entry.ordinal].parent;
                }
            }
            let function = &mut snapshot.functions[index];
            function.calls += 1;
            function.failed += usize::from(invocation.failed);
            function.recursive_calls += usize::from(recursive);
            if let Some(elapsed) = invocation.control_elapsed {
                function.control_stopped_calls += 1;
                function.control_stopped_elapsed = add(function.control_stopped_elapsed, elapsed)?;
            }
            if let Some(elapsed) = invocation.elapsed {
                function.completed += 1;
                function.inclusive_elapsed = add(function.inclusive_elapsed, elapsed)?;
                if !recursive {
                    function.nonrecursive_elapsed = add(function.nonrecursive_elapsed, elapsed)?;
                }
            }
            if let Some(parent) = invocation.parent.and_then(|parent| mapping[parent.ordinal]) {
                let mut edge_index = None;
                for (i, edge) in snapshot.edges.iter().enumerate() {
                    checkpoint_snapshot(self, captured, &mut cooperation).await?;
                    if edge.parent == parent && edge.child == index {
                        edge_index = Some(i);
                        break;
                    }
                }
                let edge_index = match edge_index {
                    Some(i) => i,
                    None => {
                        let i = snapshot.edges.len();
                        push(
                            &mut snapshot.edges,
                            ProfilerCallEdge {
                                parent,
                                child: index,
                                calls: 0,
                                completed: 0,
                                elapsed: Duration::ZERO,
                                control_stopped_calls: 0,
                                control_stopped_elapsed: Duration::ZERO,
                            },
                        )?;
                        i
                    }
                };
                let edge = &mut snapshot.edges[edge_index];
                edge.calls += 1;
                if let Some(elapsed) = invocation.control_elapsed {
                    edge.control_stopped_calls += 1;
                    edge.control_stopped_elapsed = add(edge.control_stopped_elapsed, elapsed)?;
                }
                if let Some(elapsed) = invocation.elapsed {
                    edge.completed += 1;
                    edge.elapsed = add(edge.elapsed, elapsed)?;
                }
            }
        }
        for (ordinal, invocation) in invocations.iter().enumerate() {
            checkpoint_snapshot(self, captured, &mut cooperation).await?;
            push(
                &mut snapshot.invocations,
                ProfilerInvocationObservation {
                    ordinal,
                    parent: invocation.parent.map(|parent| parent.ordinal),
                    function: mapping[ordinal],
                    completed_elapsed: invocation.elapsed,
                    control_stopped_elapsed: invocation.control_elapsed,
                    failed: invocation.failed,
                    unidentified_script: invocation.script
                        && invocation.script_definition.is_none(),
                    script_definition: invocation.script_definition.clone(),
                },
            )?;
        }
        for event in history.iter() {
            checkpoint_snapshot(self, captured, &mut cooperation).await?;
            if invocations
                .get(event.invocation.ordinal)
                .is_none_or(|entry| entry.id != event.invocation)
            {
                return Err(ProfilerCollectorError::InvalidParent);
            }
            push(
                &mut snapshot.history,
                ProfilerSnapshotHistoryObservation {
                    invocation_ordinal: event.invocation.ordinal,
                    function: mapping[event.invocation.ordinal],
                    exit: event.exit,
                    timestamp: event.timestamp.clone(),
                },
            )?;
        }
        checkpoint_snapshot(self, captured, &mut cooperation).await?;
        Ok(snapshot)
    }
}
