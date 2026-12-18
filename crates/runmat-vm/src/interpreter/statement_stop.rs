//! Stop and release one selected interpreter frame.

use crate::{Bytecode, BytecodeSourceRef, SelectedStatementSite};
use futures::channel::oneshot;
use runmat_execution::{CancellationToken, FunctionBindingOrigin};
use runmat_runtime::context::host_allocation::require_unbounded_workspace;
use runmat_runtime::context::{RuntimeContext, RuntimeContextLocalId};
use runmat_runtime::debug_context::breakpoints::SourceBreakpoint;
use runmat_runtime::source_context::{RuntimeSourceRef, SelectedProgramSourceOwner};
use runmat_runtime::{build_runtime_error, GpuGatherRetry, RuntimeError};
use runmat_types::{ProgramPointId, Span};
use std::collections::BTreeMap;

#[derive(Debug)]
pub(crate) struct StatementStop {
    delivery: StatementStopDelivery,
    target: StopTarget,
    runtime: RuntimeContextLocalId,
    cancellation: CancellationToken,
}

/// How the reached frame receives a release. An observer receives one token;
/// session input can release the same invocation at each registered site.
#[derive(Debug)]
pub enum StatementStopDelivery {
    Observer(oneshot::Sender<PausedScriptStatement>),
    SessionInput,
}

impl From<oneshot::Sender<PausedScriptStatement>> for StatementStopDelivery {
    fn from(sender: oneshot::Sender<PausedScriptStatement>) -> Self {
        Self::Observer(sender)
    }
}

#[derive(Debug)]
enum StopTarget {
    Explicit(StopCoordinates),
    Registered {
        owner: SelectedProgramSourceOwner,
        sites: BTreeMap<usize, StopCoordinates>,
    },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum SourceStopTiming {
    BeforeStatement,
    AfterAnonymousResult,
}

#[derive(Clone, Copy)]
pub(crate) enum SourceStopTrigger {
    Before(usize),
    AfterReturn,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct StopCoordinates {
    line: u64,
    pc: usize,
    origin: FunctionBindingOrigin,
    point: ProgramPointId,
    source: RuntimeSourceRef,
    span: Span,
    timing: SourceStopTiming,
}

#[derive(Debug, Eq, PartialEq)]
pub(crate) struct PendingStatementStop {
    site: StopCoordinates,
    registered: Option<SourceBreakpoint>,
}

impl PendingStatementStop {
    pub(crate) fn condition(&self) -> Option<&str> {
        self.registered
            .as_ref()
            .and_then(SourceBreakpoint::condition)
    }
}

impl From<&SelectedStatementSite<'_>> for StopCoordinates {
    fn from(site: &SelectedStatementSite<'_>) -> Self {
        Self {
            line: site.line(),
            pc: site.range().start,
            origin: site.origin(),
            point: site.range().statement,
            source: site.source(),
            span: site.span(),
            timing: site.timing(),
        }
    }
}

impl StopCoordinates {
    pub(crate) fn projected(
        line: u64,
        range: crate::bytecode::StatementPcRange,
        origin: FunctionBindingOrigin,
        source: RuntimeSourceRef,
        span: Span,
        timing: SourceStopTiming,
    ) -> Self {
        Self {
            line,
            pc: range.start,
            origin,
            point: range.statement,
            source,
            span,
            timing,
        }
    }
}

#[derive(Debug)]
pub struct PausedScriptStatement {
    line: u64,
    pc: usize,
    origin: FunctionBindingOrigin,
    point: ProgramPointId,
    source: runmat_runtime::source_context::RuntimeSourceRef,
    release: oneshot::Sender<Release>,
}

#[derive(Debug)]
enum Release {
    Resume,
    Quit,
}

#[derive(Debug, thiserror::Error)]
#[error("the original paused frame is no longer accepting a release")]
pub struct ScriptStatementReleaseError;

pub type ScriptStatementReached = oneshot::Receiver<PausedScriptStatement>;

impl PausedScriptStatement {
    pub fn line(&self) -> u64 {
        self.line
    }

    pub fn instruction_pc(&self) -> usize {
        self.pc
    }

    pub fn origin(&self) -> FunctionBindingOrigin {
        self.origin
    }

    pub fn point(&self) -> ProgramPointId {
        self.point
    }

    pub fn source(&self) -> RuntimeSourceRef {
        self.source
    }

    /// Release the original frame at its current PC. The run reports its own
    /// terminal result; this receipt only acknowledges the accepted release.
    pub fn resume(self) -> Result<(), ScriptStatementReleaseError> {
        self.release
            .send(Release::Resume)
            .map_err(|_| ScriptStatementReleaseError)
    }

    /// Stop the paused invocation. This follows VM cancellation cleanup and
    /// does not execute the pending statement or enter a language catch.
    pub fn quit(self) -> Result<(), ScriptStatementReleaseError> {
        self.release
            .send(Release::Quit)
            .map_err(|_| ScriptStatementReleaseError)
    }
}

impl StatementStop {
    pub(crate) fn prepare(
        runtime: &RuntimeContext,
        site: &SelectedStatementSite<'_>,
    ) -> Result<(Box<Self>, ScriptStatementReached), RuntimeError> {
        let (hit, reached) = oneshot::channel();
        Ok((Self::with_observer(runtime, site, hit)?, reached))
    }

    pub(crate) fn with_observer(
        runtime: &RuntimeContext,
        site: &SelectedStatementSite<'_>,
        hit: oneshot::Sender<PausedScriptStatement>,
    ) -> Result<Box<Self>, RuntimeError> {
        let owner = runtime.local_identity();
        let cancellation = runtime.cancellation();
        check_authority(runtime, owner, &cancellation)?;
        Ok(Box::new(Self {
            delivery: hit.into(),
            target: StopTarget::Explicit(site.into()),
            runtime: owner,
            cancellation,
        }))
    }

    pub(crate) fn for_registered_source(
        runtime: &RuntimeContext,
        owner: SelectedProgramSourceOwner,
        sites: BTreeMap<usize, StopCoordinates>,
    ) -> Result<(Box<Self>, ScriptStatementReached), RuntimeError> {
        let (hit, reached) = oneshot::channel();
        Ok((
            Self::with_registered_observer(runtime, owner, sites, hit)?,
            reached,
        ))
    }

    pub(crate) fn with_registered_observer(
        runtime: &RuntimeContext,
        owner: SelectedProgramSourceOwner,
        sites: BTreeMap<usize, StopCoordinates>,
        delivery: impl Into<StatementStopDelivery>,
    ) -> Result<Box<Self>, RuntimeError> {
        if !owner.is_bound_in(runtime) {
            return Err(changed_authority());
        }
        Self::registered(runtime, owner, sites, delivery.into())
    }

    /// The interpreter has selected a semantic body with this exact source
    /// owner. A retained body can use its own issuance while the enclosing
    /// command still carries a different program's ambient sources.
    pub(crate) fn with_active_body_input(
        runtime: &RuntimeContext,
        owner: SelectedProgramSourceOwner,
        sites: BTreeMap<usize, StopCoordinates>,
    ) -> Result<Box<Self>, RuntimeError> {
        Self::registered(runtime, owner, sites, StatementStopDelivery::SessionInput)
    }

    fn registered(
        runtime: &RuntimeContext,
        owner: SelectedProgramSourceOwner,
        sites: BTreeMap<usize, StopCoordinates>,
        delivery: StatementStopDelivery,
    ) -> Result<Box<Self>, RuntimeError> {
        let runtime_id = runtime.local_identity();
        let cancellation = runtime.cancellation();
        check_authority(runtime, runtime_id, &cancellation)?;
        if !owner.is_issued_in(runtime) {
            return Err(changed_authority());
        }
        Ok(Box::new(Self {
            delivery,
            target: StopTarget::Registered { owner, sites },
            runtime: runtime_id,
            cancellation,
        }))
    }

    pub(crate) fn check_authority(&self, runtime: &RuntimeContext) -> Result<(), RuntimeError> {
        check_authority(runtime, self.runtime, &self.cancellation)
    }

    pub(crate) fn pending(
        &self,
        runtime: &RuntimeContext,
        trigger: SourceStopTrigger,
    ) -> Result<Option<PendingStatementStop>, RuntimeError> {
        let (timing, before_pc) = match trigger {
            SourceStopTrigger::Before(pc) => (SourceStopTiming::BeforeStatement, Some(pc)),
            SourceStopTrigger::AfterReturn => (SourceStopTiming::AfterAnonymousResult, None),
        };
        let (site, owner) = match &self.target {
            StopTarget::Explicit(site) if before_pc.is_none_or(|pc| site.pc == pc) => (site, None),
            StopTarget::Explicit(_) => return Ok(None),
            StopTarget::Registered { owner, sites } => {
                let selected = match before_pc {
                    Some(pc) => sites.get(&pc),
                    None => sites.values().find(|site| site.timing == timing),
                };
                let Some(site) = selected else {
                    return Ok(None);
                };
                (site, Some(owner))
            }
        };
        if site.timing != timing {
            return Ok(None);
        }
        self.check_authority(runtime)?;
        let registered = if let Some(owner) = owner {
            let Some(breakpoint) = runtime.source_breakpoint_at(owner, site.source, site.span)
            else {
                return Ok(None);
            };
            Some(breakpoint)
        } else {
            None
        };
        Ok(Some(PendingStatementStop {
            site: *site,
            registered,
        }))
    }

    /// Keep observing source sites only when session input owns the release.
    pub(crate) async fn stop(
        self: Box<Self>,
        runtime: &RuntimeContext,
        bytecode: &Bytecode,
        pending: PendingStatementStop,
    ) -> Result<Option<Box<Self>>, RuntimeError> {
        self.check_authority(runtime)?;
        let site = pending.site;
        let (source, point, pc) = (site.source, site.point, site.pc);
        let check_site = || {
            if bytecode.source_id != Some(BytecodeSourceRef::Runtime(source))
                || source.resolve_in(runtime).is_none()
                || bytecode.resume_points.get(&point) != Some(&pc)
            {
                Err(changed_authority())
            } else {
                Ok(())
            }
        };
        check_site()?;
        if matches!(self.delivery, StatementStopDelivery::SessionInput) {
            use runmat_runtime::debug_context::{request_debugger_input, DebuggerInput};
            match runtime.scope(request_debugger_input(site.line)).await? {
                DebuggerInput::Continue => {
                    self.check_authority(runtime)?;
                    check_site()?;
                    return Ok(Some(self));
                }
                DebuggerInput::Quit => return Err(super::engine::cancellation_error()),
            }
        }
        let StatementStopDelivery::Observer(hit) = self.delivery else {
            unreachable!("session input delivered above")
        };
        let (release, receive) = oneshot::channel();
        let pause = PausedScriptStatement {
            line: site.line,
            pc,
            origin: site.origin,
            point,
            source,
            release,
        };
        // The only release sender travels in the actual reached event. A host
        // cannot resume an unstarted or different command with an integer PC.
        hit.send(pause)
            .map_err(|_| super::engine::cancellation_error())?;
        match receive.await {
            Ok(Release::Resume) => {
                check_authority(runtime, self.runtime, &self.cancellation)?;
                check_site()?;
                Ok(None)
            }
            Ok(Release::Quit) | Err(_) => Err(super::engine::cancellation_error()),
        }
    }
}

pub(crate) fn check_unbounded(runtime: &RuntimeContext) -> Result<(), RuntimeError> {
    require_unbounded_workspace(
        Some(runtime),
        "selected statement pause",
        "the paused interpreter and release channels require an unrestricted workspace",
    )
}

/// Keep the current interpreter frame alive after a completed language
/// effect. The output or error that caused the stop is never replayed.
pub(crate) async fn pause_after_event(
    runtime: &RuntimeContext,
    bytecode: &Bytecode,
    pc: usize,
) -> Result<(), RuntimeError> {
    use runmat_runtime::debug_context::{request_debugger_input, DebuggerInput};
    check_unbounded(runtime)?;
    let line = bytecode
        .source_id
        .and_then(|source| source.resolve_in(runtime))
        .and_then(|source| runmat_runtime::source_context::source_info_in_context(runtime, source))
        .and_then(|info| {
            runmat_runtime::CallFrameDiagnosticSource::line_column_from_text(
                &info.text,
                bytecode
                    .instr_spans
                    .get(pc)
                    .map(|span| (span.start, span.end)),
            )
        })
        .map(|(line, _)| line)
        .unwrap_or(0);
    match runtime.scope(request_debugger_input(line)).await? {
        DebuggerInput::Continue => super::engine::check_cancelled(runtime),
        DebuggerInput::Quit => Err(super::engine::cancellation_error()),
    }
}

/// Observe the original failure while its instruction and frame still exist.
/// The same owned error can cross several nested call boundaries on unwind.
pub(crate) async fn pause_on_exception(
    runtime: &RuntimeContext,
    bytecode: &Bytecode,
    pc: usize,
    catches_locally: bool,
    error: &mut RuntimeError,
) -> Result<(), RuntimeError> {
    use runmat_runtime::debug_context::breakpoints::DebuggerMessageEvent;
    use runmat_runtime::runtime_error::RuntimeFailureOrigin;
    if error.debugger_stop_seen()
        || error.failure_origin() == RuntimeFailureOrigin::ExecutionControlCancellation
    {
        return Ok(());
    }
    let event = if catches_locally || runtime.debugger_parent_can_catch() {
        DebuggerMessageEvent::CaughtError
    } else {
        DebuggerMessageEvent::Error
    };
    if runtime.stops_on_debugger_message(event, error.identifier())
        || (matches!(event, DebuggerMessageEvent::Error) && runtime.stops_on_test_failure())
    {
        pause_after_event(runtime, bytecode, pc).await?;
        error.note_debugger_stop();
    }
    Ok(())
}

fn check_authority(
    runtime: &RuntimeContext,
    owner: RuntimeContextLocalId,
    cancellation: &CancellationToken,
) -> Result<(), RuntimeError> {
    let check = || {
        if cancellation.is_cancelled() {
            Err(super::engine::cancellation_error())
        } else if runtime.local_identity() != owner
            || !cancellation.same_generation(&runtime.cancellation())
        {
            Err(changed_authority())
        } else {
            Ok(())
        }
    };
    check()?;
    check_unbounded(runtime)?;
    check()
}

fn changed_authority() -> RuntimeError {
    build_runtime_error("the original selected frame changed before dispatch could continue")
        .with_identifier("RunMat:Debug:StaleStatementStop")
        .with_gpu_gather_retry(GpuGatherRetry::Never)
        .build()
}
