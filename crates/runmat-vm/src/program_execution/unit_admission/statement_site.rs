//! Locate a source statement in one already-admitted executable body.
//!
//! The caller must select the unit and body before asking for a location. This
//! does not look up paths or names, install a breakpoint, or suspend execution.

use super::{RuntimeBoundEntrypoint, RuntimeBoundExecutableUnit};
use crate::bytecode::{StatementPcProjection, StatementPcProjectionError, StatementPcRange};
use crate::interpreter::statement_stop::StatementStop;
use crate::{BytecodeSourceRef, FunctionBytecode};
use crate::{InterpreterVars, WorkspaceInterpreterOutcome};
use runmat_execution::{FunctionBindingOrigin, ProgramRevision};
use runmat_hir::{FunctionId, Span};
use runmat_runtime::{context::RuntimeContext, source_context::RuntimeSourceRef};
use runmat_types::FunctionSourceRole;
use runmat_value::BoundFunctionBinding;
use std::{collections::BTreeMap, num::NonZeroUsize};

pub use crate::interpreter::statement_stop::{
    PausedScriptStatement, ScriptStatementReached, ScriptStatementReleaseError,
};

#[derive(Debug, Clone, Copy)]
pub enum SelectedStatementBody<'a> {
    Entrypoint,
    Function(&'a BoundFunctionBinding),
}

#[derive(Debug, Clone, Copy)]
pub enum SelectedStatementLine {
    First,
    /// A one-based requested source line; select the next statement if the
    /// line is blank or a comment. The selection never leaves the chosen body.
    AtOrAfter(NonZeroUsize),
}

/// Read-only location in one immutable admission. This is not a pause token.
#[derive(Debug)]
pub struct SelectedStatementSite<'a> {
    revision: &'a ProgramRevision,
    source: RuntimeSourceRef,
    origin: FunctionBindingOrigin,
    range: StatementPcRange,
    span: Span,
    line: u64,
}

impl SelectedStatementSite<'_> {
    pub fn revision(&self) -> &ProgramRevision {
        self.revision
    }
    pub fn source(&self) -> RuntimeSourceRef {
        self.source
    }
    pub fn origin(&self) -> FunctionBindingOrigin {
        self.origin
    }
    pub fn range(&self) -> StatementPcRange {
        self.range
    }
    pub fn span(&self) -> Span {
        self.span
    }
    pub fn line(&self) -> u64 {
        self.line
    }
}

#[derive(Debug, thiserror::Error)]
pub enum StatementSiteError {
    #[error("this executable has no selected source and revision")]
    MissingAdmission,
    #[error("the executable source is not issued to this runtime")]
    ForeignSource,
    #[error("the requested function is not owned by this executable")]
    ForeignFunction,
    #[error("the selected body has no supported source-statement locations")]
    UnsupportedBody,
    #[error("{0}")]
    InvalidProjection(#[from] StatementPcProjectionError),
    #[error("source span at instruction {0} disagrees with the selected source")]
    InvalidSpan(usize),
    #[error("instruction {0} is source-owned but has no statement boundary")]
    UnsupportedBoundary(usize),
}

impl RuntimeBoundExecutableUnit {
    /// Resolve a line in this selected revision without reading disk or
    /// selecting the current definition by name or a numeric ID alone.
    pub fn selected_statement_site(
        &self,
        runtime: &RuntimeContext,
        body: SelectedStatementBody<'_>,
        line: SelectedStatementLine,
    ) -> Result<Option<SelectedStatementSite<'_>>, StatementSiteError> {
        let admission = self
            .admission
            .as_ref()
            .ok_or(StatementSiteError::MissingAdmission)?;
        let owner = self
            .selected_source_owner()
            .ok_or(StatementSiteError::MissingAdmission)?;
        if self.runtime().local_identity() != runtime.local_identity()
            || !owner.is_issued_in(runtime)
        {
            return Err(StatementSiteError::ForeignSource);
        }
        let stream = match body {
            SelectedStatementBody::Entrypoint => match self.entrypoint {
                RuntimeBoundEntrypoint::Script(origin) => StatementStream {
                    origin,
                    source: self.bytecode.source_id,
                    points: &self.bytecode.resume_points,
                    spans: &self.bytecode.instr_spans,
                    instruction_count: self.bytecode.instructions.len(),
                },
                RuntimeBoundEntrypoint::Function(id) => self
                    .registry()
                    .get_current(id)
                    .ok_or(StatementSiteError::ForeignFunction)
                    .and_then(|body| StatementStream::function(body, owner))?,
                _ => return Err(StatementSiteError::UnsupportedBody),
            },
            SelectedStatementBody::Function(binding) => {
                if !binding.authority.admits_local(&runtime.session_lease()) {
                    return Err(StatementSiteError::ForeignFunction);
                }
                let lease = binding
                    .authority
                    .local_definition()
                    .filter(|definition| definition.function() == binding.function)
                    .ok_or(StatementSiteError::ForeignFunction)?;
                let body = self
                    .registry()
                    .get_current(FunctionId(binding.function))
                    .filter(|body| lease.matches(&body.definition_owner))
                    .ok_or(StatementSiteError::ForeignFunction)?;
                StatementStream::function(body, owner)?
            }
        };
        let source = stream
            .source
            .and_then(BytecodeSourceRef::runtime)
            .filter(|source| source.resolve_in(runtime).is_some())
            .ok_or(StatementSiteError::ForeignSource)?;
        let info = owner
            .source_ordinal_for(source)
            .and_then(|ordinal| owner.issued_source_info_for(ordinal))
            .ok_or(StatementSiteError::ForeignSource)?;
        let Some((range, span, line)) = stream.locate(&info.text, line)? else {
            return Ok(None);
        };
        Ok(Some(SelectedStatementSite {
            revision: &admission.revision,
            source,
            origin: stream.origin,
            range,
            span,
            line,
        }))
    }

    /// Prepare one actual stop in this unit's root script frame. The exact
    /// interpreter route disables shortcuts that can skip its statement PC.
    /// No breakpoint is installed in a normal run, another frame, or a worker.
    /// Poll execution and the reached receiver concurrently. If the frame
    /// completes without reaching the selected statement, the receiver closes.
    pub fn prepare_script_statement_stop(
        &self,
        runtime: &RuntimeContext,
        line: SelectedStatementLine,
    ) -> Result<
        Option<(PreparedScriptStatementStop<'_>, ScriptStatementReached)>,
        runmat_runtime::RuntimeError,
    > {
        if !matches!(self.entrypoint, RuntimeBoundEntrypoint::Script(_))
            || self.declares_interop()
            || !self.static_imports().is_empty()
            || !self.linked_native_imports().is_empty()
            || runtime.selected_graph_program().is_some()
            || !self.bytecode.parfor_regions.is_empty()
            || !self.bytecode.spmd_regions.is_empty()
        {
            return Err(statement_stop_error(StatementSiteError::UnsupportedBody));
        }
        let Some(site) = self
            .selected_statement_site(runtime, SelectedStatementBody::Entrypoint, line)
            .map_err(statement_stop_error)?
        else {
            return Ok(None);
        };
        if runtime
            .program_revision()
            .is_some_and(|current| current != site.revision())
        {
            return Err(statement_stop_error(StatementSiteError::ForeignSource));
        }
        let runtime = self
            .selected_source_owner()
            .expect("site retains source admission")
            .bind_runtime(runtime.clone())
            .map_err(statement_stop_error)?
            .with_invocation_arity(runmat_runtime::context::RuntimeInvocationArity::Script);
        let (stop, reached) = StatementStop::prepare(&runtime, &site)?;
        let runtime = runtime.with_program_revision(Some(site.revision().clone()));
        Ok(Some((
            PreparedScriptStatementStop {
                unit: self,
                runtime,
                stop,
            },
            reached,
        )))
    }
}

/// One already-selected interpreter invocation with one one-shot stop.
pub struct PreparedScriptStatementStop<'a> {
    unit: &'a RuntimeBoundExecutableUnit,
    runtime: RuntimeContext,
    stop: Box<StatementStop>,
}

impl PreparedScriptStatementStop<'_> {
    /// Keep the actual VM frame pending until the reached event's owner
    /// releases it. If control is dropped, the pending statement stays unrun.
    pub async fn execute(self, initial_vars: InterpreterVars) -> WorkspaceInterpreterOutcome {
        crate::interpreter::runner::interpret_workspace_with_statement_stop(
            self.unit.bytecode(),
            initial_vars,
            None,
            self.runtime,
            None,
            None,
            Some(self.stop),
        )
        .await
    }
}

fn statement_stop_error(
    source: impl runmat_runtime::runtime_error::RuntimeErrorSourceBound,
) -> runmat_runtime::RuntimeError {
    runmat_runtime::build_runtime_error(source.to_string())
        .with_identifier("RunMat:Debug:StatementStopUnavailable")
        .with_gpu_gather_retry(runmat_runtime::GpuGatherRetry::Never)
        .with_source(source)
        .build()
}

struct StatementStream<'a> {
    origin: FunctionBindingOrigin,
    source: Option<BytecodeSourceRef>,
    points: &'a BTreeMap<runmat_types::ProgramPointId, usize>,
    spans: &'a [Span],
    instruction_count: usize,
}

impl<'a> StatementStream<'a> {
    fn function(
        body: &'a FunctionBytecode,
        source_owner: &runmat_runtime::source_context::SelectedProgramSourceOwner,
    ) -> Result<Self, StatementSiteError> {
        if body.source_role == FunctionSourceRole::Anonymous {
            return Err(StatementSiteError::UnsupportedBody);
        }
        let origin = body
            .binding_origin
            .filter(|origin| origin.function == body.portable_function)
            .ok_or(StatementSiteError::ForeignFunction)?;
        if !body
            .selected_source_owner
            .as_ref()
            .is_some_and(|owner| owner.same_issuance(source_owner))
        {
            return Err(StatementSiteError::ForeignSource);
        }
        Ok(Self {
            origin,
            source: body.source_id,
            points: &body.resume_points,
            spans: &body.instr_spans,
            instruction_count: body.instructions.len(),
        })
    }

    fn locate(
        &self,
        text: &str,
        request: SelectedStatementLine,
    ) -> Result<Option<(StatementPcRange, Span, u64)>, StatementSiteError> {
        let first = match request {
            SelectedStatementLine::First => Some(0),
            SelectedStatementLine::AtOrAfter(line) if line.get() == 1 => Some(0),
            SelectedStatementLine::AtOrAfter(line) => text
                .bytes()
                .enumerate()
                .filter_map(|(offset, byte)| (byte == b'\n').then_some(offset + 1))
                .nth(line.get() - 2),
        };
        let Some(first) = first else { return Ok(None) };
        if self.spans.len() != self.instruction_count {
            return Err(StatementSiteError::InvalidSpan(
                self.spans.len().min(self.instruction_count),
            ));
        }
        if self
            .points
            .keys()
            .any(|point| point.function != self.origin.function)
        {
            return Err(StatementSiteError::ForeignFunction);
        }
        let projection = StatementPcProjection::new(self.points, self.instruction_count)?;
        let mut best: Option<(StatementPcRange, Span)> = None;
        let mut blocked: Option<(usize, usize)> = None;
        let mut cursor = 0;
        let mut examine_gap = |start: usize, end: usize| -> Result<(), StatementSiteError> {
            for pc in start..end {
                let span = self.spans[pc];
                if validate_source_span(text, pc, span)? && span.start >= first {
                    let key = (span.start, pc);
                    blocked = Some(blocked.map_or(key, |previous| previous.min(key)));
                }
            }
            Ok(())
        };
        for range in projection.iter() {
            examine_gap(cursor, range.start)?;
            cursor = range.end;
            let Some((&span, rest)) = self.spans[range.start..range.end].split_first() else {
                continue;
            };
            if rest.iter().any(|other| *other != span) {
                return Err(StatementSiteError::InvalidSpan(range.start));
            }
            if validate_source_span(text, range.start, span)?
                && span.start >= first
                && best.is_none_or(|(old, old_span)| {
                    (span.start, range.start) < (old_span.start, old.start)
                })
            {
                best = Some((range, span));
            }
        }
        examine_gap(cursor, self.instruction_count)?;
        // Some compiler-owned branch tests are intentionally outside the MIR
        // statement projection. Never move a stop silently past one.
        if let Some((_, pc)) =
            blocked.filter(|key| best.is_none_or(|(range, span)| *key <= (span.start, range.start)))
        {
            return Err(StatementSiteError::UnsupportedBoundary(pc));
        }
        let Some((range, span)) = best else {
            return Ok(None);
        };
        let (line, _) = runmat_runtime::CallFrameDiagnosticSource::line_column_from_text(
            text,
            Some((span.start, span.end)),
        )
        .ok_or(StatementSiteError::InvalidSpan(range.start))?;
        Ok(Some((range, span, line)))
    }
}

fn validate_source_span(text: &str, pc: usize, span: Span) -> Result<bool, StatementSiteError> {
    text.get(span.start..span.end)
        .map(|source| !source.is_empty())
        .ok_or(StatementSiteError::InvalidSpan(pc))
}
