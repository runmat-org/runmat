//! Locate a source statement in one already-admitted executable body.
//!
//! The caller must select the unit and body before asking for a location. This
//! does not look up paths or names, install a breakpoint, or suspend execution.

use super::{
    entrypoint::AdmittedEntrypoint, AdmittedExecutableUnit, RuntimeBoundEntrypoint,
    RuntimeBoundExecutableUnit,
};
use crate::bytecode::{StatementPcProjection, StatementPcProjectionError, StatementPcRange};
use crate::interpreter::statement_stop::{
    check_unbounded, SourceStopTiming, StatementStop, StopCoordinates,
};
use crate::program_execution::dynamic_admission::DynamicEvalAdmissionPort;
use crate::{Bytecode, BytecodeSourceRef, FunctionBytecode};
use crate::{InterpreterVars, WorkspaceInterpreterOutcome};
use runmat_execution::{FunctionBindingOrigin, ProgramRevision};
use runmat_hir::{FunctionId, Span};
use runmat_runtime::{
    context::RuntimeContext,
    source_context::{RuntimeSourceRef, SelectedProgramSourceOwner},
};
use runmat_types::FunctionSourceRole;
use runmat_value::BoundFunctionBinding;
use std::{collections::BTreeMap, num::NonZeroUsize};

pub use crate::interpreter::statement_stop::{
    PausedScriptStatement, ScriptStatementReached, ScriptStatementReleaseError,
    StatementStopDelivery,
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

/// Select an explicit one-shot line or the session's recorded source sites.
#[derive(Debug)]
pub enum StatementStopSites {
    Line {
        line: SelectedStatementLine,
        reached: futures::channel::oneshot::Sender<PausedScriptStatement>,
    },
    Registered(StatementStopDelivery),
}

impl SelectedStatementLine {
    fn start_offset(self, text: &str) -> Option<usize> {
        let line = match self {
            Self::First => return Some(0),
            Self::AtOrAfter(line) if line.get() == 1 => return Some(0),
            Self::AtOrAfter(line) => line,
        };
        text.match_indices('\n')
            .nth(line.get() - 2)
            .map(|(offset, _)| offset + 1)
    }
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
    timing: SourceStopTiming,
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
    pub(crate) fn timing(&self) -> SourceStopTiming {
        self.timing
    }
}

/// A source lookup in the local compiler's selected bytecode. A script
/// origin is supplied separately for file-wide lookup, where its instructions
/// are not members of the function registry.
#[derive(Debug, Clone, Copy)]
pub enum ProjectedDebuggerLocation {
    ScriptFirst(FunctionBindingOrigin),
    FunctionFirst(FunctionBindingOrigin),
    FileLine {
        line: NonZeroUsize,
        script: Option<FunctionBindingOrigin>,
    },
}

/// Resolve a debugger address from already-projected compiler code. The
/// exact runtime source binding and revision must be installed by its owner.
pub fn locate_projected_debugger_statement<'a>(
    runtime: &'a RuntimeContext,
    owner: &SelectedProgramSourceOwner,
    bytecode: &Bytecode,
    location: ProjectedDebuggerLocation,
) -> Result<Option<SelectedStatementSite<'a>>, StatementSiteError> {
    let revision = runtime
        .program_revision()
        .ok_or(StatementSiteError::MissingAdmission)?;
    if !owner.is_bound_in(runtime) {
        return Err(StatementSiteError::ForeignSource);
    }
    let registry = &bytecode.function_registry;
    let program = revision
        .identity_digest()
        .map_err(|_| StatementSiteError::MissingAdmission)?;
    let stream = match location {
        ProjectedDebuggerLocation::ScriptFirst(origin) => StatementStream::script(bytecode, origin),
        ProjectedDebuggerLocation::FunctionFirst(origin) => {
            let mut matches = registry.functions.values().filter(|body| {
                body.binding_origin == Some(origin) && body.source_id == bytecode.source_id
            });
            let body = matches.next().ok_or(StatementSiteError::ForeignFunction)?;
            if matches.next().is_some() {
                return Err(StatementSiteError::ForeignFunction);
            }
            StatementStream::function(body, owner)?
        }
        ProjectedDebuggerLocation::FileLine { line, script } => {
            return locate_file_line(runtime, owner, revision, bytecode, registry, line, script);
        }
    };
    if stream.origin.program != program {
        return Err(StatementSiteError::ForeignFunction);
    }
    stream.site(runtime, owner, revision, SelectedStatementLine::First)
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
    #[error("multiple executable bodies claim the source statement at byte {0}")]
    AmbiguousBoundary(usize),
    #[error("the interpreter stream differs from the admitted root script")]
    DifferentScriptCode,
    #[error("the selected function code differs from the admitted definition")]
    DifferentFunctionCode,
}

impl RuntimeBoundExecutableUnit {
    fn statement_source_admission(
        &self,
        runtime: &RuntimeContext,
    ) -> Result<(&ProgramRevision, &SelectedProgramSourceOwner), StatementSiteError> {
        let revision = &self
            .admission
            .as_ref()
            .ok_or(StatementSiteError::MissingAdmission)?
            .revision;
        let owner = self
            .selected_source_owner()
            .ok_or(StatementSiteError::MissingAdmission)?;
        if self.runtime().local_identity() != runtime.local_identity()
            || !owner.is_issued_in(runtime)
        {
            return Err(StatementSiteError::ForeignSource);
        }
        Ok((revision, owner))
    }

    /// Resolve a line in this selected revision without reading disk or
    /// selecting the current definition by name or a numeric ID alone.
    pub fn selected_statement_site(
        &self,
        runtime: &RuntimeContext,
        body: SelectedStatementBody<'_>,
        line: SelectedStatementLine,
    ) -> Result<Option<SelectedStatementSite<'_>>, StatementSiteError> {
        let (revision, owner) = self.statement_source_admission(runtime)?;
        self.selected_statement_stream(owner, body)?
            .site(runtime, owner, revision, line)
    }

    fn selected_statement_stream<'a>(
        &'a self,
        owner: &SelectedProgramSourceOwner,
        body: SelectedStatementBody<'_>,
    ) -> Result<StatementStream<'a>, StatementSiteError> {
        match body {
            SelectedStatementBody::Entrypoint => match self.entrypoint {
                RuntimeBoundEntrypoint::Script(origin) => {
                    Ok(StatementStream::script(&self.bytecode, origin))
                }
                RuntimeBoundEntrypoint::Function(id) => self
                    .registry()
                    .get_current(id)
                    .ok_or(StatementSiteError::ForeignFunction)
                    .and_then(|body| StatementStream::function(body, owner)),
                _ => Err(StatementSiteError::UnsupportedBody),
            },
            SelectedStatementBody::Function(binding) => {
                if !binding.authority.admits_local(&owner.session_lease()) {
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
                StatementStream::function(body, owner)
            }
        }
    }

    /// Find the next source statement at or after a file-wide line in the
    /// primary source. It may belong to a script, local, or nested body.
    /// Anonymous functions require their separate ordinal selection.
    pub fn selected_primary_source_line(
        &self,
        runtime: &RuntimeContext,
        line: NonZeroUsize,
    ) -> Result<Option<SelectedStatementSite<'_>>, StatementSiteError> {
        let (revision, owner) = self.statement_source_admission(runtime)?;
        let script = match self.entrypoint {
            RuntimeBoundEntrypoint::Script(origin) => Some(origin),
            _ => None,
        };
        locate_file_line(
            runtime,
            owner,
            revision,
            &self.bytecode,
            self.registry(),
            line,
            script,
        )
    }
}

fn locate_file_line<'a>(
    runtime: &RuntimeContext,
    owner: &SelectedProgramSourceOwner,
    revision: &'a ProgramRevision,
    bytecode: &Bytecode,
    registry: &crate::FunctionRegistry,
    line: NonZeroUsize,
    script: Option<FunctionBindingOrigin>,
) -> Result<Option<SelectedStatementSite<'a>>, StatementSiteError> {
    let (source, text) = statement_source_text(runtime, owner, bytecode.source_id)?;
    let Some(first) = SelectedStatementLine::AtOrAfter(line).start_offset(text) else {
        return Ok(None);
    };
    let program = revision
        .identity_digest()
        .map_err(|_| StatementSiteError::MissingAdmission)?;
    let mut best: Option<(FunctionBindingOrigin, SourceBoundary)> = None;
    let mut ambiguous = false;
    let mut consider = |stream: StatementStream<'_>| -> Result<(), StatementSiteError> {
        if stream.origin.program != program {
            return Err(StatementSiteError::ForeignFunction);
        }
        if let Some(candidate) = stream.locate_from(text, first)? {
            let offset = candidate.start();
            if let Some((_, previous)) = &best {
                match offset.cmp(&previous.start()) {
                    std::cmp::Ordering::Greater => return Ok(()),
                    std::cmp::Ordering::Equal => {
                        ambiguous = true;
                        return Ok(());
                    }
                    std::cmp::Ordering::Less => {}
                }
            }
            best = Some((stream.origin, candidate));
            ambiguous = false;
        }
        Ok(())
    };
    if let Some(origin) = script {
        consider(StatementStream::script(bytecode, origin))?;
    }
    for body in registry.functions.values() {
        if !matches!(
            body.source_role,
            FunctionSourceRole::Anonymous | FunctionSourceRole::Synthetic
        ) && body.source_id.and_then(BytecodeSourceRef::runtime) == Some(source)
        {
            consider(StatementStream::function(body, owner)?)?;
        }
    }
    let Some((origin, boundary)) = best else {
        return Ok(None);
    };
    if ambiguous {
        return Err(StatementSiteError::AmbiguousBoundary(boundary.start()));
    }
    boundary
        .into_site(
            text,
            revision,
            source,
            origin,
            SourceStopTiming::BeforeStatement,
        )
        .map(Some)
}

impl RuntimeBoundExecutableUnit {
    /// Use the originating session's registered source sites in one selected
    /// interpreter body. The observer receives the first reached site, not
    /// the first by source order. Subsequent invocations reselect from the
    /// same registry. Site conditions require a selected frame evaluator.
    pub fn prepare_registered_statement_stop(
        &self,
        runtime: &RuntimeContext,
        body: SelectedStatementBody<'_>,
    ) -> Result<
        Option<(PreparedRegisteredStatementStop<'_>, ScriptStatementReached)>,
        runmat_runtime::RuntimeError,
    > {
        let (revision, owner) = self
            .statement_source_admission(runtime)
            .map_err(statement_stop_error)?;
        if !runtime.has_source_breakpoints() {
            return Ok(None);
        }
        let stream = self
            .selected_statement_stream(owner, body)
            .map_err(statement_stop_error)?;
        if runtime
            .program_revision()
            .is_some_and(|current| current != revision)
        {
            return Err(statement_stop_error(StatementSiteError::ForeignSource));
        }
        if self.declares_interop()
            || !self.static_imports().is_empty()
            || !self.linked_native_imports().is_empty()
            || runtime.selected_graph_program().is_some()
        {
            return Err(statement_stop_error(StatementSiteError::UnsupportedBody));
        }
        let function = match body {
            SelectedStatementBody::Entrypoint => match self.entrypoint {
                RuntimeBoundEntrypoint::Script(_) => None,
                RuntimeBoundEntrypoint::Function(function) => Some(function),
                _ => return Err(statement_stop_error(StatementSiteError::UnsupportedBody)),
            },
            SelectedStatementBody::Function(binding) => Some(FunctionId(binding.function)),
        };
        if let Some(function) = function {
            let definition = self
                .registry()
                .get_current(function)
                .ok_or_else(|| statement_stop_error(StatementSiteError::ForeignFunction))?;
            if !definition.parfor_regions.is_empty() || !definition.spmd_regions.is_empty() {
                return Err(statement_stop_error(StatementSiteError::UnsupportedBody));
            }
        } else if !self.bytecode.parfor_regions.is_empty() || !self.bytecode.spmd_regions.is_empty()
        {
            return Err(statement_stop_error(StatementSiteError::UnsupportedBody));
        }
        check_unbounded(runtime)?;
        let sites = stream
            .registered_sites(runtime, owner, Some(revision))
            .map_err(statement_stop_error)?;
        if sites.is_empty() {
            return Ok(None);
        }
        let runtime = owner
            .bind_runtime(runtime.clone())
            .map_err(statement_stop_error)?
            .with_program_revision(Some(revision.clone()));
        let (stop, reached) = StatementStop::for_registered_source(&runtime, owner.clone(), sites)?;
        let prepared = match function {
            Some(function) => {
                PreparedRegisteredStatementStop::Function(PreparedFunctionStatementStop {
                    function,
                    registry: self.registry(),
                    runtime,
                    stop: Some(stop),
                })
            }
            None => PreparedRegisteredStatementStop::Script(PreparedScriptStatementStop {
                bytecode: self.bytecode(),
                runtime: runtime
                    .with_invocation_arity(runmat_runtime::context::RuntimeInvocationArity::Script),
                stop: Some(stop),
            }),
        };
        Ok(Some((prepared, reached)))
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
                bytecode: self.bytecode(),
                runtime,
                stop: Some(stop),
            },
            reached,
        )))
    }

    /// Prepare a pause in this executable's exact selected function. The
    /// arguments, local workspace, captures and results use the normal
    /// semantic function invocation; only the selected statement pauses.
    pub fn prepare_function_statement_stop(
        &self,
        runtime: &RuntimeContext,
        body: SelectedStatementBody<'_>,
        line: SelectedStatementLine,
    ) -> Result<
        Option<(PreparedFunctionStatementStop<'_>, ScriptStatementReached)>,
        runmat_runtime::RuntimeError,
    > {
        let function = match body {
            SelectedStatementBody::Entrypoint => match self.entrypoint {
                RuntimeBoundEntrypoint::Function(function) => function,
                _ => return Err(statement_stop_error(StatementSiteError::UnsupportedBody)),
            },
            SelectedStatementBody::Function(binding) => FunctionId(binding.function),
        };
        let Some(site) = self
            .selected_statement_site(runtime, body, line)
            .map_err(statement_stop_error)?
        else {
            return Ok(None);
        };
        let definition = self
            .registry()
            .get_current(function)
            .ok_or_else(|| statement_stop_error(StatementSiteError::ForeignFunction))?;
        if self.declares_interop()
            || !self.static_imports().is_empty()
            || !self.linked_native_imports().is_empty()
            || runtime.selected_graph_program().is_some()
            || !definition.parfor_regions.is_empty()
            || !definition.spmd_regions.is_empty()
        {
            return Err(statement_stop_error(StatementSiteError::UnsupportedBody));
        }
        if runtime
            .program_revision()
            .is_some_and(|actual| actual != site.revision())
        {
            return Err(statement_stop_error(StatementSiteError::ForeignSource));
        }
        let runtime = self
            .selected_source_owner()
            .expect("site retains source admission")
            .bind_runtime(runtime.clone())
            .map_err(statement_stop_error)?
            .with_program_revision(Some(site.revision().clone()));
        let (stop, reached) = StatementStop::prepare(&runtime, &site)?;
        Ok(Some((
            PreparedFunctionStatementStop {
                function,
                registry: self.registry(),
                runtime,
                stop: Some(stop),
            },
            reached,
        )))
    }
}

/// The original execution route remains responsible for arguments, workspace
/// publication, and results; only the reached statement hands control off.
pub enum PreparedRegisteredStatementStop<'a> {
    Script(PreparedScriptStatementStop<'a>),
    Function(PreparedFunctionStatementStop<'a>),
}

impl AdmittedExecutableUnit {
    /// Attach a stop to a function in the host's exact projected registry.
    /// Match its origin and normalized body fingerprint against this admitted
    /// product; a name, a local ID or a source line alone cannot select it.
    pub fn prepare_projected_function_statement_stop<'a>(
        &self,
        runtime: &RuntimeContext,
        source_owner: &SelectedProgramSourceOwner,
        registry: &'a crate::FunctionRegistry,
        function: FunctionId,
        selection: StatementStopSites,
    ) -> Result<PreparedFunctionStatementStop<'a>, runmat_runtime::RuntimeError> {
        check_unbounded(runtime)?;
        let revision = &self.envelope.manifest.identity.program;
        if runtime.program_revision() != Some(revision)
            || !source_owner.is_bound_in(runtime)
            || source_owner.portable_map() != &self.source_map
        {
            return Err(statement_stop_error(StatementSiteError::ForeignSource));
        }
        let body = registry
            .get_current(function)
            .ok_or_else(|| statement_stop_error(StatementSiteError::ForeignFunction))?;
        if self.envelope.manifest.interop != runmat_types::InteropManifest::empty()
            || !self.static_imports.is_empty()
            || !self.linked_native_imports.is_empty()
            || !body.parfor_regions.is_empty()
            || !body.spmd_regions.is_empty()
        {
            return Err(statement_stop_error(StatementSiteError::UnsupportedBody));
        }
        let (origin, fingerprint) = registry
            .selected_runtime_body_fingerprint(function)
            .map_err(statement_stop_error)?;
        let admitted = self
            .retained_callable_origin_fingerprints()
            .map_err(statement_stop_error)?;
        if admitted.get(&origin) != Some(&fingerprint) {
            return Err(statement_stop_error(
                StatementSiteError::DifferentFunctionCode,
            ));
        }
        let stop = StatementStream::function(body, source_owner)
            .map_err(statement_stop_error)?
            .prepare_stop(runtime, source_owner, revision, selection)?;
        Ok(PreparedFunctionStatementStop {
            function,
            registry,
            runtime: runtime.clone(),
            stop,
        })
    }

    /// Attach one observer to the original host's already-projected script.
    /// The caller supplies the immutable admitted unit and the exact bound
    /// source table for that same invocation. A line beyond the last
    /// statement closes the observer and still runs the script normally.
    pub fn prepare_projected_script_statement_stop<'a>(
        &self,
        runtime: &RuntimeContext,
        source_owner: &SelectedProgramSourceOwner,
        bytecode: &'a Bytecode,
        selection: StatementStopSites,
    ) -> Result<PreparedScriptStatementStop<'a>, runmat_runtime::RuntimeError> {
        check_unbounded(runtime)?;
        let AdmittedEntrypoint::Script { origin } = self.entrypoint else {
            return Err(statement_stop_error(StatementSiteError::UnsupportedBody));
        };
        if self.envelope.manifest.interop != runmat_types::InteropManifest::empty()
            || !self.static_imports.is_empty()
            || !self.linked_native_imports.is_empty()
            || !bytecode.parfor_regions.is_empty()
            || !bytecode.spmd_regions.is_empty()
        {
            return Err(statement_stop_error(StatementSiteError::UnsupportedBody));
        }
        let revision = &self.envelope.manifest.identity.program;
        let portable = &self.bytecode;
        let expected_source = portable
            .source_id
            .and_then(BytecodeSourceRef::program)
            .and_then(|ordinal| runtime.program_source_ref(ordinal))
            .map(BytecodeSourceRef::Runtime);
        if runtime.program_revision() != Some(revision)
            || !source_owner.is_bound_in(runtime)
            || source_owner.portable_map() != &self.source_map
            || expected_source.is_none()
            || expected_source != bytecode.source_id
        {
            return Err(statement_stop_error(StatementSiteError::ForeignSource));
        }
        // Source projection leaves the root instructions intact. Compare
        // their wire representation so non-finite literals and signed zero
        // retain their canonical comparison rather than f64 equality.
        if portable.resume_points != bytecode.resume_points
            || portable.instr_spans != bytecode.instr_spans
            || serde_json::to_vec(&portable.instructions).map_err(statement_stop_error)?
                != serde_json::to_vec(&bytecode.instructions).map_err(statement_stop_error)?
        {
            return Err(statement_stop_error(
                StatementSiteError::DifferentScriptCode,
            ));
        }
        let stop = StatementStream::script(bytecode, origin).prepare_stop(
            runtime,
            source_owner,
            revision,
            selection,
        )?;
        Ok(PreparedScriptStatementStop {
            bytecode,
            runtime: runtime.clone(),
            stop,
        })
    }
}

/// One already-selected interpreter invocation with one one-shot stop.
pub struct PreparedScriptStatementStop<'a> {
    bytecode: &'a Bytecode,
    runtime: RuntimeContext,
    stop: Option<Box<StatementStop>>,
}

impl PreparedScriptStatementStop<'_> {
    /// Keep the actual VM frame pending until the reached event's owner
    /// releases it. If control is dropped, the pending statement stays unrun.
    pub async fn execute(self, initial_vars: InterpreterVars) -> WorkspaceInterpreterOutcome {
        self.execute_with_source(initial_vars, None, None).await
    }

    /// Run the exact interpreter frame using the original source-evaluation
    /// capability already captured by its host invocation.
    pub async fn execute_with_source(
        self,
        initial_vars: InterpreterVars,
        source_name: Option<&str>,
        dynamic_admission: Option<DynamicEvalAdmissionPort>,
    ) -> WorkspaceInterpreterOutcome {
        self.execute_with_workspace(initial_vars, source_name, None, dynamic_admission)
            .await
    }

    /// Preserve the ordinary workspace admission and publication for a
    /// source command that pauses in its own script frame.
    pub async fn execute_with_workspace(
        self,
        initial_vars: InterpreterVars,
        source_name: Option<&str>,
        admission: Option<crate::PendingWorkspaceAdmission>,
        dynamic_admission: Option<DynamicEvalAdmissionPort>,
    ) -> WorkspaceInterpreterOutcome {
        crate::interpreter::runner::interpret_workspace_with_statement_stop(
            self.bytecode,
            initial_vars,
            source_name,
            self.runtime,
            admission,
            dynamic_admission,
            self.stop,
        )
        .await
    }
}

/// Select registered sites in the script about to enter the interactive
/// interpreter. The compilation has already bound its primary source;
/// execution will use the same workspace and source owner.
pub fn prepare_active_script_stop<'a>(
    runtime: &RuntimeContext,
    owner: &SelectedProgramSourceOwner,
    bytecode: &'a Bytecode,
    origin: FunctionBindingOrigin,
) -> Result<Option<PreparedScriptStatementStop<'a>>, runmat_runtime::RuntimeError> {
    prepare_active_script_stop_in_revision(
        runtime,
        owner,
        bytecode,
        runtime.program_revision(),
        origin,
    )
}

pub(crate) fn prepare_active_script_stop_in_revision<'a>(
    runtime: &RuntimeContext,
    owner: &SelectedProgramSourceOwner,
    bytecode: &'a Bytecode,
    revision: Option<&ProgramRevision>,
    origin: FunctionBindingOrigin,
) -> Result<Option<PreparedScriptStatementStop<'a>>, runmat_runtime::RuntimeError> {
    if !runtime.has_source_breakpoints_in(owner) {
        return Ok(None);
    }
    let revision =
        revision.ok_or_else(|| statement_stop_error(StatementSiteError::ForeignSource))?;
    let stop = StatementStream::script(bytecode, origin).prepare_stop(
        runtime,
        owner,
        revision,
        StatementStopSites::Registered(StatementStopDelivery::SessionInput),
    )?;
    Ok(stop.map(|stop| PreparedScriptStatementStop {
        bytecode,
        runtime: runtime.clone(),
        stop: Some(stop),
    }))
}

/// A one-shot statement pause bound to one admitted function definition.
pub struct PreparedFunctionStatementStop<'a> {
    function: FunctionId,
    registry: &'a crate::FunctionRegistry,
    runtime: RuntimeContext,
    stop: Option<Box<StatementStop>>,
}

impl PreparedFunctionStatementStop<'_> {
    pub async fn invoke(
        self,
        arguments: runmat_runtime::call::RootedFunctionArguments,
        requested_outputs: usize,
        lexical_environment: Option<runmat_value::LexicalEnvironment>,
    ) -> Result<runmat_runtime::execution::RootedValueSequence, runmat_runtime::RuntimeError> {
        self.invoke_with_source(arguments, requested_outputs, lexical_environment, None)
            .await
    }

    /// Preserve the calling session's dynamic-source authority after resume.
    pub async fn invoke_with_source(
        self,
        arguments: runmat_runtime::call::RootedFunctionArguments,
        requested_outputs: usize,
        lexical_environment: Option<runmat_value::LexicalEnvironment>,
        dynamic_admission: Option<DynamicEvalAdmissionPort>,
    ) -> Result<runmat_runtime::execution::RootedValueSequence, runmat_runtime::RuntimeError> {
        use crate::interpreter::runner::{
            invoke_rooted_semantic_function, FunctionExecutionOptions,
        };
        invoke_rooted_semantic_function(
            self.function.0,
            arguments,
            requested_outputs,
            self.registry,
            self.runtime,
            FunctionExecutionOptions {
                lexical_environment,
                statement_stop: self.stop,
                ordered_inputs: None,
            },
            dynamic_admission,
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
    timing: SourceStopTiming,
}

enum SourceBoundary {
    Statement { range: StatementPcRange, span: Span },
    Unsupported { offset: usize, pc: usize },
}

impl SourceBoundary {
    fn start(&self) -> usize {
        match self {
            Self::Statement { span, .. } => span.start,
            Self::Unsupported { offset, .. } => *offset,
        }
    }

    fn into_site<'revision>(
        self,
        text: &str,
        revision: &'revision ProgramRevision,
        source: RuntimeSourceRef,
        origin: FunctionBindingOrigin,
        timing: SourceStopTiming,
    ) -> Result<SelectedStatementSite<'revision>, StatementSiteError> {
        let (range, span) = match self {
            Self::Statement { range, span } => (range, span),
            Self::Unsupported { pc, .. } => {
                return Err(StatementSiteError::UnsupportedBoundary(pc))
            }
        };
        let (line, _) = runmat_runtime::CallFrameDiagnosticSource::line_column_from_text(
            text,
            Some((span.start, span.end)),
        )
        .ok_or(StatementSiteError::InvalidSpan(range.start))?;
        Ok(SelectedStatementSite {
            revision,
            source,
            origin,
            range,
            span,
            line,
            timing,
        })
    }
}

fn statement_source_text<'a>(
    runtime: &RuntimeContext,
    owner: &'a SelectedProgramSourceOwner,
    source: Option<BytecodeSourceRef>,
) -> Result<(RuntimeSourceRef, &'a str), StatementSiteError> {
    let source = source
        .and_then(BytecodeSourceRef::runtime)
        .filter(|source| source.resolve_in(runtime).is_some())
        .ok_or(StatementSiteError::ForeignSource)?;
    let info = owner
        .source_ordinal_for(source)
        .and_then(|ordinal| owner.issued_source_info_for(ordinal))
        .ok_or(StatementSiteError::ForeignSource)?;
    Ok((source, &info.text))
}

pub(crate) fn prepare_active_function_stop(
    runtime: &RuntimeContext,
    body: &FunctionBytecode,
) -> Result<Option<Box<StatementStop>>, runmat_runtime::RuntimeError> {
    let Some(owner) = body.selected_source_owner.as_ref() else {
        return Ok(None);
    };
    if !runtime.has_source_breakpoints_in(owner) {
        return Ok(None);
    }
    let stream = StatementStream::function(body, owner).map_err(statement_stop_error)?;
    let sites = stream
        .registered_sites(runtime, owner, None)
        .map_err(statement_stop_error)?;
    if sites.is_empty() {
        return Ok(None);
    }
    StatementStop::with_active_body_input(runtime, owner.clone(), sites).map(Some)
}

impl<'a> StatementStream<'a> {
    fn prepare_stop(
        &self,
        runtime: &RuntimeContext,
        owner: &SelectedProgramSourceOwner,
        revision: &ProgramRevision,
        selection: StatementStopSites,
    ) -> Result<Option<Box<StatementStop>>, runmat_runtime::RuntimeError> {
        match selection {
            StatementStopSites::Line { line, reached } => self
                .site(runtime, owner, revision, line)
                .map_err(statement_stop_error)?
                .map(|site| StatementStop::with_observer(runtime, &site, reached))
                .transpose(),
            StatementStopSites::Registered(delivery) => {
                if !runtime.has_source_breakpoints() {
                    return Ok(None);
                }
                let sites = self
                    .registered_sites(runtime, owner, Some(revision))
                    .map_err(statement_stop_error)?;
                if sites.is_empty() {
                    return Ok(None);
                }
                StatementStop::with_registered_observer(runtime, owner.clone(), sites, delivery)
                    .map(Some)
            }
        }
    }

    fn script(bytecode: &'a Bytecode, origin: FunctionBindingOrigin) -> Self {
        Self {
            origin,
            source: bytecode.source_id,
            points: &bytecode.resume_points,
            spans: &bytecode.instr_spans,
            instruction_count: bytecode.instructions.len(),
            timing: SourceStopTiming::BeforeStatement,
        }
    }

    fn function(
        body: &'a FunctionBytecode,
        source_owner: &runmat_runtime::source_context::SelectedProgramSourceOwner,
    ) -> Result<Self, StatementSiteError> {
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
            timing: if body.source_role == FunctionSourceRole::Anonymous {
                SourceStopTiming::AfterAnonymousResult
            } else {
                SourceStopTiming::BeforeStatement
            },
        })
    }

    fn site<'revision>(
        &self,
        runtime: &RuntimeContext,
        owner: &SelectedProgramSourceOwner,
        revision: &'revision ProgramRevision,
        line: SelectedStatementLine,
    ) -> Result<Option<SelectedStatementSite<'revision>>, StatementSiteError> {
        let (source, text) = statement_source_text(runtime, owner, self.source)?;
        let Some(first) = line.start_offset(text) else {
            return Ok(None);
        };
        let boundary = match self.timing {
            SourceStopTiming::BeforeStatement => self.locate_from(text, first)?,
            SourceStopTiming::AfterAnonymousResult => self
                .anonymous_anchor(text)?
                .filter(|boundary| boundary.start() >= first),
        };
        boundary
            .map(|boundary| boundary.into_site(text, revision, source, self.origin, self.timing))
            .transpose()
    }

    fn registered_sites(
        &self,
        runtime: &RuntimeContext,
        owner: &SelectedProgramSourceOwner,
        revision: Option<&ProgramRevision>,
    ) -> Result<BTreeMap<usize, StopCoordinates>, StatementSiteError> {
        let (source, text) = statement_source_text(runtime, owner, self.source)?;
        let origin = self.origin;
        if revision
            .map(|revision| FunctionBindingOrigin::from_revision(revision, origin.function))
            .transpose()
            .map_err(|_| StatementSiteError::ForeignFunction)?
            .is_some_and(|admitted| admitted != origin)
            || self
                .points
                .keys()
                .any(|point| point.function != origin.function)
        {
            return Err(StatementSiteError::ForeignFunction);
        }
        if self.spans.len() != self.instruction_count {
            return Err(StatementSiteError::InvalidSpan(
                self.spans.len().min(self.instruction_count),
            ));
        }
        let mut sites = BTreeMap::new();
        if self.timing == SourceStopTiming::AfterAnonymousResult {
            if let Some(SourceBoundary::Statement { range, span }) = self.anonymous_anchor(text)? {
                if runtime.source_breakpoint_at(owner, source, span).is_some() {
                    let (line, _) =
                        runmat_runtime::CallFrameDiagnosticSource::line_column_from_text(
                            text,
                            Some((span.start, span.end)),
                        )
                        .ok_or(StatementSiteError::InvalidSpan(range.start))?;
                    sites.insert(
                        range.start,
                        StopCoordinates::projected(line, range, origin, source, span, self.timing),
                    );
                }
            }
            return Ok(sites);
        }
        for range in StatementPcProjection::new(self.points, self.instruction_count)?
            .iter()
            .filter(|range| range.start < range.end)
        {
            let span = self.spans[range.start];
            if validate_source_span(text, range.start, span)?
                && runtime.source_breakpoint_at(owner, source, span).is_some()
            {
                if self.spans[range.start..range.end]
                    .iter()
                    .any(|other| *other != span)
                {
                    return Err(StatementSiteError::InvalidSpan(range.start));
                }
                let (line, _) = runmat_runtime::CallFrameDiagnosticSource::line_column_from_text(
                    text,
                    Some((span.start, span.end)),
                )
                .ok_or(StatementSiteError::InvalidSpan(range.start))?;
                sites.insert(
                    range.start,
                    StopCoordinates::projected(line, range, origin, source, span, self.timing),
                );
            }
        }
        Ok(sites)
    }

    /// The authored expression may lower to several MIR statements. Select
    /// one stable source address; the actual stop follows the normal return.
    fn anonymous_anchor(&self, text: &str) -> Result<Option<SourceBoundary>, StatementSiteError> {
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
        let mut selected: Option<(StatementPcRange, Span)> = None;
        for range in projection.iter().filter(|range| range.start < range.end) {
            let span = self.spans[range.start];
            if validate_source_span(text, range.start, span)?
                && selected.is_none_or(|(old, old_span)| {
                    (span.start, range.start) < (old_span.start, old.start)
                })
            {
                selected = Some((range, span));
            }
        }
        Ok(selected.map(|(range, span)| SourceBoundary::Statement { range, span }))
    }

    fn locate_from(
        &self,
        text: &str,
        first: usize,
    ) -> Result<Option<SourceBoundary>, StatementSiteError> {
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
        if let Some((offset, pc)) =
            blocked.filter(|key| best.is_none_or(|(range, span)| *key <= (span.start, range.start)))
        {
            return Ok(Some(SourceBoundary::Unsupported { offset, pc }));
        }
        Ok(best.map(|(range, span)| SourceBoundary::Statement { range, span }))
    }
}

fn validate_source_span(text: &str, pc: usize, span: Span) -> Result<bool, StatementSiteError> {
    text.get(span.start..span.end)
        .map(|source| !source.is_empty())
        .ok_or(StatementSiteError::InvalidSpan(pc))
}
