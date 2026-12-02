//! Read-only observation identity retained by one immutable script product.
use super::*;
use runmat_execution::resource::ExactShared;
use runmat_value::ExactHostAllocationClaim;

struct ScriptFacts {
    session: RuntimeContextLocalId,
    source: Option<crate::source_context::RuntimeSourceLease>,
    evidence: ProfilerScriptSourceEvidence,
    _claim: Option<ExactHostAllocationClaim>,
}
/// Opaque local identity; no wire representation and no executable authority.
/// The VM stores it on its immutable BytecodeOwner, never on mutable Bytecode.
#[derive(Clone)]
pub struct ProfilerScriptDefinition(ExactShared<ScriptFacts>);
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ProfilerScriptSourceEvidence {
    Unavailable,
    /// A genuine reference resolves here, but the selected binding supplies
    /// no exact retained lease. Observation must not invent attribution.
    IssuedWithoutSelectedLease,
    SelectedIssuedLease,
}
/// Borrow existing source text/path owners without copying private provenance.
pub struct ProfilerScriptSource<'a> {
    info: &'a crate::source_context::SourceInfo,
}
impl<'a> ProfilerScriptSource<'a> {
    pub(super) fn from_info(info: &'a crate::source_context::SourceInfo) -> Self {
        Self { info }
    }
    pub fn name(&self) -> &'a str {
        &self.info.name
    }
    pub fn text(&self) -> &'a str {
        &self.info.text
    }
    pub fn fullpath_name(&self) -> Option<&'a str> {
        self.info.fullpath_name.as_deref()
    }
}
impl std::fmt::Debug for ProfilerScriptDefinition {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ProfilerScriptDefinition(..)")
    }
}
impl ProfilerScriptDefinition {
    pub fn source_evidence(&self) -> ProfilerScriptSourceEvidence {
        self.0.get().evidence
    }
    pub fn same_definition(&self, other: &Self) -> bool {
        self.0.ptr_eq(&other.0)
    }
    pub fn source_info(&self) -> Option<ProfilerScriptSource<'_>> {
        self.0
            .get()
            .source
            .as_ref()
            .map(|lease| ProfilerScriptSource {
                info: lease.borrowed_source_info(),
            })
    }
    pub fn source_ref(&self) -> Option<crate::source_context::RuntimeSourceRef> {
        self.0.get().source.as_ref().map(|lease| lease.source_ref())
    }
    pub fn is_issued_in(&self, runtime: &RuntimeContext) -> bool {
        self.0.get().session == runtime.local_identity()
            && self
                .source_ref()
                .is_none_or(|source| source.resolve_in(runtime).is_some())
    }
}
impl RuntimeContext {
    /// The selected immutable product owner calls this once. Capture existing
    /// issued facts without allocating a second source map or definition Arc.
    /// An unavailable source stays absent; a supplied foreign source is refused.
    pub fn prepare_profiler_script_definition(
        &self,
        source: Option<crate::source_context::RuntimeSourceRef>,
    ) -> Result<ProfilerScriptDefinition, ProfilerCollectorError> {
        let owner = HostControlAllocationOwner::capture(self)?;
        let (source, evidence) = match source {
            Some(reference) => {
                reference
                    .resolve_in(self)
                    .ok_or(ProfilerCollectorError::InvalidSemanticSource)?;
                let binding = self
                    .selected_program_source_binding()
                    .filter(|binding| binding.source_ordinal(reference).is_some());
                let lease = binding.and_then(|binding| binding.retained_source_lease(reference));
                let evidence = if lease.is_some() {
                    ProfilerScriptSourceEvidence::SelectedIssuedLease
                } else {
                    ProfilerScriptSourceEvidence::IssuedWithoutSelectedLease
                };
                (lease, evidence)
            }
            None => (None, ProfilerScriptSourceEvidence::Unavailable),
        };
        if self.cancellation().is_cancelled() {
            return Err(ProfilerCollectorError::Cancelled);
        }
        if let Some(owner) = &owner {
            owner.checkpoint(self)?;
        }
        let claim = owner
            .as_ref()
            .map(|owner| owner.claim(ExactShared::<ScriptFacts>::requested_bytes()))
            .transpose()?;
        let receipt = ExactShared::try_new(ScriptFacts {
            session: self.local_identity(),
            source,
            evidence,
            _claim: claim,
        })
        .map_err(|_| {
            ProfilerCollectorError::Allocation(HostAllocationError::Numeric(
                runmat_value::ExactHostNumericAllocationError::AllocationFailed,
            ))
        })?;
        if let Some(owner) = &owner {
            owner.checkpoint(self)?;
        }
        Ok(ProfilerScriptDefinition(receipt))
    }
    pub fn enter_selected_profiler_script(
        mut self,
        definition: ProfilerScriptDefinition,
    ) -> Result<(Self, RuntimeProfilerFrame), crate::RuntimeError> {
        if !definition.is_issued_in(&self) {
            return Err(collection_error(
                ProfilerCollectorError::InvalidSemanticSource,
            ));
        }
        let Some(guard) = self.admit_profiler_frame()? else {
            return Ok(self.unobserved_profiler_frame());
        };
        {
            let mut state = self.state().profiler.borrow_mut();
            let entry = &mut state.collector.as_mut().unwrap().invocations[guard.id.ordinal];
            entry.script = true;
            entry.script_definition = Some(definition.clone());
            entry.semantic = Some(SemanticIdentity {
                _definition: DefinitionIdentity::Script(definition),
                source: None,
            });
        }
        self.fields_mut().profiler_parent = Some(guard.id);
        let frame = self.own_profiler_frame(guard);
        Ok((self, frame))
    }
}
