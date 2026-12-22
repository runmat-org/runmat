use runmat_execution::{ExecutableComponentKind, ExecutableUnitEnvelope};
use std::sync::Arc;

use crate::{Bytecode, FunctionRegistry, VmAssemblyLayout};

#[path = "unit_admission/entrypoint.rs"]
mod entrypoint;
#[path = "unit_admission/graph_codec.rs"]
mod graph_codec;
#[path = "unit_admission/graph_static.rs"]
mod graph_static;
#[path = "unit_admission/ordered_inputs.rs"]
mod ordered_inputs;
#[cfg(test)]
pub(crate) use ordered_inputs::fixture as ordered_input_fixture;
#[path = "unit_admission/retained_code.rs"]
mod retained_code;
#[path = "unit_admission/retained_source_owner.rs"]
mod retained_source_owner;
pub(super) use retained_code::RetainedExecutableUnit;
use retained_code::UnitAdmissionIdentity;
#[path = "unit_admission/selected_interop.rs"]
mod selected_interop;
#[path = "unit_admission/statement_site.rs"]
mod statement_site;
#[path = "unit_admission/static_import.rs"]
mod static_import;
pub use graph_codec::{
    selected_graph_callable_facts, selected_graph_callable_facts_for_owner, GraphCodecAdmission,
    SelectedGraphCallableFacts,
};
pub use retained_source_owner::RetainedExecutableSourceOwner;
pub use selected_interop::SelectedUnitInteropReceipt;
pub use statement_site::{
    locate_projected_debugger_statement, prepare_active_script_stop, PausedScriptStatement,
    PreparedFunctionStatementStop, PreparedRegisteredStatementStop, PreparedScriptStatementStop,
    ProjectedDebuggerLocation, ScriptStatementReached, ScriptStatementReleaseError,
    SelectedStatementBody, SelectedStatementLine, SelectedStatementSite, StatementSiteError,
    StatementStopDelivery, StatementStopSites,
};
pub(crate) use statement_site::{
    prepare_active_function_stop, prepare_active_script_stop_in_revision,
};

/// Fully decoded executable unit whose component identities and revisions have
/// been validated, but whose portable source ordinals have not yet issued
/// runtime-local source leases.
#[derive(Clone, Debug)]
pub struct AdmittedExecutableUnit {
    envelope: Arc<ExecutableUnitEnvelope>,
    canonical_v3: Arc<[u8]>,
    bytecode: Bytecode,
    registry: FunctionRegistry,
    layout: VmAssemblyLayout,
    source_map: runmat_execution::ExecutableSourceMapV2,
    entrypoint: entrypoint::AdmittedEntrypoint,
    static_imports: Vec<runmat_execution::executable::ExecutableStaticImport>,
    linked_native_imports: Vec<runmat_execution::executable::LinkedNativeStaticImport>,
}

/// Active executable unit bound to one exact runtime source owner. Admission
/// and execution keep that runtime with the registry. Checked retention moves
/// the admitted code and actual source owner, never the invocation's grants.
#[derive(Debug)]
pub struct RuntimeBoundExecutableUnit {
    admission: Option<UnitAdmissionIdentity>,
    canonical_v3: Option<Arc<[u8]>>,
    staged_ordered_code: Option<std::rc::Rc<crate::SelectedExecutableCode>>,
    selected_source_map: Option<runmat_execution::ExecutableSourceMapV2>,
    selected_source_owner: Option<runmat_runtime::source_context::SelectedProgramSourceOwner>,
    bytecode: Bytecode,
    registry: FunctionRegistry,
    layout: VmAssemblyLayout,
    runtime: runmat_runtime::context::RuntimeContext,
    entrypoint: RuntimeBoundEntrypoint,
    static_imports: Vec<runmat_execution::executable::ExecutableStaticImport>,
    linked_native_imports: Vec<runmat_execution::executable::LinkedNativeStaticImport>,
    declares_interop: bool,
    // Dynamic binding issues the receipt before retained class selection.
    // Keep that exact issuance even for units with no constructor body.
    dynamic_receipt: Option<std::rc::Rc<SelectedUnitInteropReceipt>>,
}

#[derive(Debug)]
enum RuntimeBoundEntrypoint {
    Function(runmat_hir::FunctionId),
    Script(runmat_execution::FunctionBindingOrigin),
    DeclarationOnly(runmat_types::ClassIdentity),
    #[cfg(test)]
    Fixture,
}

impl AdmittedExecutableUnit {
    /// Move accepted code into a compiler-owned session reconstruction.
    /// Nonwire execution contracts remain attached to these exact bodies;
    /// decoding the registry again would discard their admitted MIR evidence.
    /// This grants no runtime source ownership or invocation capabilities.
    pub fn into_compiler_components(self) -> (Bytecode, FunctionRegistry, VmAssemblyLayout) {
        (self.bytecode, self.registry, self.layout)
    }

    /// Validated code and class declarations retained by this admitted unit.
    pub fn bytecode(&self) -> &Bytecode {
        &self.bytecode
    }

    /// Registry-local function admitted by the manifest's immutable origin.
    pub fn entrypoint_function(&self) -> Option<runmat_hir::FunctionId> {
        match &self.entrypoint {
            entrypoint::AdmittedEntrypoint::Function { local_function, .. } => {
                Some(*local_function)
            }
            entrypoint::AdmittedEntrypoint::Script { .. }
            | entrypoint::AdmittedEntrypoint::DeclarationOnly { .. } => None,
        }
    }

    pub fn envelope(&self) -> &ExecutableUnitEnvelope {
        &self.envelope
    }

    pub fn admitted_source_map(&self) -> &runmat_execution::ExecutableSourceMapV2 {
        &self.source_map
    }

    pub fn canonical_v3(&self) -> &Arc<[u8]> {
        &self.canonical_v3
    }

    pub fn registry(&self) -> &FunctionRegistry {
        &self.registry
    }

    pub fn static_imports(&self) -> &[runmat_execution::executable::ExecutableStaticImport] {
        &self.static_imports
    }

    pub fn linked_native_imports(
        &self,
    ) -> &[runmat_execution::executable::LinkedNativeStaticImport] {
        &self.linked_native_imports
    }

    pub fn fingerprint_imports(&self) -> Vec<runmat_execution::executable::ExecutableStaticImport> {
        self.static_imports
            .iter()
            .copied()
            .chain(self.linked_native_imports.iter().copied().map(
                runmat_execution::executable::LinkedNativeStaticImport::fingerprint_projection,
            ))
            .collect()
    }

    /// Canonical per-origin definition fingerprints for this admitted unit.
    /// Portable source positions are resolved through this unit's validated
    /// source map and cannot be confused with immutable source identity.
    pub fn retained_callable_origin_fingerprints(
        &self,
    ) -> Result<
        std::collections::HashMap<runmat_execution::FunctionBindingOrigin, String>,
        crate::RetainedCallableStageError,
    > {
        crate::bytecode::program::retained_artifacts::admitted_callable_origin_fingerprints_with_imports(
            &self.registry,
            &self.source_map,
            &self.fingerprint_imports(),
        )
    }

    pub fn admitted_semantic_body_digests(
        &self,
    ) -> Result<
        std::collections::HashMap<
            runmat_execution::FunctionBindingOrigin,
            runmat_execution::executable::SelectedBodySemanticDigest,
        >,
        crate::RetainedCallableStageError,
    > {
        crate::bytecode::program::retained_artifacts::admitted_semantic_body_digests(
            &self.registry,
            &self.source_map,
            &self.fingerprint_imports(),
        )
    }

    /// Resolve the manifest entrypoint to the exact immutable definition
    /// origin admitted with this unit. A display name or a matching numeric
    /// ordinal alone is not executable authority.
    pub fn entrypoint_origin(
        &self,
    ) -> Result<runmat_execution::FunctionBindingOrigin, ExecutableUnitAdmissionError> {
        match &self.entrypoint {
            entrypoint::AdmittedEntrypoint::Function { origin, .. }
            | entrypoint::AdmittedEntrypoint::Script { origin } => Ok(*origin),
            entrypoint::AdmittedEntrypoint::DeclarationOnly { .. } => {
                Err(ExecutableUnitAdmissionError::SourceBinding(
                    "declaration-only product has no callable entrypoint origin".into(),
                ))
            }
        }
    }

    pub fn declaration_class(&self) -> Option<&runmat_types::ClassIdentity> {
        match &self.entrypoint {
            entrypoint::AdmittedEntrypoint::DeclarationOnly { class } => Some(class),
            entrypoint::AdmittedEntrypoint::Function { .. }
            | entrypoint::AdmittedEntrypoint::Script { .. } => None,
        }
    }

    pub fn bind_runtime_sources(
        self,
        runtime: runmat_runtime::context::RuntimeContext,
    ) -> Result<RuntimeBoundExecutableUnit, ExecutableUnitAdmissionError> {
        self.bind_runtime_sources_with_optional_records(runtime, None, None, None)
            .map(|(unit, _)| unit)
    }

    /// Bind the exact admitted V3 and its matching unit-owned foreign bundle
    /// under one issued source owner. A declaration-only product has no body
    /// to carry the returned checked receipt, so its selected class product
    /// retains the receipt for the duration of graph execution.
    pub fn bind_runtime_sources_with_bundle(
        self,
        runtime: runmat_runtime::context::RuntimeContext,
        bundle: Option<runmat_execution_artifact::ExecutionBundle>,
        limits: runmat_execution_artifact::archive::ArchiveLimits,
    ) -> Result<
        (
            RuntimeBoundExecutableUnit,
            Option<std::rc::Rc<crate::SelectedUnitInteropReceipt>>,
        ),
        ExecutableUnitAdmissionError,
    > {
        self.bind_runtime_sources_with_optional_records(runtime, None, bundle, Some(limits))
    }

    /// Bind an admitted portable unit to the originating host's captured
    /// source records in one issuance. Records are checked against the
    /// authenticated portable map; host display paths do not enter its hash.
    pub fn bind_runtime_sources_with_records(
        self,
        runtime: runmat_runtime::context::RuntimeContext,
        records: Vec<runmat_runtime::source_context::ProgramSourceRecord>,
    ) -> Result<RuntimeBoundExecutableUnit, ExecutableUnitAdmissionError> {
        self.bind_runtime_sources_with_optional_records(runtime, Some(records), None, None)
            .map(|(unit, _)| unit)
    }

    fn bind_runtime_sources_with_optional_records(
        self,
        runtime: runmat_runtime::context::RuntimeContext,
        records: Option<Vec<runmat_runtime::source_context::ProgramSourceRecord>>,
        bundle: Option<runmat_execution_artifact::ExecutionBundle>,
        limits: Option<runmat_execution_artifact::archive::ArchiveLimits>,
    ) -> Result<
        (
            RuntimeBoundExecutableUnit,
            Option<std::rc::Rc<crate::SelectedUnitInteropReceipt>>,
        ),
        ExecutableUnitAdmissionError,
    > {
        let unit = self.bind_sources(runtime, records, bundle.is_some())?;
        let receipt = if unit.declares_interop || bundle.is_some() {
            SelectedUnitInteropReceipt::from_bundle(
                bundle,
                unit.canonical_v3()
                    .expect("bound admitted unit has canonical code"),
                unit.selected_source_owner()
                    .expect("bound admitted unit has an owner"),
                limits.unwrap_or_default(),
            )
            .map_err(ExecutableUnitAdmissionError::SourceBinding)?
        } else {
            None
        };
        Ok((unit, receipt))
    }

    /// Bind dynamic sources and authenticate any foreign material against the
    /// new owner before exposing the unit to retained-callable staging.
    pub fn bind_dynamic_callable(
        self,
        runtime: runmat_runtime::context::RuntimeContext,
        records: Vec<runmat_runtime::source_context::ProgramSourceRecord>,
        dynamic_admission: crate::DynamicEvalAdmissionPort,
        issue: impl FnOnce(
            Arc<[u8]>,
            &runmat_runtime::source_context::SelectedProgramSourceOwner,
        ) -> Result<
            (
                runmat_execution::Digest,
                std::rc::Rc<SelectedUnitInteropReceipt>,
            ),
            String,
        >,
    ) -> Result<RuntimeBoundExecutableUnit, ExecutableUnitAdmissionError> {
        let mut unit = self.bind_sources(runtime, Some(records), false)?;
        let foreign = if unit.declares_interop {
            Some(
                issue(
                    Arc::clone(
                        unit.canonical_v3()
                            .expect("bound admitted unit has canonical code"),
                    ),
                    unit.selected_source_owner()
                        .expect("bound admitted unit has an owner"),
                )
                .map_err(ExecutableUnitAdmissionError::SourceBinding)?,
            )
        } else {
            None
        };
        unit.attach_selected_product(foreign, Some(dynamic_admission))
            .map_err(ExecutableUnitAdmissionError::SourceBinding)?;
        Ok(unit)
    }

    fn bind_sources(
        mut self,
        runtime: runmat_runtime::context::RuntimeContext,
        records: Option<Vec<runmat_runtime::source_context::ProgramSourceRecord>>,
        has_bundle: bool,
    ) -> Result<RuntimeBoundExecutableUnit, ExecutableUnitAdmissionError> {
        let staged_ordered_code = if self.registry.artifact_revision
            >= crate::InstructionWireRevision::OrderedInputs
        {
            if self.envelope.manifest.interop != runmat_types::InteropManifest::empty()
                || has_bundle
            {
                return Err(ExecutableUnitAdmissionError::SourceBinding(
                    "staged ordered compiler products do not yet admit a foreign archive".into(),
                ));
            }
            Some(
                crate::SelectedExecutableCode::from_admitted(&self)
                    .map_err(ExecutableUnitAdmissionError::SourceBinding)?,
            )
        } else {
            None
        };
        let runtime = super::unit_sources::bind_unit_sources(
            &self.envelope,
            &self.source_map,
            &mut self.bytecode,
            &mut self.registry,
            runtime,
            records,
        )
        .map_err(ExecutableUnitAdmissionError::SourceBinding)?;
        let source_owner = runmat_runtime::source_context::SelectedProgramSourceOwner::capture(
            &runtime,
            &self.source_map,
        )
        .map_err(|error| ExecutableUnitAdmissionError::SourceBinding(error.to_string()))?;
        let interop = &self.envelope.manifest.interop;
        let has_interop = !interop.foreign_types.is_empty()
            || !interop.adapters.is_empty()
            || !interop.adapter_contracts.is_empty();
        let program = self
            .envelope
            .manifest
            .identity
            .program
            .identity_digest()
            .map_err(|error| ExecutableUnitAdmissionError::SourceBinding(error.to_string()))?;
        let ids = self.registry.functions.keys().copied().collect::<Vec<_>>();
        self.registry
            .attach_selected_program_source_owner(ids, program, &source_owner)
            .map_err(|error| ExecutableUnitAdmissionError::SourceBinding(error.into()))?;
        for (id, selected) in &self.registry.functions {
            if let Some(bound) = self.bytecode.bound_functions.get_mut(id) {
                if bound.binding_origin == selected.binding_origin
                    && bound.source_id == selected.source_id
                    && std::sync::Arc::ptr_eq(&bound.definition_owner, &selected.definition_owner)
                {
                    bound.selected_source_owner = selected.selected_source_owner.clone();
                }
            }
        }
        self.bytecode.function_registry = self.registry.clone();
        self.bytecode.layout = Some(self.layout.clone());
        let entrypoint = match self.entrypoint {
            entrypoint::AdmittedEntrypoint::Function { local_function, .. } => {
                RuntimeBoundEntrypoint::Function(local_function)
            }
            entrypoint::AdmittedEntrypoint::Script { origin } => {
                RuntimeBoundEntrypoint::Script(origin)
            }
            entrypoint::AdmittedEntrypoint::DeclarationOnly { class } => {
                RuntimeBoundEntrypoint::DeclarationOnly(class)
            }
        };
        Ok(RuntimeBoundExecutableUnit {
            admission: Some(UnitAdmissionIdentity {
                revision: self.envelope.manifest.identity.program.clone(),
                interop: self.envelope.manifest.interop.clone(),
            }),
            canonical_v3: Some(self.canonical_v3),
            staged_ordered_code,
            selected_source_map: Some(self.source_map),
            selected_source_owner: Some(source_owner),
            bytecode: self.bytecode,
            registry: self.registry,
            layout: self.layout,
            runtime,
            entrypoint,
            static_imports: self.static_imports,
            linked_native_imports: self.linked_native_imports,
            declares_interop: has_interop,
            dynamic_receipt: None,
        })
    }
}

impl RuntimeBoundExecutableUnit {
    /// Pin the checked code/source product on every body before retained
    /// staging remaps those bodies into the destination's retired registry.
    pub fn attach_local_selected_product(&mut self) -> Result<(), String> {
        self.attach_selected_product(None, None)
    }

    fn attach_selected_product(
        &mut self,
        foreign: Option<(
            runmat_execution::Digest,
            std::rc::Rc<SelectedUnitInteropReceipt>,
        )>,
        dynamic_admission: Option<crate::DynamicEvalAdmissionPort>,
    ) -> Result<(), String> {
        let bytes = self
            .canonical_v3
            .as_ref()
            .ok_or("selected unit has no canonical V3 product")?;
        let owner = self
            .selected_source_owner
            .as_ref()
            .ok_or("selected unit has no issued source owner")?;
        if self.declares_interop != foreign.is_some() {
            return Err("dynamic selected foreign unit needs its checked archive receipt".into());
        }
        let product = if let Some(code) = &self.staged_ordered_code {
            crate::SelectedExecutableProduct::bind_admitted_code(
                code.clone(),
                owner.clone(),
                None,
                None,
                dynamic_admission,
            )?
        } else {
            let (basis, receipt) = foreign.unzip();
            crate::SelectedExecutableProduct::admit_with_basis_receipt_and_dynamic_admission(
                Arc::clone(bytes),
                owner.clone(),
                basis,
                receipt,
                dynamic_admission,
            )?
        };
        let receipt = product.interop_receipt().cloned();
        let ids = self.registry.functions.keys().copied().collect::<Vec<_>>();
        self.registry
            .attach_current_selected_executable_product(ids.iter().copied(), product)
            .map_err(|error| error.to_string())?;
        for id in ids {
            let selected = self
                .registry
                .get_current(id)
                .ok_or("selected unit lost its current definition")?;
            if let Some(bound) = self.bytecode.bound_functions.get_mut(&id) {
                if bound.binding_origin != selected.binding_origin
                    || bound.source_id != selected.source_id
                    || !Arc::ptr_eq(&bound.definition_owner, &selected.definition_owner)
                {
                    return Err("selected unit bound body differs from its registry owner".into());
                }
                bound.selected_executable_product = selected.selected_executable_product.clone();
            }
        }
        self.bytecode.function_registry = self.registry.clone();
        self.dynamic_receipt = receipt;
        Ok(())
    }

    pub(crate) fn dynamic_receipt(&self) -> Option<&std::rc::Rc<SelectedUnitInteropReceipt>> {
        self.dynamic_receipt.as_ref()
    }

    pub fn static_imports(&self) -> &[runmat_execution::executable::ExecutableStaticImport] {
        &self.static_imports
    }

    pub fn linked_native_imports(
        &self,
    ) -> &[runmat_execution::executable::LinkedNativeStaticImport] {
        &self.linked_native_imports
    }

    pub fn declares_interop(&self) -> bool {
        self.declares_interop
    }

    pub fn canonical_v3(&self) -> Option<&Arc<[u8]>> {
        self.canonical_v3.as_ref()
    }

    pub fn selected_source_map(&self) -> Option<&runmat_execution::ExecutableSourceMapV2> {
        self.selected_source_map.as_ref()
    }

    pub fn selected_source_owner(
        &self,
    ) -> Option<&runmat_runtime::source_context::SelectedProgramSourceOwner> {
        self.selected_source_owner.as_ref()
    }

    pub fn matches_bound_definition(
        &self,
        origin: runmat_execution::FunctionBindingOrigin,
        lease: &runmat_value::FunctionDefinitionLease,
    ) -> bool {
        let mut bodies = self
            .registry
            .selected_execution_bodies()
            .into_iter()
            .filter(|body| body.binding_origin == Some(origin));
        let Some(body) = bodies.next() else {
            return false;
        };
        bodies.next().is_none() && lease.matches(&body.definition_owner)
    }

    /// Whether a decoded value or an in-flight staged graph still owns any
    /// definition from this source-bearing unit.
    pub fn has_live_definition_owners(&self) -> bool {
        self.registry
            .functions
            .values()
            .any(|body| body.definition_owner.has_handles())
    }

    /// Confirm that this unit's fresh source leases were issued into the
    /// selected destination session. Matching serialized or numeric source
    /// identities are not sufficient authority.
    pub fn validate_runtime_owner(
        &self,
        runtime: &runmat_runtime::context::RuntimeContext,
    ) -> Result<(), &'static str> {
        if self.runtime.local_identity() != runtime.local_identity() {
            return Err("executable unit is bound to a different runtime owner");
        }
        self.bytecode.validate_selected_source_owners(runtime)?;
        self.registry.validate_selected_source_owners(runtime)
    }

    pub fn bytecode(&self) -> &Bytecode {
        &self.bytecode
    }

    pub fn registry(&self) -> &FunctionRegistry {
        &self.registry
    }

    pub fn layout(&self) -> &VmAssemblyLayout {
        &self.layout
    }

    pub fn runtime(&self) -> &runmat_runtime::context::RuntimeContext {
        &self.runtime
    }

    /// Exact registry key selected while admitting the function entrypoint.
    pub fn entrypoint_function(&self) -> Option<runmat_hir::FunctionId> {
        match self.entrypoint {
            RuntimeBoundEntrypoint::Function(function) => Some(function),
            RuntimeBoundEntrypoint::Script(_) | RuntimeBoundEntrypoint::DeclarationOnly(_) => None,
            #[cfg(test)]
            RuntimeBoundEntrypoint::Fixture => None,
        }
    }

    pub fn declaration_class(&self) -> Option<&runmat_types::ClassIdentity> {
        match &self.entrypoint {
            RuntimeBoundEntrypoint::DeclarationOnly(class) => Some(class),
            RuntimeBoundEntrypoint::Function(_) | RuntimeBoundEntrypoint::Script(_) => None,
            #[cfg(test)]
            RuntimeBoundEntrypoint::Fixture => None,
        }
    }

    pub fn into_parts(
        self,
    ) -> (
        Bytecode,
        FunctionRegistry,
        VmAssemblyLayout,
        runmat_runtime::context::RuntimeContext,
    ) {
        (self.bytecode, self.registry, self.layout, self.runtime)
    }

    #[cfg(test)]
    pub(crate) fn for_test(
        registry: FunctionRegistry,
        runtime: runmat_runtime::context::RuntimeContext,
    ) -> Self {
        Self {
            canonical_v3: None,
            admission: None,
            staged_ordered_code: None,
            selected_source_map: None,
            selected_source_owner: None,
            bytecode: Bytecode::with_instructions(Vec::new(), 0),
            registry,
            layout: VmAssemblyLayout {
                functions: Default::default(),
                entrypoints: Default::default(),
                storage_bindings: Default::default(),
            },
            runtime,
            entrypoint: RuntimeBoundEntrypoint::Fixture,
            static_imports: Vec::new(),
            linked_native_imports: Vec::new(),
            declares_interop: false,
            dynamic_receipt: None,
        }
    }
}

#[derive(Debug)]
pub enum ExecutableUnitAdmissionError {
    InvalidHeader(runmat_execution::ContractError),
    CompilerRevision(runmat_execution::ContractError),
    ComponentRevisions(String),
    InvalidEnvelope(runmat_execution::ContractError),
    InvalidMir(serde_json::Error),
    InvalidSourceMap(runmat_execution::ContractError),
    MissingComponent(&'static str),
    InvalidBytecode(serde_json::Error),
    DuplicateComponentAuthority,
    InvalidRegistry(serde_json::Error),
    InvalidLayout(serde_json::Error),
    SourceBinding(String),
}

impl ExecutableUnitAdmissionError {
    pub(super) fn worker_message(&self) -> String {
        match self {
            Self::ComponentRevisions(message) | Self::SourceBinding(message) => message.clone(),
            _ => format!("worker rejected {self}"),
        }
    }
}

impl std::fmt::Display for ExecutableUnitAdmissionError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidHeader(error) => {
                write!(formatter, "an invalid executable unit header: {error}")
            }
            Self::CompilerRevision(error) => {
                write!(formatter, "compiler-incompatible executable unit: {error}")
            }
            Self::ComponentRevisions(message) | Self::SourceBinding(message) => {
                formatter.write_str(message)
            }
            Self::InvalidEnvelope(error) => {
                write!(formatter, "an invalid executable unit: {error}")
            }
            Self::InvalidMir(error) => write!(formatter, "invalid executable MIR: {error}"),
            Self::InvalidSourceMap(error) => {
                write!(formatter, "invalid executable source map: {error}")
            }
            Self::MissingComponent(component) => {
                write!(formatter, "executable unit without {component}")
            }
            Self::InvalidBytecode(error) => {
                write!(formatter, "invalid executable bytecode: {error}")
            }
            Self::DuplicateComponentAuthority => {
                formatter.write_str("executable bytecode contains duplicate component authorities")
            }
            Self::InvalidRegistry(error) => {
                write!(formatter, "invalid executable registry: {error}")
            }
            Self::InvalidLayout(error) => {
                write!(formatter, "invalid executable VM layout: {error}")
            }
        }
    }
}

impl std::error::Error for ExecutableUnitAdmissionError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::InvalidHeader(error)
            | Self::CompilerRevision(error)
            | Self::InvalidEnvelope(error)
            | Self::InvalidSourceMap(error) => Some(error),
            Self::InvalidMir(error)
            | Self::InvalidBytecode(error)
            | Self::InvalidRegistry(error)
            | Self::InvalidLayout(error) => Some(error),
            Self::ComponentRevisions(_)
            | Self::MissingComponent(_)
            | Self::DuplicateComponentAuthority
            | Self::SourceBinding(_) => None,
        }
    }
}

struct CompilerFacts {
    envelope: Arc<ExecutableUnitEnvelope>,
    mir: runmat_mir::MirAssembly,
    analysis: runmat_mir::analysis::AnalysisStore,
}

#[derive(Default)]
struct Preparation {
    cached: Option<(Arc<[u8]>, std::rc::Rc<CompilerFacts>)>,
}

thread_local! {
    static PREPARATION: std::cell::RefCell<Option<Preparation>> = const { std::cell::RefCell::new(None) };
}

/// Reuse one product's immutable facts during synchronous preparation only.
/// Only identical bytes reuse a validated envelope. Each admission checks compiler
/// and section support and constructs a fresh registry.
/// Nested preparations and unwinding restore the caller's scope.
pub fn with_product_preparation<T>(prepare: impl FnOnce() -> T) -> T {
    struct Restore(Option<Preparation>);
    impl Drop for Restore {
        fn drop(&mut self) {
            PREPARATION.with(|slot| slot.replace(self.0.take()));
        }
    }
    let _restore = Restore(PREPARATION.with(|slot| slot.replace(Some(Preparation::default()))));
    prepare()
}

fn prepared_facts(bytes: &[u8]) -> Option<(Arc<[u8]>, std::rc::Rc<CompilerFacts>)> {
    PREPARATION.with(|slot| {
        let state = slot.borrow();
        let (canonical, facts) = state.as_ref()?.cached.as_ref()?;
        (std::ptr::eq(canonical.as_ref(), bytes) || canonical.as_ref() == bytes)
            .then(|| (canonical.clone(), facts.clone()))
    })
}

/// Validate and decode one canonical unit without issuing runtime-local source
/// leases or mutating a destination definition registry.
pub fn admit_executable_unit(
    bytes: &[u8],
) -> Result<AdmittedExecutableUnit, ExecutableUnitAdmissionError> {
    let prepared = prepared_facts(bytes);
    let envelope = match &prepared {
        Some((_, facts)) => {
            // The canonical input was compared byte for byte. Read the header
            // from the decoded envelope without scanning all payloads again.
            facts
                .envelope
                .manifest
                .identity
                .program
                .validate_current_compiler()
                .map_err(ExecutableUnitAdmissionError::CompilerRevision)?;
            facts.envelope.clone()
        }
        None => {
            // Reject unsupported inputs before allocating decoded components.
            let admission = ExecutableUnitEnvelope::admission(bytes)
                .map_err(ExecutableUnitAdmissionError::InvalidHeader)?;
            admission
                .identity
                .program
                .validate_current_compiler()
                .map_err(ExecutableUnitAdmissionError::CompilerRevision)?;
            super::executable_wire_revision(&admission.revisions)
                .map_err(ExecutableUnitAdmissionError::ComponentRevisions)?;
            Arc::new(
                ExecutableUnitEnvelope::from_canonical_bytes(bytes)
                    .map_err(ExecutableUnitAdmissionError::InvalidEnvelope)?,
            )
        }
    };
    let supported_sections = runmat_execution::ExecutableSectionSupport::known([
        runmat_execution::executable::KnownExecutableSection::StaticImports,
        runmat_execution::executable::KnownExecutableSection::LinkedNativeImports,
    ])
    .map_err(ExecutableUnitAdmissionError::InvalidEnvelope)?;
    envelope
        .manifest
        .validate_for(&supported_sections)
        .map_err(ExecutableUnitAdmissionError::InvalidEnvelope)?;
    let wire_revision = super::executable_wire_revision(&envelope.manifest.revisions)
        .map_err(ExecutableUnitAdmissionError::ComponentRevisions)?;
    let has_ordered_inputs = wire_revision >= crate::InstructionWireRevision::OrderedInputs;
    let (canonical_v3, facts) = if let Some(pair) = prepared {
        pair
    } else {
        let mir_payload = envelope
            .component(ExecutableComponentKind::Mir)
            .ok_or(ExecutableUnitAdmissionError::MissingComponent("MIR"))?;
        let mir: runmat_mir::MirAssembly = serde_json::from_slice(&mir_payload.bytes)
            .map_err(ExecutableUnitAdmissionError::InvalidMir)?;

        if has_ordered_inputs {
            ordered_inputs::verify_encoding("MIR", &mir, &mir_payload.bytes)
                .map_err(ExecutableUnitAdmissionError::SourceBinding)?;
        } else {
            mir.verify_legacy_function_inputs()
                .map_err(ExecutableUnitAdmissionError::ComponentRevisions)?;
        }
        let analysis_payload = envelope
            .component(ExecutableComponentKind::Analysis)
            .ok_or(ExecutableUnitAdmissionError::MissingComponent("analysis"))?;
        let analysis: runmat_mir::analysis::AnalysisStore =
            serde_json::from_slice(&analysis_payload.bytes).map_err(|error| {
                ExecutableUnitAdmissionError::SourceBinding(format!(
                    "invalid analysis component: {error}"
                ))
            })?;
        analysis.revision.validate_current().map_err(|error| {
            ExecutableUnitAdmissionError::SourceBinding(format!(
                "invalid analysis revision: {error}"
            ))
        })?;
        (
            Arc::<[u8]>::from(bytes),
            std::rc::Rc::new(CompilerFacts {
                envelope: envelope.clone(),
                mir,
                analysis,
            }),
        )
    };
    let CompilerFacts { mir, analysis, .. } = facts.as_ref();
    let bytecode_payload = envelope
        .component(ExecutableComponentKind::Bytecode)
        .ok_or(ExecutableUnitAdmissionError::MissingComponent("bytecode"))?;
    let mut bytecode: Bytecode = serde_json::from_slice(&bytecode_payload.bytes)
        .map_err(ExecutableUnitAdmissionError::InvalidBytecode)?;
    wire_revision
        .validate_bytecode(&bytecode)
        .map_err(|message| ExecutableUnitAdmissionError::ComponentRevisions(message.into()))?;
    bytecode.artifact_revision = wire_revision;
    bytecode.function_registry.artifact_revision = wire_revision;
    if !bytecode.bound_functions.is_empty()
        || !bytecode.function_registry.functions.is_empty()
        || bytecode.layout.is_some()
    {
        return Err(ExecutableUnitAdmissionError::DuplicateComponentAuthority);
    }
    let registry_payload = envelope
        .component(ExecutableComponentKind::FunctionRegistry)
        .ok_or(ExecutableUnitAdmissionError::MissingComponent(
            "function registry",
        ))?;
    let mut registry: FunctionRegistry = serde_json::from_slice(&registry_payload.bytes)
        .map_err(ExecutableUnitAdmissionError::InvalidRegistry)?;
    wire_revision
        .validate_registry(&registry)
        .map_err(|message| ExecutableUnitAdmissionError::ComponentRevisions(message.into()))?;
    registry.artifact_revision = wire_revision;
    crate::validate_compiled_parallel_contracts(
        &bytecode,
        &registry,
        &envelope.manifest.parallel,
        None,
    )
    .map_err(ExecutableUnitAdmissionError::SourceBinding)?;
    validate_class_method_roles(&bytecode, &registry)?;
    let layout_payload = envelope
        .component(ExecutableComponentKind::VmLayout)
        .ok_or(ExecutableUnitAdmissionError::MissingComponent("VM layout"))?;
    let layout = serde_json::from_slice(&layout_payload.bytes)
        .map_err(ExecutableUnitAdmissionError::InvalidLayout)?;
    if has_ordered_inputs {
        ordered_inputs::verify_encoding("bytecode", &bytecode, &bytecode_payload.bytes)
            .and_then(|_| {
                ordered_inputs::verify_encoding(
                    "function registry",
                    &registry,
                    &registry_payload.bytes,
                )
            })
            .and_then(|_| {
                ordered_inputs::verify_encoding("VM layout", &layout, &layout_payload.bytes)
            })
            .map_err(ExecutableUnitAdmissionError::SourceBinding)?;
    }
    let source_map_payload = envelope
        .component(ExecutableComponentKind::SourceMap)
        .ok_or(ExecutableUnitAdmissionError::MissingComponent("source map"))?;
    let source_map = runmat_execution::ExecutableSourceMapV2::decode(&source_map_payload.bytes)
        .map_err(ExecutableUnitAdmissionError::InvalidSourceMap)?;
    let entrypoint = entrypoint::admit(
        &envelope,
        mir,
        analysis,
        &bytecode,
        &registry,
        &layout,
        &source_map,
    )?;
    let (static_imports, linked_native_imports) =
        static_import::admit(&envelope, &bytecode, &registry)?;
    if has_ordered_inputs {
        ordered_inputs::hydrate(
            &envelope.manifest,
            &source_map,
            mir,
            analysis,
            &layout,
            &mut registry,
        )
        .map_err(ExecutableUnitAdmissionError::SourceBinding)?;
    }
    // The validated MIR, registry and layout share this admitted unit. Wire
    // reconstruction cannot supply a local compiler spawn certificate.
    for body in registry.functions.values_mut() {
        body.spawn_contract = runmat_mir::analysis::function_spawn_safety(mir, body.function)
            .map(crate::bytecode::program::CompilerSpawnContract::issue);
    }
    PREPARATION.with(|slot| {
        if let Some(scope) = slot.borrow_mut().as_mut() {
            scope.cached = Some((canonical_v3.clone(), facts));
        }
    });
    Ok(AdmittedExecutableUnit {
        envelope,
        canonical_v3,
        bytecode,
        registry,
        layout,
        source_map,
        entrypoint,
        static_imports,
        linked_native_imports,
    })
}

/// A sealed class registration may refer to a method body in this unit or to
/// a separately selected dependency. When a body for the typed class/member
/// is local, its role and static mode must agree with the registration before
/// the unit can issue runtime effects. This consistency check does not select
/// a body by display name; selected Graph admission proves the exact method
/// unit, definition lease, and source owner separately.
fn validate_class_method_roles(
    bytecode: &Bytecode,
    registry: &FunctionRegistry,
) -> Result<(), ExecutableUnitAdmissionError> {
    use runmat_types::{ClassIdentity, ClassMethodRole, MethodName};
    use std::collections::HashMap;

    let mut roles = HashMap::<(ClassIdentity, MethodName), (ClassMethodRole, bool)>::new();
    for body in registry.functions.values() {
        let Some(owner) = body.class_method_owner.as_ref() else {
            continue;
        };
        let key = (owner.declaring_class.clone(), owner.method.clone());
        let actual = (owner.role, owner.is_static);
        if roles
            .insert(key, actual)
            .is_some_and(|prior| prior != actual)
        {
            return Err(ExecutableUnitAdmissionError::SourceBinding(
                "class method bodies disagree on their typed role".into(),
            ));
        }
    }
    for instruction in bytecode.instructions.iter().chain(
        registry
            .functions
            .values()
            .flat_map(|body| body.instructions.iter()),
    ) {
        let crate::Instr::RegisterClass { name, methods, .. } = instruction else {
            continue;
        };
        for method in methods {
            let key = (name.clone(), method.name.clone());
            if roles.get(&key).is_some_and(|(role, is_static)| {
                role != &method.role || is_static != &method.is_static
            }) {
                return Err(ExecutableUnitAdmissionError::SourceBinding(
                    "class registration method role or static mode differs from a locally admitted class-method body".into(),
                ));
            }
        }
    }
    Ok(())
}
