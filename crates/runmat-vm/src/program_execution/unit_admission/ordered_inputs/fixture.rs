use crate::{Bytecode, FunctionRegistry, InstructionWireRevision, VmAssemblyLayout};
use runmat_execution::{
    Digest, ExecutableComponentDescriptor, ExecutableComponentKind as Kind,
    ExecutableComponentPayload, ExecutableComponentRevisions, ExecutableEntrypointKind,
    ExecutableIdentity, ExecutableSourceMapV2, ExecutableSourceRecordV2, ExecutableUnitEnvelope,
    ExecutableUnitManifest, FunctionBindingOrigin, ProgramEnvironment, ProgramRevision,
};
use runmat_mir::{analysis::AnalysisStore, MirAssembly};
use runmat_types::{FunctionId, ProgramSourceId};

pub(crate) const SOURCE_PATH: &str = "selected.m";

pub(crate) fn admit(
    bytes: &[u8],
) -> Result<super::super::AdmittedExecutableUnit, super::super::ExecutableUnitAdmissionError> {
    super::super::admit_selected_compiler_unit(bytes)
}

pub(crate) fn json(value: &impl serde::Serialize) -> Vec<u8> {
    serde_json::to_vec(&serde_json::to_value(value).unwrap()).unwrap()
}

pub(crate) fn claim_region(
    function: runmat_types::ProgramFunctionId,
) -> runmat_types::RegionContract {
    use runmat_types::{
        ProgramPointId, ProgramSpan, RegionContract, RegionId, RegionProvenance,
        REGION_CONTRACT_SCHEMA_VERSION,
    };
    RegionContract {
        schema_version: REGION_CONTRACT_SCHEMA_VERSION,
        id: RegionId {
            function,
            ordinal: 0,
        },
        source: ProgramSourceId(0),
        span: ProgramSpan { start: 0, end: 1 },
        entry: ProgramPointId {
            function,
            block: 0,
            position: 0,
        },
        exits: Vec::new(),
        live_in: Vec::new(),
        live_out: Vec::new(),
        value_facts: Vec::new(),
        effects: Default::default(),
        capabilities: Default::default(),
        guards: Vec::new(),
        provenance: RegionProvenance::Inferred,
    }
}

pub(crate) struct OrderedFixture<'a> {
    pub source: &'a str,
    pub entry: FunctionId,
    pub analysis: &'a AnalysisStore,
    pub layout: &'a VmAssemblyLayout,
}

impl OrderedFixture<'_> {
    pub(crate) fn program(&self) -> ProgramRevision {
        let catalog = Digest::from_bytes(self.analysis.revision.catalog_fingerprint);
        ProgramRevision::new(
            Digest::sha256(b"ordered VM fixture graph"),
            Digest::sha256(self.source.as_bytes()),
            ProgramEnvironment::new(
                runmat_execution::schema::PROGRAM_SEMANTIC_SCHEMA_V2,
                runmat_execution::schema::PROGRAM_COMPILER_SCHEMA_V2,
                Digest::sha256(b"ordered VM fixture runtime"),
                catalog,
                "matlab",
            )
            .unwrap(),
        )
        .unwrap()
    }

    pub(crate) fn envelope(
        &self,
        mir: &MirAssembly,
        registry: &FunctionRegistry,
        instruction: InstructionWireRevision,
    ) -> ExecutableUnitEnvelope {
        let program = self.program();
        let owner = "ordered-vm-fixture";
        let digest = Digest::sha256(self.source.as_bytes());
        let (mir_schema, vm_layout_schema) = instruction.executable_layout_schemas();
        let parallel = runmat_types::ParallelManifest::empty();
        let interop = runmat_types::InteropManifest::empty();
        let source_map = ExecutableSourceMapV2::new(vec![ExecutableSourceRecordV2 {
            source_id: ProgramSourceId(0),
            owner_identity: owner.into(),
            relative_path: SOURCE_PATH.into(),
            content_revision: digest,
            display_name: SOURCE_PATH.into(),
            text: self.source.into(),
        }])
        .unwrap();
        let body = registry.get_current(self.entry).unwrap();
        assert_eq!(
            body.binding_origin,
            Some(FunctionBindingOrigin::from_revision(&program, body.portable_function).unwrap())
        );
        let revisions = ExecutableComponentRevisions {
            catalog_schema: self.analysis.revision.catalog_schema.try_into().unwrap(),
            catalog_fingerprint: *program.catalog_fingerprint(),
            contract_schema: runmat_types::RUNMAT_TYPES_SCHEMA.major,
            contract_fingerprint: Digest::sha256(b"ordered fixture types contract"),
            analysis_schema: self.analysis.revision.schema_version,
            mir_schema,
            bytecode_schema: instruction.bytecode_schema(),
            vm_layout_schema,
            function_registry_schema: instruction.function_registry_schema(),
            source_map_schema: 2,
            region_schema: runmat_types::REGION_CONTRACT_SCHEMA_VERSION,
            interop_schema: interop.schema_version,
            parallel_schema: parallel.schema_version,
        };
        let parts = [
            (Kind::Mir, mir_schema, json(mir)),
            (
                Kind::Analysis,
                revisions.analysis_schema,
                self.analysis.canonical_bytes().unwrap(),
            ),
            (
                Kind::Bytecode,
                revisions.bytecode_schema,
                json(&Bytecode::with_instructions(vec![crate::Instr::Return], 0)),
            ),
            (Kind::VmLayout, vm_layout_schema, json(self.layout)),
            (
                Kind::FunctionRegistry,
                revisions.function_registry_schema,
                json(registry),
            ),
            (
                Kind::SourceMap,
                revisions.source_map_schema,
                json(&source_map),
            ),
        ];
        let components = parts
            .iter()
            .map(|(kind, revision, bytes)| {
                ExecutableComponentDescriptor::from_payload(*kind, *revision, bytes).unwrap()
            })
            .collect();
        let payloads = parts
            .into_iter()
            .map(|(kind, _, bytes)| ExecutableComponentPayload::new(kind, bytes).unwrap())
            .collect();
        ExecutableUnitEnvelope::new(
            ExecutableUnitManifest {
                schema_version: runmat_execution::EXECUTABLE_UNIT_SCHEMA_VERSION,
                identity: ExecutableIdentity {
                    program,
                    root_package: owner.into(),
                    entrypoint: body.display_name.clone(),
                    entrypoint_kind: ExecutableEntrypointKind::Function,
                    entrypoint_function: Some(body.portable_function),
                    declaration_class: None,
                    source_digest: digest,
                },
                revisions,
                components,
                dependencies: vec![],
                capabilities: body.capabilities.clone(),
                regions: vec![],
                interop,
                parallel,
                optional_sections: vec![],
            },
            payloads,
        )
        .unwrap()
    }
}
