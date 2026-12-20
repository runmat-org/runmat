use crate::catalog::inference::argument_error;
use crate::*;
use runmat_types::*;

pub const FSCANF_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: crate::BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "fscanf" },
    category: "io/filetext",
    documentation: DOCUMENTATION,
    descriptor: &FSCANF_DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Incomplete,
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
        compatibility: BuiltinCompatibility::Matlab,
        async_behavior: BuiltinAsyncBehavior::MaySuspend,
        purity: BuiltinPurity::Impure,
        semantic_kind: BuiltinSemanticKind::Filesystem,
        workspace_effect: None,
        environment_effect: None,
        effects: &[
            EffectKind::EnvironmentRead,
            EffectKind::EnvironmentWrite,
            EffectKind::FilesystemRead,
            EffectKind::MaySuspend,
            EffectKind::MayThrow,
        ],
        capabilities: &[CapabilityRequirement::Filesystem],
    },
    placement: BuiltinPlacementContract {
        preparation: BuiltinOperandPreparation::RuntimeOwned,
        portability: BuiltinPortability::NativeAndWasm,
        accelerator: BuiltinAcceleratorPolicy::Forbidden,
        residency: BuiltinResidencyPolicy::GatherToHost,
        fusion: BuiltinFusionPolicy::Boundary,
        distributed: BuiltinDistributedPolicy::Unsupported,
    },
    link: BuiltinLinkContract {
        reachability: BuiltinReachability::Always,
        policy: BuiltinLinkPolicy::PortableRuntime,
        execution_stack: ExecutionStackRequirement::Any,
        artifact_dependencies: &[],
    },
    bindings: &REQUIRED_DEFAULT_BINDING,
    extensions: &[],
    integer_capabilities: &[],
    integer_audit: None,
    suppress_auto_output: false,
};

const FSCANF_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "[A, count] = fscanf(fileID, formatSpec, sizeA)",
        inputs: &[
            BuiltinParamDescriptor {
                name: "fileID",
                ty: BuiltinParamType::NumericScalar,
                arity: BuiltinParamArity::Required,
                default: None,
                description: "Open file identifier.",
            },
            BuiltinParamDescriptor {
                name: "formatSpec",
                ty: BuiltinParamType::Any,
                arity: BuiltinParamArity::Required,
                default: None,
                description: "Text conversion format.",
            },
            BuiltinParamDescriptor {
                name: "sizeA",
                ty: BuiltinParamType::Any,
                arity: BuiltinParamArity::Optional,
                default: None,
                description: "Scalar limit or matrix dimensions.",
            },
        ],
        outputs: &[
            BuiltinParamDescriptor {
                name: "A",
                ty: BuiltinParamType::Any,
                arity: BuiltinParamArity::Required,
                default: None,
                description: "Converted values in column order.",
            },
            BuiltinParamDescriptor {
                name: "count",
                ty: BuiltinParamType::NumericScalar,
                arity: BuiltinParamArity::Optional,
                default: None,
                description: "Number of converted values.",
            },
        ],
    }],
    output_mode: BuiltinOutputMode::ByRequestedOutputCount,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[BuiltinErrorDescriptor {
        code: "RM.FSCANF.INVALID_INPUT",
        identifier: Some("RunMat:fscanf:InvalidInput"),
        when: "Invalid file, format or dimensions.",
        message: "fscanf: invalid input",
    }],
};

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut contract = CallContract::fixed(vec![
        ValueFact::unknown(DynamicReason::RuntimeValue),
        ValueFact::scalar(ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Double,
            domain: NumericDomain::Real,
        })),
    ]);
    contract.effects = entry.contract.effect_set();
    contract.capabilities = entry.contract.capability_set();
    let mut result = infer_call(&contract, request);
    if !(2..=3).contains(&request.arguments.len()) {
        result.diagnostics.push(argument_error(
            "RM-CATALOG-FSCANF-ARITY",
            "fscanf requires a file identifier, format and optional size",
            0,
        ));
    }
    result
}
const DOCUMENTATION:BuiltinDocumentation=BuiltinDocumentation{
 authority:BuiltinDocumentationAuthority::Catalog,
 title:Some("fscanf"),slug:Some("fscanf"),
 summary:"Read formatted values from a text file.",
 description:"`[A,count] = fscanf(fileID,formatSpec,sizeA)` repeats the format until the size limit, a mismatch or the end of the file. The next read begins with the first unconsumed character.",
 keywords:&["file","text","scan"],related:&["fopen","sscanf","frewind"],
 sections:&[BuiltinDocumentationSection{heading:"Output shape",paragraphs:&["A scalar limit bounds the number of values. A two-element size fills the output matrix in column order. The count excludes padding."]}],
 examples:&[BuiltinExample{
 id:"scan-limit",title:"Read two numbers and then the remaining value",
 program:"fid = fopen('values.txt','r');\n[a,n] = fscanf(fid,'%f',2);\nb = fscanf(fid,'%f');\nfclose(fid);",
 display_output:None,compatibility:BuiltinExampleCompatibility::Matlab,harness:BuiltinExampleHarness::NativeFilesystem,
 fixture:BuiltinExampleFixture::Filesystem(BuiltinFilesystemFixture{
 id:BuiltinExampleFixtureId{local_name:"numbers"},root:BuiltinFilesystemRoot::IsolatedWorkspace,
 entries:&[BuiltinFilesystemEntry::File{relative_path:"values.txt",content:BuiltinFixtureContent::Bytes(b"1 2 3")}]}),
 requirements:BuiltinExampleRequirements::NONE,verification:BuiltinExampleVerification::Assertions{source:"assert(isequal(a,[1;2]) && n == 2 && b == 3);"}
 }],
 evidence:BuiltinDocumentationEvidence{
 implementation:&[BuiltinDocumentationLink{label:"File scanner",target:BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/io/filetext/fscanf.rs")}],
 verification:&[BuiltinEvidenceReference{kind:BuiltinEvidenceKind::UnitTest,label:"Consecutive reads and mismatch",location:"builtins::io::filetext::frewind::tests::frewind_rewinds_to_beginning"}],notes:&[]
 },
 status:Some(BuiltinDocumentationStatus::Partial),
 ..BuiltinDocumentation::EMPTY
};
