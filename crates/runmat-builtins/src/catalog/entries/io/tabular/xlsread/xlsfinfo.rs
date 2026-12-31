use crate::catalog::entries::io::text_admission::{input, reject, Role};
use crate::*;
use runmat_types::{CapabilityRequirement, EffectKind, ExecutionStackRequirement};

pub const XLSFINFO_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: crate::BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "xlsfinfo" },
    category: "io/tabular",
    documentation: DOCUMENTATION,
    descriptor: &XLSFINFO_DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Incomplete,
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
        compatibility: BuiltinCompatibility::Matlab,
        async_behavior: BuiltinAsyncBehavior::MaySuspend,
        purity: BuiltinPurity::DeterministicReadOnly,
        semantic_kind: BuiltinSemanticKind::Filesystem,
        workspace_effect: None,
        environment_effect: None,
        effects: &[
            EffectKind::EnvironmentRead,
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
        residency: BuiltinResidencyPolicy::Host,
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

fn infer(
    request: &runmat_types::CallRequest,
    entry: &BuiltinCatalogEntry,
) -> runmat_types::CallInference {
    use runmat_types::*;
    let mut diagnostics = Vec::new();
    if request.arguments.len() != 1 {
        reject(&mut diagnostics, 0, "xlsfinfo requires a filename");
    }
    input(request, 0, Role::Scalar, &mut diagnostics);
    let text = ValueFact::proven(
        ValueKindFact::Character,
        ShapeFact::from(vec![None, None]),
        StorageFact::Dense,
    );
    let names = ValueFact::proven(
        ValueKindFact::Cell(CellFact {
            element: Box::new(text.clone()),
            elements: Vec::new(),
            elements_complete: false,
        }),
        ShapeFact::from(vec![Some(1), None]),
        StorageFact::Dense,
    );
    let mut contract = CallContract::fixed(vec![
        text,
        names,
        ValueFact::proven(
            ValueKindFact::Character,
            ShapeFact::from(vec![Some(0), Some(0)]),
            StorageFact::Dense,
        ),
    ]);
    contract.effects = entry.contract.effect_set();
    contract.capabilities = entry.contract.capability_set();
    let mut result = infer_call(&contract, request);
    result.diagnostics.extend(diagnostics);
    result
}
const XLSFINFO_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "[status, sheets, xlFormat] = xlsfinfo(filename)",
        inputs: &[BuiltinParamDescriptor {
            name: "filename",
            ty: BuiltinParamType::StringScalar,
            arity: BuiltinParamArity::Required,
            default: None,
            description: "Workbook path.",
        }],
        outputs: &[
            result("status", "Workbook description or empty text."),
            result("sheets", "Row cell array of worksheet names."),
            result("xlFormat", "Empty text without Excel automation."),
        ],
    }],
    output_mode: BuiltinOutputMode::ByRequestedOutputCount,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[BuiltinErrorDescriptor {
        code: "RM.XLSFINFO.READ",
        identifier: Some("RunMat:xlsfinfo:ReadFailed"),
        when: "The filename is invalid or inaccessible.",
        message: "xlsfinfo: unable to read workbook",
    }],
};

const fn result(name: &'static str, description: &'static str) -> BuiltinParamDescriptor {
    BuiltinParamDescriptor {
        name,
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description,
    }
}
const DOCUMENTATION:BuiltinDocumentation=BuiltinDocumentation{
 authority:BuiltinDocumentationAuthority::Catalog,title:Some("xlsfinfo"),slug:Some("xlsfinfo"),summary:"Inspect workbook type and worksheet names.",
 description:"xlsfinfo returns a description and a row cell array of worksheet names in workbook order. RunMat reads workbook metadata without Excel automation, so the third output is empty. Use sheetnames for a string column.",
 keywords:&["spreadsheet","worksheet"],related:&["xlsread","readtable"],
 sections:&[],
 examples:&[BuiltinExample{id:"named-sheet",title:"Read a worksheet name",program:"xlswrite('data.xlsx', [1 2], 'Samples'); [status, names, fmt] = xlsfinfo('data.xlsx');",display_output:None,compatibility:BuiltinExampleCompatibility::Matlab,harness:BuiltinExampleHarness::NativeFilesystem,fixture:BuiltinExampleFixture::None,requirements:BuiltinExampleRequirements::NONE,verification:BuiltinExampleVerification::Assertions{source:"assert(~isempty(status) && any(strcmp(names, 'Samples')) && isempty(fmt));"}}],
 example_exemption:None,faqs:&[],links:&[BuiltinDocumentationLink{label:"xlsread",target:BuiltinDocumentationLinkTarget::Builtin("xlsread")}],media:&[],
 evidence:BuiltinDocumentationEvidence{implementation:&[BuiltinDocumentationLink{label:"Workbook reader",target:BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/io/tabular/xlsread.rs")}],verification:&[BuiltinEvidenceReference{kind:BuiltinEvidenceKind::UnitTest,label:"Named worksheet",location:"builtins::io::tabular::xlsread::tests::xlsfinfo_returns_legacy_text_and_names"}],notes:&[]},
 introduced:None,status:Some(BuiltinDocumentationStatus::Stable),
};
