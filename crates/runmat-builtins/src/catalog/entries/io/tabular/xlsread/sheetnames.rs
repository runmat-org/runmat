use crate::catalog::entries::io::text_admission::{finish, input, reject, Role};
use crate::*;
use runmat_types::{CapabilityRequirement, EffectKind, ExecutionStackRequirement};

pub const SHEETNAMES_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: crate::BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "sheetnames" },
    category: "io/tabular",
    documentation: DOCUMENTATION,
    descriptor: &SHEETNAMES_DESCRIPTOR,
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
        reject(&mut diagnostics, 0, "sheetnames requires a filename");
    }
    input(request, 0, Role::Scalar, &mut diagnostics);
    finish(
        request,
        entry,
        ValueFact::proven(
            ValueKindFact::String,
            ShapeFact::from(vec![None, Some(1)]),
            StorageFact::Dense,
        ),
        diagnostics,
    )
}
const SHEETNAMES_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "names = sheetnames(filename)",
        inputs: &[BuiltinParamDescriptor {
            name: "filename",
            ty: BuiltinParamType::StringScalar,
            arity: BuiltinParamArity::Required,
            default: None,
            description: "Workbook path.",
        }],
        outputs: &[BuiltinParamDescriptor {
            name: "names",
            ty: BuiltinParamType::Any,
            arity: BuiltinParamArity::Required,
            default: None,
            description: "Column string array in workbook order.",
        }],
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[BuiltinErrorDescriptor {
        code: "RM.SHEETNAMES.READ",
        identifier: Some("RunMat:sheetnames:ReadFailed"),
        when: "The filename is invalid or inaccessible.",
        message: "sheetnames: unable to read workbook",
    }],
};

const DOCUMENTATION:BuiltinDocumentation=BuiltinDocumentation{
 authority:BuiltinDocumentationAuthority::Catalog,title:Some("sheetnames"),slug:Some("sheetnames"),summary:"List worksheet names in workbook order.",
 description:"sheetnames(filename) returns a column string array. If the filename has no extension, RunMat looks for an .xlsx file.",
 keywords:&["spreadsheet","worksheet"],related:&["xlsread","readtable"],
 sections:&[],
 examples:&[BuiltinExample{id:"named-sheet",title:"Read a worksheet name",program:"xlswrite('data.xlsx', [1 2], 'Samples'); names = sheetnames('data.xlsx');",display_output:None,compatibility:BuiltinExampleCompatibility::Matlab,harness:BuiltinExampleHarness::NativeFilesystem,fixture:BuiltinExampleFixture::None,requirements:BuiltinExampleRequirements::NONE,verification:BuiltinExampleVerification::Assertions{source:"assert(any(names == \"Samples\"));"}}],
 example_exemption:None,faqs:&[],links:&[BuiltinDocumentationLink{label:"xlsread",target:BuiltinDocumentationLinkTarget::Builtin("xlsread")}],media:&[],
 evidence:BuiltinDocumentationEvidence{implementation:&[BuiltinDocumentationLink{label:"Workbook reader",target:BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/io/tabular/xlsread.rs")}],verification:&[BuiltinEvidenceReference{kind:BuiltinEvidenceKind::UnitTest,label:"Named worksheet",location:"builtins::io::tabular::xlsread::tests::xlsread_accepts_sheet_and_range"}],notes:&[]},
 introduced:None,status:Some(BuiltinDocumentationStatus::Stable),
};
