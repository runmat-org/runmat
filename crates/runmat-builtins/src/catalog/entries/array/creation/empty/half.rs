use super::contract::{EMPTY_DESCRIPTOR, EMPTY_STATIC_EXTENSIONS};
use crate::*;

pub const HALF_EMPTY_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "half.empty" },
    category: "array/creation",
    documentation: BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some("half.empty"),
        slug: Some("half.empty"),
        summary: "Create an empty half-precision array.",
        description: "Use `half.empty` for a 0-by-0 half array. Pass separate dimensions or a row vector of dimensions to set its shape. At least one dimension must be zero. Negative dimensions become zero; trailing singleton dimensions beyond the second are removed.",
        keywords: &["half precision", "empty array", "array dimensions"],
        related: &["half", "empty", "zeros"],
        examples: &[BuiltinExample {
            id: "shape",
            title: "Create a shaped empty half array",
            program: "H = half.empty(2, 0, 3);",
            display_output: None,
            compatibility: BuiltinExampleCompatibility::Matlab,
            harness: BuiltinExampleHarness::Portable,
            fixture: BuiltinExampleFixture::None,
            requirements: BuiltinExampleRequirements::NONE,
            verification: BuiltinExampleVerification::Assertions {
                source: "assert(isa(H, 'half')); assert(isempty(H)); assert(isequal(size(H), [2 0 3]));",
            },
        }],
        ..BuiltinDocumentation::EMPTY
    },
    descriptor: &EMPTY_DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Complete,
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(
            super::inference::infer_half,
        )),
        compatibility: BuiltinCompatibility::Matlab,
        async_behavior: BuiltinAsyncBehavior::MaySuspend,
        purity: BuiltinPurity::Pure,
        semantic_kind: BuiltinSemanticKind::General,
        workspace_effect: None,
        environment_effect: None,
        effects: &[
            runmat_types::EffectKind::MaySuspend,
            runmat_types::EffectKind::MayThrow,
        ],
        capabilities: &[],
    },
    placement: BuiltinPlacementContract {
        preparation: BuiltinOperandPreparation::RuntimeOwned,
        portability: BuiltinPortability::NativeAndWasm,
        accelerator: BuiltinAcceleratorPolicy::Optional,
        residency: BuiltinResidencyPolicy::Host,
        fusion: BuiltinFusionPolicy::Boundary,
        distributed: BuiltinDistributedPolicy::Unsupported,
    },
    link: BuiltinLinkContract {
        reachability: BuiltinReachability::Always,
        policy: BuiltinLinkPolicy::PortableRuntime,
        execution_stack: runmat_types::ExecutionStackRequirement::Any,
        artifact_dependencies: &[],
    },
    bindings: &REQUIRED_DEFAULT_BINDING,
    extensions: &EMPTY_STATIC_EXTENSIONS,
    integer_capabilities: &super::contract::EMPTY_INTEGER_CAPABILITIES,
    integer_audit: None,
    suppress_auto_output: false,
};
