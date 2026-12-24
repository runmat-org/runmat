use crate::*;
use runmat_types::EffectKind;

pub const SPFUN_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "spfun" },
    category: "array/creation",
    documentation: DOCUMENTATION,
    descriptor: &SPFUN_DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Incomplete,
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
        compatibility: BuiltinCompatibility::Matlab,
        async_behavior: BuiltinAsyncBehavior::MaySuspend,
        purity: BuiltinPurity::Impure,
        semantic_kind: BuiltinSemanticKind::General,
        workspace_effect: None,
        environment_effect: None,
        effects: &[
            EffectKind::HostCallback,
            EffectKind::MaySuspend,
            EffectKind::MayThrow,
            EffectKind::Unknown,
        ],
        capabilities: &[],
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
        execution_stack: runmat_types::ExecutionStackRequirement::Any,
        artifact_dependencies: &[],
    },
    bindings: &REQUIRED_DEFAULT_BINDING,
    extensions: &[],
    integer_capabilities: &[],
    integer_audit: None,
    suppress_auto_output: false,
};

const ARG: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "fun",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Function applied once to the nonzero column vector.",
};
const SPFUN_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "Y = spfun(fun,S)",
        inputs: &[
            ARG,
            BuiltinParamDescriptor {
                name: "S",
                description: "Matrix to map.",
                ..ARG
            },
        ],
        outputs: &[BuiltinParamDescriptor {
            name: "Y",
            description: "Sparse result.",
            ..ARG
        }],
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[BuiltinErrorDescriptor {
        code: "RM.SPFUN.INVALID_INPUT",
        identifier: Some("RunMat:spfun:InvalidInput"),
        when: "Invalid function or matrix.",
        message: "spfun: invalid input",
    }],
};
const DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("spfun"),
    slug: Some("spfun"),
    summary: "Apply a function to nonzero entries.",
    description: "Use spfun(fun,S) to transform nonzero values while preserving the matrix dimensions.",
    keywords: &["spfun", "sparse"],
    related: &["nonzeros", "sparse"],
    sections: &[BuiltinDocumentationSection {
        heading: "Function input",
        paragraphs: &["The function receives a column vector and must return a column of the same length. Zero results drop out of the sparse pattern."],
    }],
    examples: &[BuiltinExample {
        id: "map",
        title: "Keep implicit zeros",
        program: "Y = spfun(@exp,sparse([1 0;0 2]));",
        display_output: None,
        compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::Portable,
        fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions {
            source: "assert(issparse(Y) && nnz(Y)==2 && abs(Y(1,1)-exp(1))<1e-12);",
        },
    }],
    example_exemption: None,
    faqs: &[],
    links: &[],
    media: &[],
    evidence: BuiltinDocumentationEvidence {
        implementation: &[BuiltinDocumentationLink {
            label: "Sparse mapping",
            target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/array/creation/sparse/mod.rs"),
        }],
        verification: &[BuiltinEvidenceReference {
            kind: BuiltinEvidenceKind::UnitTest,
            label: "Complex nonzero values",
            location: "crates/runmat-runtime/src/builtins/array/creation/sparse/mod.rs",
        }],
        notes: &[],
    },
    introduced: None,
    status: Some(BuiltinDocumentationStatus::Stable),
};

fn infer(
    request: &runmat_types::CallRequest,
    entry: &BuiltinCatalogEntry,
) -> runmat_types::CallInference {
    use crate::catalog::inference::{argument_error, finish_fixed};
    use runmat_types::{DynamicReason, ResidencyFact, StorageFact, ValueFact};
    let mut result = ValueFact::unknown(DynamicReason::RuntimeValue);
    if let Some(x) = request.arguments.get(1) {
        result.shape = x.shape.clone();
    }
    result.storage = StorageFact::Sparse;
    result.residency = ResidencyFact::Host;
    let errors = if request.arguments.len() != 2 {
        vec![argument_error(
            "RM.SPFUN.INVALID_INPUT",
            "Expected a function and a matrix",
            0,
        )]
    } else {
        vec![]
    };
    finish_fixed(entry, request, result, errors)
}

pub(super) const ENTRIES: &[&crate::BuiltinCatalogEntry] = &[
    &SPFUN_CATALOG_ENTRY,
];
