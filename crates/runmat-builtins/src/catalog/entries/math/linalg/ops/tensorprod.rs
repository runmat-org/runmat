use crate::*;
use runmat_types::{EffectKind, ExecutionStackRequirement};

pub const TENSORPROD_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "tensorprod" },
    category: "math/linalg/ops",
    documentation: DOCUMENTATION,
    descriptor: &TENSORPROD_DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Incomplete,
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
        compatibility: BuiltinCompatibility::Matlab,
        async_behavior: BuiltinAsyncBehavior::MaySuspend,
        purity: BuiltinPurity::Impure,
        semantic_kind: BuiltinSemanticKind::General,
        workspace_effect: None,
        environment_effect: None,
        effects: &[EffectKind::MaySuspend, EffectKind::MayThrow],
        capabilities: &[],
    },
    placement: BuiltinPlacementContract {
        preparation: BuiltinOperandPreparation::RuntimeOwned,
        portability: BuiltinPortability::NativeAndWasm,
        accelerator: BuiltinAcceleratorPolicy::Optional,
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

const A: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "A",
    ty: BuiltinParamType::NumericArray,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Left tensor.",
};
const TENSORPROD_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "C = tensorprod(A,B,dimA,dimB)",
        inputs: &[
            A,
            BuiltinParamDescriptor {
                name: "B",
                description: "Right tensor.",
                ..A
            },
            BuiltinParamDescriptor {
                name: "dimensions",
                ty: BuiltinParamType::Any,
                arity: BuiltinParamArity::Variadic,
                description: "Shared axes, two lists of paired axes or all. NumDimensionsA retains trailing singleton axes.",
                ..A
            },
        ],
        outputs: &[BuiltinParamDescriptor {
            name: "C",
            description: "Contracted tensor.",
            ..A
        }],
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[BuiltinErrorDescriptor {
        code: "RM.TENSORPROD.INVALID_INPUT",
        identifier: Some("RunMat:tensorprod:InvalidInput"),
        when: "Incompatible sizes or invalid dimensions.",
        message: "tensorprod: invalid input",
    }],
};
const DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("tensorprod"),
    slug: Some("tensorprod"),
    summary: "Contract paired tensor dimensions.",
    description: "Use tensorprod(A,B) for an outer product. Pass two lists of dimensions to sum products over paired axes.",
    keywords: &["tensorprod", "contraction"],
    related: &["mtimes", "permute"],
    sections: &[BuiltinDocumentationSection {
        heading: "Output shape",
        paragraphs: &["The remaining dimensions of A come first, followed by those of B. Pass 'all' to contract equal-sized inputs to a scalar."],
    }],
    examples: &[BuiltinExample {
        id: "contract",
        title: "Recover a matrix product",
        program: "A = [1 2;3 4]; B = [5;6]; C = tensorprod(A,B,2,1);",
        display_output: None,
        compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::Portable,
        fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions { source: "assert(isequal(C,A*B));" },
    }],
    example_exemption: None,
    faqs: &[],
    links: &[],
    media: &[],
    evidence: BuiltinDocumentationEvidence {
        implementation: &[BuiltinDocumentationLink {
            label: "Contraction",
            target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/math/linalg/ops/tensorprod.rs"),
        }],
        verification: &[BuiltinEvidenceReference {
            kind: BuiltinEvidenceKind::UnitTest,
            label: "Paired axes",
            location: "crates/runmat-runtime/src/builtins/math/linalg/ops/tensorprod.rs",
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
    use runmat_types::{DynamicReason, ShapeFact, ValueFact};
    let mut output = ValueFact::unknown(DynamicReason::RuntimeValue);
    let mut errors = Vec::new();
    match request.arguments.len() {
        2 => {
            if let (Some(mut left), Some(right)) = (
                request.arguments[0].shape.known_dims(),
                request.arguments[1].shape.known_dims(),
            ) {
                left.extend(right);
                while left.len() > 2 && left.last() == Some(&Some(1)) {
                    left.pop();
                }
                output.shape = ShapeFact::from(left);
            }
        }
        3 if request
            .literals
            .literal_string_at(2)
            .is_some_and(|s| s.eq_ignore_ascii_case("all")) =>
        {
            output.shape = ShapeFact::Scalar
        }
        3..=6 => {}
        _ => errors.push(argument_error(
            "RM.TENSORPROD.INVALID_INPUT",
            "Expected two tensors and optional contraction dimensions",
            0,
        )),
    }
    finish_fixed(entry, request, output, errors)
}
