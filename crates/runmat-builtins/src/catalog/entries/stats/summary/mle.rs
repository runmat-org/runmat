//! Maximum likelihood point-estimate contract.

use crate::*;
use runmat_types::{
    CallInference, CallRequest, EffectKind, ExecutionStackRequirement, NumericClass, NumericDomain,
    NumericFact, ShapeFact, StorageFact, ValueFact, ValueKindFact,
};

const INPUTS: [BuiltinParamDescriptor; 2] = [
    BuiltinParamDescriptor {
        name: "x",
        ty: BuiltinParamType::NumericArray,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "Real dense host double vector of observations.",
    },
    BuiltinParamDescriptor {
        name: "NameValue",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Variadic,
        default: None,
        description: "Supported options: Distribution, Frequency, and Alpha.",
    },
];
const OUTPUTS: [BuiltinParamDescriptor; 1] = [BuiltinParamDescriptor {
    name: "phat",
    ty: BuiltinParamType::NumericArray,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Double row vector of maximum likelihood parameter estimates.",
}];
const SIGNATURES: [BuiltinSignatureDescriptor; 1] = [BuiltinSignatureDescriptor {
    label: "phat = mle(x, Name=Value, ...)",
    inputs: &INPUTS,
    outputs: &OUTPUTS,
}];
const ERRORS: [BuiltinErrorDescriptor; 3] = [
    BuiltinErrorDescriptor {
        code: "RM.MLE.INVALID_ARGUMENT",
        identifier: Some("RunMat:mle:InvalidArgument"),
        when: "An observation, frequency, or supported option is invalid.",
        message: "mle: invalid argument",
    },
    BuiltinErrorDescriptor {
        code: "RM.MLE.NUMERICAL",
        identifier: Some("RunMat:mle:Numerical"),
        when: "The estimates or total frequency exceed the finite double range.",
        message: "mle: numerical failure",
    },
    BuiltinErrorDescriptor {
        code: "RM.MLE.UNSUPPORTED_FORM",
        identifier: Some("RunMat:mle:UnsupportedForm"),
        when: "The requested output, family, or likelihood form is not supported.",
        message: "mle: unsupported form",
    },
];
pub const MLE_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &SIGNATURES,
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &ERRORS,
};

const DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("mle"),
    slug: Some("mle"),
    summary: "Estimate distribution parameters by maximum likelihood.",
    description: "`phat = mle(x)` fits a Normal distribution to a real dense double vector. Use `Distribution` to choose another supported family and `Frequency` to count repeated observations without expanding the sample.",
    keywords: &["mle", "maximum likelihood", "statistics", "distribution", "frequency"],
    related: &["fitdist"],
    sections: &[
        BuiltinDocumentationSection {
            heading: "Point estimates",
            paragraphs: &[
                "Normal returns `[mu sigma]`, with variance divided by the total frequency. Lognormal returns the mean and standard deviation of the logged observations and requires positive values. Exponential returns the mean and requires nonnegative observations and a positive mean. Poisson returns the rate and requires nonnegative integer observations.",
                "Supply one nonnegative integer-valued double frequency per observation. A zero frequency, a NaN observation, or a NaN frequency omits that observation. Retained observations and frequencies must be finite.",
                "Use either `Name=Value` or quoted name-value pairs. `Alpha` must be strictly between zero and one; it does not affect the point estimates.",
            ],
        },
        BuiltinDocumentationSection {
            heading: "Current limits",
            paragraphs: &[
                "RunMat supports one output and requires an unbounded host-memory policy for fitting. Normal and Lognormal fits require a positive estimated scale.",
                "Confidence intervals, single-precision and GPU inputs, censoring (including interval data), truncation, other families, custom likelihood functions, and optimizer controls are not supported.",
            ],
        },
    ],
    examples: &[BuiltinExample {
        id: "example-1",
        title: "Fit a Normal distribution with repeated observations",
        program: "x = [1;3;NaN];\nw = [1;3;2];\np = mle(x, Frequency=w)",
        display_output: None,
        compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::Portable,
        fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions {
            source: "assert(isequal(size(p),[1 2])); assert(abs(p(1)-2.5)<1e-12); assert(abs(p(2)-sqrt(0.75))<1e-12);",
        },
    }],
    example_exemption: None,
    faqs: &[],
    links: &[
        BuiltinDocumentationLink { label: "fitdist", target: BuiltinDocumentationLinkTarget::Builtin("fitdist") },
        BuiltinDocumentationLink { label: "MATLAB R2026a reference", target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/releases/R2026a/stats/mle.html") },
    ],
    media: &[],
    evidence: BuiltinDocumentationEvidence {
        implementation: &[BuiltinDocumentationLink {
            label: "Maximum likelihood point estimates",
            target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/stats/summary/fitted_distribution/mle.rs"),
        }],
        verification: &[BuiltinEvidenceReference {
            kind: BuiltinEvidenceKind::IntegrationTest,
            label: "Compiled point estimates",
            location: "crates/runmat-vm/tests/stats_ml.rs",
        }],
        notes: &[],
    },
    introduced: None,
    status: Some(BuiltinDocumentationStatus::Partial),
};

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let fact = ValueFact::proven(
        ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Double,
            domain: NumericDomain::Real,
        }),
        ShapeFact::from(vec![Some(1), None]),
        StorageFact::Unknown,
    );
    crate::catalog::inference::finish_fixed(entry, request, fact, Vec::new())
}

pub const MLE_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "mle" },
    category: "stats/summary",
    documentation: DOCUMENTATION,
    descriptor: &MLE_DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Incomplete,
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
        compatibility: BuiltinCompatibility::Matlab,
        async_behavior: BuiltinAsyncBehavior::NeverSuspends,
        purity: BuiltinPurity::Pure,
        semantic_kind: BuiltinSemanticKind::General,
        workspace_effect: None,
        environment_effect: None,
        effects: &[EffectKind::MayThrow],
        capabilities: &[],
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

pub(super) const ENTRIES: &[&BuiltinCatalogEntry] = &[&MLE_CATALOG_ENTRY];
