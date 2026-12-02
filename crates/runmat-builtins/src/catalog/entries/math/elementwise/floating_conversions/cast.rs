use crate::catalog::inference::{
    argument_error, finish_fixed, intrinsic_half_fact, is_intrinsic_half, literal_text,
};
use crate::*;
use runmat_types::{
    standard, CallInference, CallRequest, ClassIdentity, DynamicReason, EffectKind,
    ExecutionStackRequirement, NumericClass, NumericDomain, NumericFact, ResidencyFact,
    StorageFact, ValueFact, ValueKindFact,
};

const REFERENCE: BuiltinDocumentationLink = BuiltinDocumentationLink {
    label: "MathWorks R2026a cast reference",
    target: BuiltinDocumentationLinkTarget::External(
        "https://www.mathworks.com/help/matlab/ref/cast.html",
    ),
};

const SOURCE: BuiltinDocumentationLink = BuiltinDocumentationLink {
    label: "cast runtime owner",
    target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/math/elementwise/floating_conversions/cast.rs"),
};

mod descriptor;
mod inference;

use descriptor::DESCRIPTOR;
use inference::infer;

pub const CAST_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "cast" },
    category: "math/elementwise",
    documentation: BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some("cast"),
        slug: Some("cast"),
        summary: "Convert an array to another class, or to the class of a prototype.",
        description: "Use `B = cast(A, newtype)` to convert `A` to the class `newtype`. Use `B = cast(A, \"like\", p)` (or `cast(A, like=p)`) to convert `A` to the class, sparsity, complexity, GPU residency and distribution of `p`.",
        keywords: &["cast", "convert class", "like", "data type"],
        related: &["class", "typecast", "double", "single", "half", "int8", "logical", "char", "gpuArray"],
        sections: &[
            BuiltinDocumentationSection {
                heading: "Converting to a named class",
                paragraphs: &[
                    "`newtype` is one of `\"double\"`, `\"single\"`, `\"half\"`, `\"int8\"`, `\"int16\"`, `\"int32\"`, `\"int64\"`, `\"uint8\"`, `\"uint16\"`, `\"uint32\"`, `\"uint64\"`, `\"logical\"` or `\"char\"`, spelled in lowercase. Any other spelling, such as `\"Int8\"`, raises `RunMat:cast:UnsupportedClass`. A `newtype` that is not text raises `RunMat:cast:InvalidClassName`.",
                    "Each conversion is the class function of the same name, so `cast(A, \"int8\")` returns exactly `int8(A)`. Values outside an integer class's range saturate to the nearest endpoint, and fractional values round to the nearest integer with ties away from zero. NaN converts to 0 in integer classes.",
                    "A complex `A` stays complex, even when the converted imaginary part is zero (the R2026a rule). Converting complex values to `logical` raises the `logical` error.",
                    "`A` may be numeric, logical, char or half. Other classes, such as string, cell or struct, raise `RunMat:cast:InvalidInput`. A gpuArray `A` stays on its device when the class function keeps it there, and a distributed `A` stays distributed.",
                ],
            },
            BuiltinDocumentationSection {
                heading: "Converting like a prototype",
                paragraphs: &[
                    "`cast(A, \"like\", p)` gives `B` the class of `p` (the underlying class for a gpuArray or distributed `p`) and the sparsity of `p`: a sparse `p` makes `B` sparse, and a full `p` makes a sparse `A` full. `B` is real only when both `A` and `p` are real.",
                    "`B` is a gpuArray if and only if `p` is a gpuArray: a host `A` is uploaded, and a gpuArray `A` with a host `p` is gathered. In the same way `B` is distributed if and only if `p` is distributed. A distributed `A` with a host `p` is gathered. A non-distributed `A` with a distributed `p` raises `RunMat:cast:DistributedPrototype`; write `distributed(cast(A, \"like\", gather(p)))` instead.",
                    "`p` may be numeric, logical, char or half; other prototypes raise `RunMat:cast:InvalidPrototype`.",
                ],
            },
        ],
        examples: &[
            BuiltinExample {
                id: "saturate",
                title: "Convert int8 values to uint8",
                program: "a = int8([-5 5]);\nb = cast(a, \"uint8\");",
                display_output: Some("b = uint8([0 5])"),
                compatibility: BuiltinExampleCompatibility::Matlab,
                harness: BuiltinExampleHarness::Portable,
                fixture: BuiltinExampleFixture::None,
                requirements: BuiltinExampleRequirements::NONE,
                verification: BuiltinExampleVerification::Assertions {
                    source: "assert(isa(b, 'uint8') && isequal(b, uint8([0 5])));",
                },
            },
            BuiltinExample {
                id: "like-complex",
                title: "Match the class and complexity of a prototype",
                program: "x = int32([-3 5]);\np = 1 + 2i;\nb = cast(x, \"like\", p);",
                display_output: Some("b = [-3 + 0i, 5 + 0i]"),
                compatibility: BuiltinExampleCompatibility::Matlab,
                harness: BuiltinExampleHarness::Portable,
                fixture: BuiltinExampleFixture::None,
                requirements: BuiltinExampleRequirements::NONE,
                verification: BuiltinExampleVerification::Assertions {
                    source: "assert(isa(b, 'double') && ~isreal(b) && isequal(real(b), [-3 5]));",
                },
            },
            BuiltinExample {
                id: "like-sparse",
                title: "Match a sparse prototype",
                program: "a = zeros(2, 3, \"uint32\");\np = sparse(eye(2));\nb = cast(a, like=p);",
                display_output: Some("b is a 2-by-3 sparse double matrix of zeros"),
                compatibility: BuiltinExampleCompatibility::Matlab,
                harness: BuiltinExampleHarness::Portable,
                fixture: BuiltinExampleFixture::None,
                requirements: BuiltinExampleRequirements::NONE,
                verification: BuiltinExampleVerification::Assertions {
                    source: "assert(issparse(b) && isa(b, 'double') && isequal(size(b), [2 3]) && nnz(b) == 0);",
                },
            },
        ],
        example_exemption: None,
        faqs: &[],
        links: &[REFERENCE, SOURCE],
        media: &[],
        evidence: BuiltinDocumentationEvidence {
            implementation: &[SOURCE],
            verification: &[BuiltinEvidenceReference {
                kind: BuiltinEvidenceKind::IntegrationTest,
                label: "cast forms, prototypes and errors",
                location: "crates/runmat-vm/tests/functions.rs::compiled_cast_documented_forms_prototypes_and_errors",
            }],
            notes: &["Reviewed against the MathWorks cast reference (www.mathworks.com/help/matlab/ref/cast.html, R2026a): both syntaxes and like=p, the twelve newtype names (plus half from the half reference), case-sensitive newtype (R2021b), complexity kept for complex A (R2026a), like=p class, sparsity and complexity, gpuArray iff p is a gpuArray, distributed iff p is distributed. Element conversion is the class function of the same name."],
        },
        introduced: None,
        status: Some(BuiltinDocumentationStatus::Stable),
    },
    descriptor: &DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Complete,
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
        compatibility: BuiltinCompatibility::Matlab,
        async_behavior: BuiltinAsyncBehavior::MaySuspend,
        purity: BuiltinPurity::Pure,
        semantic_kind: BuiltinSemanticKind::General,
        workspace_effect: None,
        environment_effect: None,
        effects: &[EffectKind::MaySuspend, EffectKind::MayThrow],
        capabilities: &[],
    },
    placement: BuiltinPlacementContract {
        preparation: BuiltinOperandPreparation::RuntimeOwned,
        portability: BuiltinPortability::NativeAndWasm,
        accelerator: BuiltinAcceleratorPolicy::Forbidden,
        residency: BuiltinResidencyPolicy::Host,
        fusion: BuiltinFusionPolicy::Boundary,
        distributed: BuiltinDistributedPolicy::InspectHandles,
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
