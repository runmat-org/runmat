use crate::catalog::inference::{
    argument_error, finish_fixed, intrinsic_half_fact, is_intrinsic_half, materialize,
};
use crate::*;
use runmat_types::{
    broadcast_shape, CallInference, CallRequest, DynamicReason, EffectKind,
    ExecutionStackRequirement, NumericClass, NumericDomain, NumericFact, ShapeFact, StorageFact,
    ValueFact, ValueKindFact,
};

const REFERENCE: BuiltinDocumentationLink = BuiltinDocumentationLink {
    label: "MathWorks R2026a fma reference",
    target: BuiltinDocumentationLinkTarget::External(
        "https://www.mathworks.com/help/fixedpoint/ref/half.fma.html",
    ),
};

const SOURCE: BuiltinDocumentationLink = BuiltinDocumentationLink {
    label: "fma runtime owner",
    target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/math/elementwise/floating_conversions/fma.rs"),
};

mod descriptor;
mod inference;

use descriptor::DESCRIPTOR;
use inference::infer;

pub const FMA_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "fma" },
    category: "math/elementwise",
    documentation: BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some("fma"),
        slug: Some("fma"),
        summary: "Multiply and add with a single rounding (fused multiply-add).",
        description: "`X = fma(A, B, C)` computes `A.*B + C` and rounds each element once. The product `A.*B` is never rounded on its own, so the result can be more accurate than `A.*B + C` written as two operations.",
        keywords: &["fma", "fused multiply add", "multiply add", "half", "rounding"],
        related: &["times", "plus", "half", "single", "double"],
        sections: &[
            BuiltinDocumentationSection {
                heading: "Operands and result class",
                paragraphs: &[
                    "`A`, `B` and `C` are real single, double or half arrays. The multiplication is element-wise, and the three sizes combine by implicit expansion, as in `A.*B + C`. Incompatible sizes raise `RunMat:fma:SizeMismatch`.",
                    "The result is half when any operand is half: single and double operands are first rounded to half, as in `half + double`, and the fused result is rounded once to half. Otherwise the result is single when any operand is single (double operands are rounded to single first) and double when every operand is double.",
                    "Logical, char, integer, complex and sparse operands raise `RunMat:fma:InvalidInput`.",
                ],
            },
            BuiltinDocumentationSection {
                heading: "Rounding",
                paragraphs: &[
                    "Each element of `X` is the exact value of `a*b + c` rounded once to the result class with round-to-nearest, ties to even. For example `fma(1+2^-30, 1-2^-30, -1)` returns `-2^-60`, while `(1+2^-30)*(1-2^-30) - 1` returns `0` because the product rounds to `1` first.",
                    "A gpuArray operand is gathered, the fused result is computed on the host, and the result is a gpuArray on the same device.",
                ],
            },
        ],
        examples: &[
            BuiltinExample {
                id: "half",
                title: "Multiply and add three half values",
                program: "a = half(10);\nb = half(10);\nc = half(2);\nx = fma(a, b, c)",
                display_output: Some("x = \n\n  half\n\n   102"),
                compatibility: BuiltinExampleCompatibility::Matlab,
                harness: BuiltinExampleHarness::Portable,
                fixture: BuiltinExampleFixture::None,
                requirements: BuiltinExampleRequirements::NONE,
                verification: BuiltinExampleVerification::Assertions {
                    source: "assert(isa(x, 'half') && double(x) == 102);",
                },
            },
            BuiltinExample {
                id: "single-rounding",
                title: "Keep the low-order bits of a product",
                program: "e = 2^-30;\nfused = fma(1 + e, 1 - e, -1);\nseparate = (1 + e)*(1 - e) - 1;",
                display_output: Some("fused = -8.6736e-19, separate = 0"),
                compatibility: BuiltinExampleCompatibility::Matlab,
                harness: BuiltinExampleHarness::Portable,
                fixture: BuiltinExampleFixture::None,
                requirements: BuiltinExampleRequirements::NONE,
                verification: BuiltinExampleVerification::Assertions {
                    source: "assert(fused == -2^-60 && separate == 0);",
                },
            },
            BuiltinExample {
                id: "expansion",
                title: "Combine a column, a row and a scalar",
                program: "x = fma(single([1; 2; 3]), [10 20], 0.5);",
                display_output: Some("x is a 3-by-2 single matrix: [10.5 20.5; 20.5 40.5; 30.5 60.5]"),
                compatibility: BuiltinExampleCompatibility::Matlab,
                harness: BuiltinExampleHarness::Portable,
                fixture: BuiltinExampleFixture::None,
                requirements: BuiltinExampleRequirements::NONE,
                verification: BuiltinExampleVerification::Assertions {
                    source: "assert(isa(x, 'single') && isequal(x, single([10.5 20.5; 20.5 40.5; 30.5 60.5])));",
                },
            },
        ],
        example_exemption: None,
        faqs: &[],
        links: &[REFERENCE, SOURCE],
        media: &[],
        evidence: BuiltinDocumentationEvidence {
            implementation: &[SOURCE],
            verification: &[
                BuiltinEvidenceReference {
                    kind: BuiltinEvidenceKind::UnitTest,
                    label: "single rounding, classes, expansion and the half result checked against exact rounding",
                    location: "crates/runmat-runtime/src/builtins/math/elementwise/floating_conversions/fma_tests.rs",
                },
                BuiltinEvidenceReference {
                    kind: BuiltinEvidenceKind::IntegrationTest,
                    label: "fma and storedInteger through the compiled VM",
                    location: "crates/runmat-vm/tests/functions.rs::compiled_fma_and_stored_integer",
                },
            ],
            notes: &["Reviewed against the MathWorks fma reference (www.mathworks.com/help/fixedpoint/ref/half.fma.html, R2026a): the one syntax X = fma(A,B,C), single/double/half operands, element-wise multiplication, the half(10), half(10), half(2) example. Class rules and implicit expansion follow MATLAB arithmetic. The half form goes through the half emulation owner; a unit test checks it against exactly rounded binary16 results."],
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
        accelerator: BuiltinAcceleratorPolicy::Optional,
        residency: BuiltinResidencyPolicy::PreserveInputs,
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
