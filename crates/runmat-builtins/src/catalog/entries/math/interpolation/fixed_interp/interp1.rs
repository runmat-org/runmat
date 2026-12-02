use super::{infer, OUTPUT, SOURCE};
use crate::*;
use runmat_types::{EffectKind, ExecutionStackRequirement};

const REFERENCE: BuiltinDocumentationLink = BuiltinDocumentationLink {
    label: "MathWorks R2026a fixed.interp1 reference",
    target: BuiltinDocumentationLinkTarget::External(
        "https://www.mathworks.com/help/fixedpoint/ref/fixed.interp1.html",
    ),
};

const DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "vq = fixed.interp1(x,v,xq)",
            inputs: &[
                BuiltinParamDescriptor {
                    name: "x",
                    ty: BuiltinParamType::Any,
                    arity: BuiltinParamArity::Required,
                    default: None,
                    description: "Sample points: a strictly increasing real vector.",
                },
                BuiltinParamDescriptor {
                    name: "v",
                    ty: BuiltinParamType::Any,
                    arity: BuiltinParamArity::Required,
                    default: None,
                    description: "Sample values: a real or complex vector or array (columns are separate value sets).",
                },
                BuiltinParamDescriptor {
                    name: "xq",
                    ty: BuiltinParamType::Any,
                    arity: BuiltinParamArity::Required,
                    default: None,
                    description: "Query points: a real scalar, vector or array.",
                },
            ],
            outputs: &OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "vq = fixed.interp1(v,xq)",
            inputs: &[
                BuiltinParamDescriptor {
                    name: "v",
                    ty: BuiltinParamType::Any,
                    arity: BuiltinParamArity::Required,
                    default: None,
                    description: "Sample values: a real or complex vector or array (columns are separate value sets).",
                },
                BuiltinParamDescriptor {
                    name: "xq",
                    ty: BuiltinParamType::Any,
                    arity: BuiltinParamArity::Required,
                    default: None,
                    description: "Query points: a real scalar, vector or array.",
                },
            ],
            outputs: &OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "vq = fixed.interp1(___,method)",
            inputs: &[
                BuiltinParamDescriptor {
                    name: "___",
                    ty: BuiltinParamType::Any,
                    arity: BuiltinParamArity::Variadic,
                    default: None,
                    description: "Any of the input combinations above.",
                },
                BuiltinParamDescriptor {
                    name: "method",
                    ty: BuiltinParamType::StringScalar,
                    arity: BuiltinParamArity::Required,
                    default: None,
                    description: "\"linear\" (default) or \"nearest\"; fixed.interp1 also takes \"next\" and \"previous\".",
                },
            ],
            outputs: &OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "vq = fixed.interp1(___,method,extrapval)",
            inputs: &[
                BuiltinParamDescriptor {
                    name: "___",
                    ty: BuiltinParamType::Any,
                    arity: BuiltinParamArity::Variadic,
                    default: None,
                    description: "Any of the input combinations above.",
                },
                BuiltinParamDescriptor {
                    name: "method",
                    ty: BuiltinParamType::StringScalar,
                    arity: BuiltinParamArity::Required,
                    default: None,
                    description: "\"linear\" (default) or \"nearest\"; fixed.interp1 also takes \"next\" and \"previous\".",
                },
                BuiltinParamDescriptor {
                    name: "extrapval",
                    ty: BuiltinParamType::Any,
                    arity: BuiltinParamArity::Required,
                    default: None,
                    description: "Scalar returned for query points outside the grid (default NaN), clamped to the range of the sample values when nonzero.",
                },
            ],
            outputs: &OUTPUT,
        },
    ],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[
        BuiltinErrorDescriptor {
            code: "RM.FIXED_INTERP1.INVALID_INPUT",
            identifier: Some("RunMat:fixed.interp1:InvalidInput"),
            when: "An input is not a half, single or double array, the sample points are not strictly increasing, the sizes do not match, or the argument count matches no syntax.",
            message: "Inputs must follow one of the documented syntaxes.",
        },
        BuiltinErrorDescriptor {
            code: "RM.FIXED_INTERP1.CLASS_MISMATCH",
            identifier: Some("RunMat:fixed.interp1:ClassMismatch"),
            when: "The inputs are not all the same data type.",
            message: "The sample points, sample values, query points and extrapval must all be the same data type.",
        },
        BuiltinErrorDescriptor {
            code: "RM.FIXED_INTERP1.INVALID_METHOD",
            identifier: Some("RunMat:fixed.interp1:InvalidMethod"),
            when: "The method is not one the function supports.",
            message: "Unsupported interpolation method.",
        },
        BuiltinErrorDescriptor {
            code: "RM.FIXED_INTERP1.TOO_MANY_OUTPUTS",
            identifier: Some("RunMat:fixed.interp1:TooManyOutputs"),
            when: "More than one output is requested.",
            message: "Only one output is defined.",
        },
    ],
};

pub const FIXED_INTERP1_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "fixed.interp1" },
    category: "math/interpolation",
    documentation: BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some("fixed.interp1"),
        slug: Some("fixed.interp1"),
        summary: "1-D lookup-table interpolation with one data type for every input.",
        description: "`vq = fixed.interp1(x,v,xq)` interpolates the 1-D table `v` with sample points `x` at the query points `xq`, using linear interpolation. `fixed.interp1(v,xq)` uses the sample points `1:length(v)` (or `1:size(v,1)` when `v` is an array). Every input must be the same data type, and points outside the table take a constant `extrapval`.",
        keywords: &[
            "fixed.interp1",
            "lookup table",
            "interpolation",
            "half",
            "fixed point",
            "extrapval",
        ],
        related: &[
            "fixed.interp1",
            "fixed.interp2",
            "fixed.interp3",
            "fixed.interpn",
            "griddedInterpolant",
            "interp1",
            "interp2",
            "half",
        ],
        sections: &[
            BuiltinDocumentationSection {
                heading: "Sample points and values",
                paragraphs: &[
                    "`x` is a real vector whose values are strictly monotonically increasing. When `v` is a vector, `length(x)` equals `length(v)`; when `v` is an array, `length(x)` equals `size(v,1)` and each column of `v` is a separate set of 1-D values. Complex `v` is interpolated as separate real and imaginary parts.",
                    "Output size: when `v` is a vector, `vq` has the size of `xq`. When `v` is an array and `xq` is a vector, `vq` is `[length(xq) size(v,2) ... size(v,n)]`; when both are arrays, `vq` is `[size(xq) size(v,2) ... size(v,n)]`. For example, `v` of size `[100 3]` and `xq` of size `[1 500]` give `vq` of size `[500 3]`.",
                ],
            },
            BuiltinDocumentationSection {
                heading: "Methods",
                paragraphs: &[
                    "`\"linear\"` (default) interpolates linearly between neighbouring samples. `\"nearest\"` returns the nearest sample (a query halfway between two samples takes the upper one). `\"next\"` and `\"previous\"` return the next or previous sample. Each method needs at least two sample points. Other methods raise `RunMat:fixed.interp1:InvalidMethod`.",
                    "RunMat evaluates every `fixed.interp*` function and `griddedInterpolant` on one N-D gridded interpolation engine.",
                ],
            },
            BuiltinDocumentationSection {
                heading: "Points outside the table",
                paragraphs: &[
                    "`extrapval` is a real or complex scalar of the same data type as the other inputs. Every query point outside the sample grid takes that value; the default is `NaN`. A nonzero `extrapval` outside the range of the sample values is set to the nearer of their minimum and maximum, so a lookup table never returns a value it does not hold (for complex sample values the real and imaginary parts are clamped against their own ranges). `0` is returned as given.",
                ],
            },
            BuiltinDocumentationSection {
                heading: "Data types",
                paragraphs: &[
                    "The sample points, sample values, query points and `extrapval` must all be the same data type: `half`, `single` or `double`. Mixing them raises `RunMat:fixed.interp1:ClassMismatch`. The result has the data type of the sample values. Half inputs are widened exactly to double, interpolated, and rounded once to half. RunMat has no `fi` class, so the fixed-point forms of the reference (and the short name of the `fi` method) do not apply. A gpuArray input is gathered and the result is a host array.",
                ],
            },
        ],
        examples: &[
            BuiltinExample {
                id: "table",
                title: "Interpolate a lookup table and clamp the out-of-range value",
                program: "x = [0 1 2 3];\nv = [0 10 15 17];\nvq = fixed.interp1(x, v, [0.5 2.5 4], \"linear\", 100)",
                display_output: Some("vq = [5 16 17]"),
                compatibility: BuiltinExampleCompatibility::Matlab,
                harness: BuiltinExampleHarness::Portable,
                fixture: BuiltinExampleFixture::None,
                requirements: BuiltinExampleRequirements::NONE,
                verification: BuiltinExampleVerification::Assertions {
                    source: "assert(isequal(vq, [5 16 17]));",
                },
            },
            BuiltinExample {
                id: "half",
                title: "Look up half-precision table values",
                program: "x = half([1 2 3]);\nv = half([0.5 1 4]);\nvq = fixed.interp1(x, v, half([1.5 2.5]))",
                display_output: Some("vq = half([0.75 2.5])"),
                compatibility: BuiltinExampleCompatibility::Matlab,
                harness: BuiltinExampleHarness::Portable,
                fixture: BuiltinExampleFixture::None,
                requirements: BuiltinExampleRequirements::NONE,
                verification: BuiltinExampleVerification::Assertions {
                    source: "assert(isa(vq, 'half') && isequal(double(vq), [0.75 2.5]));",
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
                label: "fixed.interp1/2/3/n through the compiled VM",
                location: "crates/runmat-vm/tests/functions.rs::compiled_fixed_interp_lookup_tables",
            }],
            notes: &[
                "Reviewed against the MathWorks fixed.interp1 reference (www.mathworks.com/help/fixedpoint/ref/fixed.interp1.html, R2026a): every syntax, the default grid, grid-vector and full-grid sample points, strictly increasing sample points, the methods, and one data type for all inputs.",
                "Also reviewed: extrapval (default NaN for half, single and double; nonzero values clamped to the nearer of min(V) and max(V)), the output size and data type rules, and complex values interpolated as real and imaginary parts. The fi forms do not apply: RunMat has no fi class.",
            ],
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
        residency: BuiltinResidencyPolicy::GatherToHost,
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
