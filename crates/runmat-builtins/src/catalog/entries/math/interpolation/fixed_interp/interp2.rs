use super::{infer, OUTPUT, SOURCE};
use crate::*;
use runmat_types::{EffectKind, ExecutionStackRequirement};

const REFERENCE: BuiltinDocumentationLink = BuiltinDocumentationLink {
    label: "MathWorks R2026a fixed.interp2 reference",
    target: BuiltinDocumentationLinkTarget::External(
        "https://www.mathworks.com/help/fixedpoint/ref/fixed.interp2.html",
    ),
};

const DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "Vq = fixed.interp2(X,Y,V,Xq,Yq)",
            inputs: &[
                BuiltinParamDescriptor {
                    name: "X",
                    ty: BuiltinParamType::Any,
                    arity: BuiltinParamArity::Required,
                    default: None,
                    description: "Sample x coordinates: a grid vector or a meshgrid full grid.",
                },
                BuiltinParamDescriptor {
                    name: "Y",
                    ty: BuiltinParamType::Any,
                    arity: BuiltinParamArity::Required,
                    default: None,
                    description: "Sample y coordinates: a grid vector or a meshgrid full grid.",
                },
                BuiltinParamDescriptor {
                    name: "V",
                    ty: BuiltinParamType::Any,
                    arity: BuiltinParamArity::Required,
                    default: None,
                    description: "Sample values: a real or complex array.",
                },
                BuiltinParamDescriptor {
                    name: "Xq",
                    ty: BuiltinParamType::Any,
                    arity: BuiltinParamArity::Required,
                    default: None,
                    description: "Query x coordinates.",
                },
                BuiltinParamDescriptor {
                    name: "Yq",
                    ty: BuiltinParamType::Any,
                    arity: BuiltinParamArity::Required,
                    default: None,
                    description: "Query y coordinates.",
                },
            ],
            outputs: &OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "Vq = fixed.interp2(V,Xq,Yq)",
            inputs: &[
                BuiltinParamDescriptor {
                    name: "V",
                    ty: BuiltinParamType::Any,
                    arity: BuiltinParamArity::Required,
                    default: None,
                    description: "Sample values: a real or complex array.",
                },
                BuiltinParamDescriptor {
                    name: "Xq",
                    ty: BuiltinParamType::Any,
                    arity: BuiltinParamArity::Required,
                    default: None,
                    description: "Query x coordinates.",
                },
                BuiltinParamDescriptor {
                    name: "Yq",
                    ty: BuiltinParamType::Any,
                    arity: BuiltinParamArity::Required,
                    default: None,
                    description: "Query y coordinates.",
                },
            ],
            outputs: &OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "Vq = fixed.interp2(___,method)",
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
            label: "Vq = fixed.interp2(___,method,extrapval)",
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
            code: "RM.FIXED_INTERP2.INVALID_INPUT",
            identifier: Some("RunMat:fixed.interp2:InvalidInput"),
            when: "An input is not a half, single or double array, the sample points are not strictly increasing, the sizes do not match, or the argument count matches no syntax.",
            message: "Inputs must follow one of the documented syntaxes.",
        },
        BuiltinErrorDescriptor {
            code: "RM.FIXED_INTERP2.CLASS_MISMATCH",
            identifier: Some("RunMat:fixed.interp2:ClassMismatch"),
            when: "The inputs are not all the same data type.",
            message: "The sample points, sample values, query points and extrapval must all be the same data type.",
        },
        BuiltinErrorDescriptor {
            code: "RM.FIXED_INTERP2.INVALID_METHOD",
            identifier: Some("RunMat:fixed.interp2:InvalidMethod"),
            when: "The method is not one the function supports.",
            message: "Unsupported interpolation method.",
        },
        BuiltinErrorDescriptor {
            code: "RM.FIXED_INTERP2.TOO_MANY_OUTPUTS",
            identifier: Some("RunMat:fixed.interp2:TooManyOutputs"),
            when: "More than one output is requested.",
            message: "Only one output is defined.",
        },
    ],
};

pub const FIXED_INTERP2_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "fixed.interp2" },
    category: "math/interpolation",
    documentation: BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some("fixed.interp2"),
        slug: Some("fixed.interp2"),
        summary: "2-D lookup-table interpolation on meshgrid data with one data type for every input.",
        description: "`Vq = fixed.interp2(X,Y,V,Xq,Yq)` interpolates the 2-D table `V`, sampled on the meshgrid points `X` and `Y`, at the query points `Xq` and `Yq`. `fixed.interp2(V,Xq,Yq)` uses the grid `X = 1:n`, `Y = 1:m`, where `[m,n] = size(V)`. Every input must be the same data type, and points outside the grid take a constant `extrapval`.",
        keywords: &[
            "fixed.interp2",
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
                heading: "Sample grid",
                paragraphs: &[
                    "`X` and `Y` are grid vectors, with `V` of size `[length(Y) length(X)]`, or full grids in meshgrid format of the same size as `V`. The sample points must be strictly monotonically increasing in both dimensions. Complex `V` is interpolated as separate real and imaginary parts.",
                    "Query points: scalars give one point; vectors of the same size and orientation, or arrays of the same size, are scattered points and `Vq` has their size; vectors of different orientation are grid vectors and `Vq` is `length(Yq)`-by-`length(Xq)`.",
                ],
            },
            BuiltinDocumentationSection {
                heading: "Methods",
                paragraphs: &[
                    "`\"linear\"` (default) interpolates linearly along each dimension. `\"nearest\"` returns the nearest sample. Each needs at least two grid points per dimension. Other methods raise `RunMat:fixed.interp2:InvalidMethod`.",
                    "RunMat evaluates every `fixed.interp*` function and `griddedInterpolant` on one N-D gridded interpolation engine.",
                ],
            },
            BuiltinDocumentationSection {
                heading: "Points outside the grid",
                paragraphs: &[
                    "`extrapval` is a real or complex scalar of the same data type as the other inputs. Every query point outside the sample grid takes that value; the default is `NaN`. A nonzero `extrapval` outside the range of the sample values is set to the nearer of their minimum and maximum, so a lookup table never returns a value it does not hold (for complex sample values the real and imaginary parts are clamped against their own ranges). `0` is returned as given.",
                ],
            },
            BuiltinDocumentationSection {
                heading: "Data types",
                paragraphs: &[
                    "The sample points, sample values, query points and `extrapval` must all be the same data type: `half`, `single` or `double`. Mixing them raises `RunMat:fixed.interp2:ClassMismatch`. The result has the data type of the sample values. Half inputs are widened exactly to double, interpolated, and rounded once to half. RunMat has no `fi` class, so the fixed-point forms of the reference (and the short name of the `fi` method) do not apply. A gpuArray input is gathered and the result is a host array.",
                ],
            },
        ],
        examples: &[
            BuiltinExample {
                id: "grid",
                title: "Interpolate a 2-D table at scattered points",
                program: "[X, Y] = meshgrid(1:3, 1:2);\nV = 10 * Y + X;\nVq = fixed.interp2(X, Y, V, [1.5 2.5], [1 1.5])",
                display_output: Some("Vq = [11.5 17.5]"),
                compatibility: BuiltinExampleCompatibility::Matlab,
                harness: BuiltinExampleHarness::Portable,
                fixture: BuiltinExampleFixture::None,
                requirements: BuiltinExampleRequirements::NONE,
                verification: BuiltinExampleVerification::Assertions {
                    source: "assert(isequal(Vq, [11.5 17.5]));",
                },
            },
            BuiltinExample {
                id: "single",
                title: "Single-precision table with a grid of queries",
                program: "V = single(magic(3));\nVq = fixed.interp2(V, single([1 2]), single([1; 3]), \"nearest\")",
                display_output: Some("Vq = single([8 1; 4 9])"),
                compatibility: BuiltinExampleCompatibility::Matlab,
                harness: BuiltinExampleHarness::Portable,
                fixture: BuiltinExampleFixture::None,
                requirements: BuiltinExampleRequirements::NONE,
                verification: BuiltinExampleVerification::Assertions {
                    source: "assert(isa(Vq, 'single') && isequal(Vq, single([8 1; 4 9])));",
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
                "Reviewed against the MathWorks fixed.interp2 reference (www.mathworks.com/help/fixedpoint/ref/fixed.interp2.html, R2026a): every syntax, the default grid, grid-vector and full-grid sample points, strictly increasing sample points, the methods, and one data type for all inputs.",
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
