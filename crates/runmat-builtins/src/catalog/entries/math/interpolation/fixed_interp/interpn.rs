use super::{infer, OUTPUT, SOURCE};
use crate::*;
use runmat_types::{EffectKind, ExecutionStackRequirement};

const REFERENCE: BuiltinDocumentationLink = BuiltinDocumentationLink {
    label: "MathWorks R2026a fixed.interpn reference",
    target: BuiltinDocumentationLinkTarget::External(
        "https://www.mathworks.com/help/fixedpoint/ref/fixed.interpn.html",
    ),
};

const DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "Vq = fixed.interpn(X1,X2,...,Xn,V,Xq1,Xq2,...,Xqn)",
            inputs: &[
                BuiltinParamDescriptor {
                    name: "X1,...,Xn",
                    ty: BuiltinParamType::Any,
                    arity: BuiltinParamArity::Variadic,
                    default: None,
                    description: "Sample points: one grid vector or ndgrid full grid per dimension.",
                },
                BuiltinParamDescriptor {
                    name: "V",
                    ty: BuiltinParamType::Any,
                    arity: BuiltinParamArity::Required,
                    default: None,
                    description: "Sample values: a real or complex array.",
                },
                BuiltinParamDescriptor {
                    name: "Xq1,...,Xqn",
                    ty: BuiltinParamType::Any,
                    arity: BuiltinParamArity::Variadic,
                    default: None,
                    description: "Query coordinates, one input per dimension.",
                },
            ],
            outputs: &OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "Vq = fixed.interpn(V,Xq1,Xq2,...,Xqn)",
            inputs: &[
                BuiltinParamDescriptor {
                    name: "V",
                    ty: BuiltinParamType::Any,
                    arity: BuiltinParamArity::Required,
                    default: None,
                    description: "Sample values: a real or complex array.",
                },
                BuiltinParamDescriptor {
                    name: "Xq1,...,Xqn",
                    ty: BuiltinParamType::Any,
                    arity: BuiltinParamArity::Variadic,
                    default: None,
                    description: "Query coordinates, one input per dimension.",
                },
            ],
            outputs: &OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "Vq = fixed.interpn(V)",
            inputs: &[
                BuiltinParamDescriptor {
                    name: "V",
                    ty: BuiltinParamType::Any,
                    arity: BuiltinParamArity::Required,
                    default: None,
                    description: "Sample values: a real or complex array.",
                },
            ],
            outputs: &OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "Vq = fixed.interpn(___,method)",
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
            label: "Vq = fixed.interpn(___,method,extrapval)",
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
            code: "RM.FIXED_INTERPN.INVALID_INPUT",
            identifier: Some("RunMat:fixed.interpn:InvalidInput"),
            when: "An input is not a half, single or double array, the sample points are not strictly increasing, the sizes do not match, or the argument count matches no syntax.",
            message: "Inputs must follow one of the documented syntaxes.",
        },
        BuiltinErrorDescriptor {
            code: "RM.FIXED_INTERPN.CLASS_MISMATCH",
            identifier: Some("RunMat:fixed.interpn:ClassMismatch"),
            when: "The inputs are not all the same data type.",
            message: "The sample points, sample values, query points and extrapval must all be the same data type.",
        },
        BuiltinErrorDescriptor {
            code: "RM.FIXED_INTERPN.INVALID_METHOD",
            identifier: Some("RunMat:fixed.interpn:InvalidMethod"),
            when: "The method is not one the function supports.",
            message: "Unsupported interpolation method.",
        },
        BuiltinErrorDescriptor {
            code: "RM.FIXED_INTERPN.TOO_MANY_OUTPUTS",
            identifier: Some("RunMat:fixed.interpn:TooManyOutputs"),
            when: "More than one output is requested.",
            message: "Only one output is defined.",
        },
    ],
};

pub const FIXED_INTERPN_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "fixed.interpn" },
    category: "math/interpolation",
    documentation: BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some("fixed.interpn"),
        slug: Some("fixed.interpn"),
        summary: "N-D lookup-table interpolation on ndgrid data with one data type for every input.",
        description: "`Vq = fixed.interpn(X1,X2,...,Xn,V,Xq1,Xq2,...,Xqn)` interpolates the n-D table `V`, sampled on the ndgrid points `X1,...,Xn`, at the query points `Xq1,...,Xqn`. `fixed.interpn(V,Xq1,...,Xqn)` uses the grid `1:size(V,i)` in each dimension, and `fixed.interpn(V)` refines that grid once. Every input must be the same data type, and points outside the grid take a constant `extrapval`.",
        keywords: &[
            "fixed.interpn",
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
                    "`X1,...,Xn` are grid vectors or full grids in ndgrid format of the same size, strictly monotonically increasing in each dimension. `V` has at least `n` dimensions whose sizes match the grid; any further trailing dimensions are additional sets of sample values, and `Vq` keeps those dimensions with the same sizes. Complex `V` is interpolated as separate real and imaginary parts.",
                    "Query points: scalars give one point; vectors of the same size and orientation, or arrays of the same size (scattered points or a full ndgrid), give `Vq` of that size; vectors of different orientation are grid vectors and `Vq` has size `[length(Xq1) ... length(Xqn)]`.",
                    "`fixed.interpn(V)` interpolates once between every pair of grid points: `Vq` has the dimensions of `V`, and the size of the ith dimension is `2*(size(V,i)-1)+1`.",
                ],
            },
            BuiltinDocumentationSection {
                heading: "Methods",
                paragraphs: &[
                    "`\"linear\"` (default) interpolates linearly along each dimension. `\"nearest\"` returns the nearest sample. Each needs at least two grid points per dimension. Other methods raise `RunMat:fixed.interpn:InvalidMethod`.",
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
                    "The sample points, sample values, query points and `extrapval` must all be the same data type: `half`, `single` or `double`. Mixing them raises `RunMat:fixed.interpn:ClassMismatch`. The result has the data type of the sample values. Half inputs are widened exactly to double, interpolated, and rounded once to half. RunMat has no `fi` class, so the fixed-point forms of the reference (and the short name of the `fi` method) do not apply. A gpuArray input is gathered and the result is a host array.",
                ],
            },
        ],
        examples: &[
            BuiltinExample {
                id: "ndgrid",
                title: "Interpolate a 2-D table in ndgrid order",
                program: "[X1, X2] = ndgrid(1:2, 1:3);\nV = 10 * X1 + X2;\nVq = fixed.interpn(X1, X2, V, [1.5 2], [2.5 3])",
                display_output: Some("Vq = [17.5 23]"),
                compatibility: BuiltinExampleCompatibility::Matlab,
                harness: BuiltinExampleHarness::Portable,
                fixture: BuiltinExampleFixture::None,
                requirements: BuiltinExampleRequirements::NONE,
                verification: BuiltinExampleVerification::Assertions {
                    source: "assert(isequal(Vq, [17.5 23]));",
                },
            },
            BuiltinExample {
                id: "refine",
                title: "Refine a table once",
                program: "Vq = fixed.interpn([0 2; 4 6])",
                display_output: Some("Vq = [0 1 2; 2 3 4; 4 5 6]"),
                compatibility: BuiltinExampleCompatibility::Matlab,
                harness: BuiltinExampleHarness::Portable,
                fixture: BuiltinExampleFixture::None,
                requirements: BuiltinExampleRequirements::NONE,
                verification: BuiltinExampleVerification::Assertions {
                    source: "assert(isequal(Vq, [0 1 2; 2 3 4; 4 5 6]));",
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
                "Reviewed against the MathWorks fixed.interpn reference (www.mathworks.com/help/fixedpoint/ref/fixed.interpn.html, R2026a): every syntax, the default grid, grid-vector and full-grid sample points, strictly increasing sample points, the methods, and one data type for all inputs.",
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
