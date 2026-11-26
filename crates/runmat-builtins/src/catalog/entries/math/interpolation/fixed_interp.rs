//! Catalog entries for `fixed.interp1`, `fixed.interp2`, `fixed.interp3` and
//! `fixed.interpn` (runtime owner: math/interpolation/fixed_interp.rs).

use crate::catalog::inference::finish_fixed;
use crate::*;
use runmat_types::{
    CallInference, CallRequest, DynamicReason, EffectKind, ExecutionStackRequirement, ValueFact,
};

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    finish_fixed(
        entry,
        request,
        ValueFact::unknown(DynamicReason::Unspecified),
        Vec::new(),
    )
}

const SOURCE: BuiltinDocumentationLink = BuiltinDocumentationLink {
    label: "fixed.interp* runtime owner",
    target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/math/interpolation/fixed_interp.rs"),
};

const OUTPUT: [BuiltinParamDescriptor; 1] = [BuiltinParamDescriptor {
    name: "Vq",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Interpolated values, in the data type of the sample values.",
}];

const FIXED_INTERP1_REFERENCE: BuiltinDocumentationLink = BuiltinDocumentationLink {
    label: "MathWorks R2026a fixed.interp1 reference",
    target: BuiltinDocumentationLinkTarget::External(
        "https://www.mathworks.com/help/fixedpoint/ref/fixed.interp1.html",
    ),
};

const FIXED_INTERP1_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor { label: "vq = fixed.interp1(x,v,xq)", inputs: &[BuiltinParamDescriptor { name: "x", ty: BuiltinParamType::Any, arity: BuiltinParamArity::Required, default: None, description: "Sample points: a strictly increasing real vector." }, BuiltinParamDescriptor { name: "v", ty: BuiltinParamType::Any, arity: BuiltinParamArity::Required, default: None, description: "Sample values: a real or complex vector or array (columns are separate value sets)." }, BuiltinParamDescriptor { name: "xq", ty: BuiltinParamType::Any, arity: BuiltinParamArity::Required, default: None, description: "Query points: a real scalar, vector or array." }], outputs: &OUTPUT }, BuiltinSignatureDescriptor { label: "vq = fixed.interp1(v,xq)", inputs: &[BuiltinParamDescriptor { name: "v", ty: BuiltinParamType::Any, arity: BuiltinParamArity::Required, default: None, description: "Sample values: a real or complex vector or array (columns are separate value sets)." }, BuiltinParamDescriptor { name: "xq", ty: BuiltinParamType::Any, arity: BuiltinParamArity::Required, default: None, description: "Query points: a real scalar, vector or array." }], outputs: &OUTPUT }, BuiltinSignatureDescriptor { label: "vq = fixed.interp1(___,method)", inputs: &[BuiltinParamDescriptor { name: "___", ty: BuiltinParamType::Any, arity: BuiltinParamArity::Variadic, default: None, description: "Any of the input combinations above." }, BuiltinParamDescriptor { name: "method", ty: BuiltinParamType::StringScalar, arity: BuiltinParamArity::Required, default: None, description: "\"linear\" (default) or \"nearest\"; fixed.interp1 also takes \"next\" and \"previous\"." }], outputs: &OUTPUT }, BuiltinSignatureDescriptor { label: "vq = fixed.interp1(___,method,extrapval)", inputs: &[BuiltinParamDescriptor { name: "___", ty: BuiltinParamType::Any, arity: BuiltinParamArity::Variadic, default: None, description: "Any of the input combinations above." }, BuiltinParamDescriptor { name: "method", ty: BuiltinParamType::StringScalar, arity: BuiltinParamArity::Required, default: None, description: "\"linear\" (default) or \"nearest\"; fixed.interp1 also takes \"next\" and \"previous\"." }, BuiltinParamDescriptor { name: "extrapval", ty: BuiltinParamType::Any, arity: BuiltinParamArity::Required, default: None, description: "Scalar returned for query points outside the grid (default NaN), clamped to the range of the sample values when nonzero." }], outputs: &OUTPUT }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[BuiltinErrorDescriptor { code: "RM.FIXED_INTERP1.INVALID_INPUT", identifier: Some("RunMat:fixed.interp1:InvalidInput"), when: "An input is not a half, single or double array, the sample points are not strictly increasing, the sizes do not match, or the argument count matches no syntax.", message: "Inputs must follow one of the documented syntaxes." }, BuiltinErrorDescriptor { code: "RM.FIXED_INTERP1.CLASS_MISMATCH", identifier: Some("RunMat:fixed.interp1:ClassMismatch"), when: "The inputs are not all the same data type.", message: "The sample points, sample values, query points and extrapval must all be the same data type." }, BuiltinErrorDescriptor { code: "RM.FIXED_INTERP1.INVALID_METHOD", identifier: Some("RunMat:fixed.interp1:InvalidMethod"), when: "The method is not one the function supports.", message: "Unsupported interpolation method." }, BuiltinErrorDescriptor { code: "RM.FIXED_INTERP1.TOO_MANY_OUTPUTS", identifier: Some("RunMat:fixed.interp1:TooManyOutputs"), when: "More than one output is requested.", message: "Only one output is defined." }],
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
        keywords: &["fixed.interp1", "lookup table", "interpolation", "half", "fixed point", "extrapval"],
        related: &["fixed.interp1", "fixed.interp2", "fixed.interp3", "fixed.interpn", "griddedInterpolant", "interp1", "interp2", "half"],
        sections: &[BuiltinDocumentationSection { heading: "Sample points and values", paragraphs: &["`x` is a real vector whose values are strictly monotonically increasing. When `v` is a vector, `length(x)` equals `length(v)`; when `v` is an array, `length(x)` equals `size(v,1)` and each column of `v` is a separate set of 1-D values. Complex `v` is interpolated as separate real and imaginary parts.", "Output size: when `v` is a vector, `vq` has the size of `xq`. When `v` is an array and `xq` is a vector, `vq` is `[length(xq) size(v,2) ... size(v,n)]`; when both are arrays, `vq` is `[size(xq) size(v,2) ... size(v,n)]`. For example, `v` of size `[100 3]` and `xq` of size `[1 500]` give `vq` of size `[500 3]`."] }, BuiltinDocumentationSection { heading: "Methods", paragraphs: &["`\"linear\"` (default) interpolates linearly between neighbouring samples. `\"nearest\"` returns the nearest sample (a query halfway between two samples takes the upper one). `\"next\"` and `\"previous\"` return the next or previous sample. Each method needs at least two sample points. Other methods raise `RunMat:fixed.interp1:InvalidMethod`.", "RunMat evaluates every `fixed.interp*` function and `griddedInterpolant` on one N-D gridded interpolation engine."] }, BuiltinDocumentationSection { heading: "Points outside the table", paragraphs: &["`extrapval` is a real or complex scalar of the same data type as the other inputs. Every query point outside the sample grid takes that value; the default is `NaN`. A nonzero `extrapval` outside the range of the sample values is set to the nearer of their minimum and maximum, so a lookup table never returns a value it does not hold (for complex sample values the real and imaginary parts are clamped against their own ranges). `0` is returned as given."] }, BuiltinDocumentationSection { heading: "Data types", paragraphs: &["The sample points, sample values, query points and `extrapval` must all be the same data type: `half`, `single` or `double`. Mixing them raises `RunMat:fixed.interp1:ClassMismatch`. The result has the data type of the sample values. Half inputs are widened exactly to double, interpolated, and rounded once to half. RunMat has no `fi` class, so the fixed-point forms of the reference (and the short name of the `fi` method) do not apply. A gpuArray input is gathered and the result is a host array."] }],
        examples: &[BuiltinExample { id: "table", title: "Interpolate a lookup table and clamp the out-of-range value", program: "x = [0 1 2 3];\nv = [0 10 15 17];\nvq = fixed.interp1(x, v, [0.5 2.5 4], \"linear\", 100)", display_output: Some("vq = [5 16 17]"), compatibility: BuiltinExampleCompatibility::Matlab, harness: BuiltinExampleHarness::Portable, fixture: BuiltinExampleFixture::None, requirements: BuiltinExampleRequirements::NONE, verification: BuiltinExampleVerification::Assertions { source: "assert(isequal(vq, [5 16 17]));" } }, BuiltinExample { id: "half", title: "Look up half-precision table values", program: "x = half([1 2 3]);\nv = half([0.5 1 4]);\nvq = fixed.interp1(x, v, half([1.5 2.5]))", display_output: Some("vq = half([0.75 2.5])"), compatibility: BuiltinExampleCompatibility::Matlab, harness: BuiltinExampleHarness::Portable, fixture: BuiltinExampleFixture::None, requirements: BuiltinExampleRequirements::NONE, verification: BuiltinExampleVerification::Assertions { source: "assert(isa(vq, 'half') && isequal(double(vq), [0.75 2.5]));" } }],
        example_exemption: None,
        faqs: &[],
        links: &[FIXED_INTERP1_REFERENCE, SOURCE],
        media: &[],
        evidence: BuiltinDocumentationEvidence {
            implementation: &[SOURCE],
            verification: &[BuiltinEvidenceReference {
                kind: BuiltinEvidenceKind::IntegrationTest,
                label: "fixed.interp1/2/3/n through the compiled VM",
                location: "crates/runmat-vm/tests/functions.rs::compiled_fixed_interp_lookup_tables",
            }],
            notes: &["Reviewed against the MathWorks fixed.interp1 reference (www.mathworks.com/help/fixedpoint/ref/fixed.interp1.html, R2026a): every syntax, the default grid, grid-vector and full-grid sample points, strictly increasing sample points, the methods, extrapval (default NaN for half/single/double, nonzero values clamped to the nearer of min(V) and max(V)), output size and data type rules, complex values interpolated as real and imaginary parts, and one data type for all inputs. The fi forms do not apply: RunMat has no fi class."],
        },
        introduced: None,
        status: Some(BuiltinDocumentationStatus::Stable),
    },
    descriptor: &FIXED_INTERP1_DESCRIPTOR,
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

const FIXED_INTERP2_REFERENCE: BuiltinDocumentationLink = BuiltinDocumentationLink {
    label: "MathWorks R2026a fixed.interp2 reference",
    target: BuiltinDocumentationLinkTarget::External(
        "https://www.mathworks.com/help/fixedpoint/ref/fixed.interp2.html",
    ),
};

const FIXED_INTERP2_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor { label: "Vq = fixed.interp2(X,Y,V,Xq,Yq)", inputs: &[BuiltinParamDescriptor { name: "X", ty: BuiltinParamType::Any, arity: BuiltinParamArity::Required, default: None, description: "Sample x coordinates: a grid vector or a meshgrid full grid." }, BuiltinParamDescriptor { name: "Y", ty: BuiltinParamType::Any, arity: BuiltinParamArity::Required, default: None, description: "Sample y coordinates: a grid vector or a meshgrid full grid." }, BuiltinParamDescriptor { name: "V", ty: BuiltinParamType::Any, arity: BuiltinParamArity::Required, default: None, description: "Sample values: a real or complex array." }, BuiltinParamDescriptor { name: "Xq", ty: BuiltinParamType::Any, arity: BuiltinParamArity::Required, default: None, description: "Query x coordinates." }, BuiltinParamDescriptor { name: "Yq", ty: BuiltinParamType::Any, arity: BuiltinParamArity::Required, default: None, description: "Query y coordinates." }], outputs: &OUTPUT }, BuiltinSignatureDescriptor { label: "Vq = fixed.interp2(V,Xq,Yq)", inputs: &[BuiltinParamDescriptor { name: "V", ty: BuiltinParamType::Any, arity: BuiltinParamArity::Required, default: None, description: "Sample values: a real or complex array." }, BuiltinParamDescriptor { name: "Xq", ty: BuiltinParamType::Any, arity: BuiltinParamArity::Required, default: None, description: "Query x coordinates." }, BuiltinParamDescriptor { name: "Yq", ty: BuiltinParamType::Any, arity: BuiltinParamArity::Required, default: None, description: "Query y coordinates." }], outputs: &OUTPUT }, BuiltinSignatureDescriptor { label: "Vq = fixed.interp2(___,method)", inputs: &[BuiltinParamDescriptor { name: "___", ty: BuiltinParamType::Any, arity: BuiltinParamArity::Variadic, default: None, description: "Any of the input combinations above." }, BuiltinParamDescriptor { name: "method", ty: BuiltinParamType::StringScalar, arity: BuiltinParamArity::Required, default: None, description: "\"linear\" (default) or \"nearest\"; fixed.interp1 also takes \"next\" and \"previous\"." }], outputs: &OUTPUT }, BuiltinSignatureDescriptor { label: "Vq = fixed.interp2(___,method,extrapval)", inputs: &[BuiltinParamDescriptor { name: "___", ty: BuiltinParamType::Any, arity: BuiltinParamArity::Variadic, default: None, description: "Any of the input combinations above." }, BuiltinParamDescriptor { name: "method", ty: BuiltinParamType::StringScalar, arity: BuiltinParamArity::Required, default: None, description: "\"linear\" (default) or \"nearest\"; fixed.interp1 also takes \"next\" and \"previous\"." }, BuiltinParamDescriptor { name: "extrapval", ty: BuiltinParamType::Any, arity: BuiltinParamArity::Required, default: None, description: "Scalar returned for query points outside the grid (default NaN), clamped to the range of the sample values when nonzero." }], outputs: &OUTPUT }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[BuiltinErrorDescriptor { code: "RM.FIXED_INTERP2.INVALID_INPUT", identifier: Some("RunMat:fixed.interp2:InvalidInput"), when: "An input is not a half, single or double array, the sample points are not strictly increasing, the sizes do not match, or the argument count matches no syntax.", message: "Inputs must follow one of the documented syntaxes." }, BuiltinErrorDescriptor { code: "RM.FIXED_INTERP2.CLASS_MISMATCH", identifier: Some("RunMat:fixed.interp2:ClassMismatch"), when: "The inputs are not all the same data type.", message: "The sample points, sample values, query points and extrapval must all be the same data type." }, BuiltinErrorDescriptor { code: "RM.FIXED_INTERP2.INVALID_METHOD", identifier: Some("RunMat:fixed.interp2:InvalidMethod"), when: "The method is not one the function supports.", message: "Unsupported interpolation method." }, BuiltinErrorDescriptor { code: "RM.FIXED_INTERP2.TOO_MANY_OUTPUTS", identifier: Some("RunMat:fixed.interp2:TooManyOutputs"), when: "More than one output is requested.", message: "Only one output is defined." }],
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
        keywords: &["fixed.interp2", "lookup table", "interpolation", "half", "fixed point", "extrapval"],
        related: &["fixed.interp1", "fixed.interp2", "fixed.interp3", "fixed.interpn", "griddedInterpolant", "interp1", "interp2", "half"],
        sections: &[BuiltinDocumentationSection { heading: "Sample grid", paragraphs: &["`X` and `Y` are grid vectors, with `V` of size `[length(Y) length(X)]`, or full grids in meshgrid format of the same size as `V`. The sample points must be strictly monotonically increasing in both dimensions. Complex `V` is interpolated as separate real and imaginary parts.", "Query points: scalars give one point; vectors of the same size and orientation, or arrays of the same size, are scattered points and `Vq` has their size; vectors of different orientation are grid vectors and `Vq` is `length(Yq)`-by-`length(Xq)`."] }, BuiltinDocumentationSection { heading: "Methods", paragraphs: &["`\"linear\"` (default) interpolates linearly along each dimension. `\"nearest\"` returns the nearest sample. Each needs at least two grid points per dimension. Other methods raise `RunMat:fixed.interp2:InvalidMethod`.", "RunMat evaluates every `fixed.interp*` function and `griddedInterpolant` on one N-D gridded interpolation engine."] }, BuiltinDocumentationSection { heading: "Points outside the grid", paragraphs: &["`extrapval` is a real or complex scalar of the same data type as the other inputs. Every query point outside the sample grid takes that value; the default is `NaN`. A nonzero `extrapval` outside the range of the sample values is set to the nearer of their minimum and maximum, so a lookup table never returns a value it does not hold (for complex sample values the real and imaginary parts are clamped against their own ranges). `0` is returned as given."] }, BuiltinDocumentationSection { heading: "Data types", paragraphs: &["The sample points, sample values, query points and `extrapval` must all be the same data type: `half`, `single` or `double`. Mixing them raises `RunMat:fixed.interp2:ClassMismatch`. The result has the data type of the sample values. Half inputs are widened exactly to double, interpolated, and rounded once to half. RunMat has no `fi` class, so the fixed-point forms of the reference (and the short name of the `fi` method) do not apply. A gpuArray input is gathered and the result is a host array."] }],
        examples: &[BuiltinExample { id: "grid", title: "Interpolate a 2-D table at scattered points", program: "[X, Y] = meshgrid(1:3, 1:2);\nV = 10 * Y + X;\nVq = fixed.interp2(X, Y, V, [1.5 2.5], [1 1.5])", display_output: Some("Vq = [11.5 17.5]"), compatibility: BuiltinExampleCompatibility::Matlab, harness: BuiltinExampleHarness::Portable, fixture: BuiltinExampleFixture::None, requirements: BuiltinExampleRequirements::NONE, verification: BuiltinExampleVerification::Assertions { source: "assert(isequal(Vq, [11.5 17.5]));" } }, BuiltinExample { id: "single", title: "Single-precision table with a grid of queries", program: "V = single(magic(3));\nVq = fixed.interp2(V, single([1 2]), single([1; 3]), \"nearest\")", display_output: Some("Vq = single([8 1; 4 9])"), compatibility: BuiltinExampleCompatibility::Matlab, harness: BuiltinExampleHarness::Portable, fixture: BuiltinExampleFixture::None, requirements: BuiltinExampleRequirements::NONE, verification: BuiltinExampleVerification::Assertions { source: "assert(isa(Vq, 'single') && isequal(Vq, single([8 1; 4 9])));" } }],
        example_exemption: None,
        faqs: &[],
        links: &[FIXED_INTERP2_REFERENCE, SOURCE],
        media: &[],
        evidence: BuiltinDocumentationEvidence {
            implementation: &[SOURCE],
            verification: &[BuiltinEvidenceReference {
                kind: BuiltinEvidenceKind::IntegrationTest,
                label: "fixed.interp1/2/3/n through the compiled VM",
                location: "crates/runmat-vm/tests/functions.rs::compiled_fixed_interp_lookup_tables",
            }],
            notes: &["Reviewed against the MathWorks fixed.interp2 reference (www.mathworks.com/help/fixedpoint/ref/fixed.interp2.html, R2026a): every syntax, the default grid, grid-vector and full-grid sample points, strictly increasing sample points, the methods, extrapval (default NaN for half/single/double, nonzero values clamped to the nearer of min(V) and max(V)), output size and data type rules, complex values interpolated as real and imaginary parts, and one data type for all inputs. The fi forms do not apply: RunMat has no fi class."],
        },
        introduced: None,
        status: Some(BuiltinDocumentationStatus::Stable),
    },
    descriptor: &FIXED_INTERP2_DESCRIPTOR,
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

const FIXED_INTERP3_REFERENCE: BuiltinDocumentationLink = BuiltinDocumentationLink {
    label: "MathWorks R2026a fixed.interp3 reference",
    target: BuiltinDocumentationLinkTarget::External(
        "https://www.mathworks.com/help/fixedpoint/ref/fixed.interp3.html",
    ),
};

const FIXED_INTERP3_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor { label: "Vq = fixed.interp3(X,Y,Z,V,Xq,Yq,Zq)", inputs: &[BuiltinParamDescriptor { name: "X", ty: BuiltinParamType::Any, arity: BuiltinParamArity::Required, default: None, description: "Sample x coordinates: a grid vector or a meshgrid full grid." }, BuiltinParamDescriptor { name: "Y", ty: BuiltinParamType::Any, arity: BuiltinParamArity::Required, default: None, description: "Sample y coordinates: a grid vector or a meshgrid full grid." }, BuiltinParamDescriptor { name: "Z", ty: BuiltinParamType::Any, arity: BuiltinParamArity::Required, default: None, description: "Sample z coordinates: a grid vector or a meshgrid full grid." }, BuiltinParamDescriptor { name: "V", ty: BuiltinParamType::Any, arity: BuiltinParamArity::Required, default: None, description: "Sample values: a real or complex array." }, BuiltinParamDescriptor { name: "Xq", ty: BuiltinParamType::Any, arity: BuiltinParamArity::Required, default: None, description: "Query x coordinates." }, BuiltinParamDescriptor { name: "Yq", ty: BuiltinParamType::Any, arity: BuiltinParamArity::Required, default: None, description: "Query y coordinates." }, BuiltinParamDescriptor { name: "Zq", ty: BuiltinParamType::Any, arity: BuiltinParamArity::Required, default: None, description: "Query z coordinates." }], outputs: &OUTPUT }, BuiltinSignatureDescriptor { label: "Vq = fixed.interp3(V,Xq,Yq,Zq)", inputs: &[BuiltinParamDescriptor { name: "V", ty: BuiltinParamType::Any, arity: BuiltinParamArity::Required, default: None, description: "Sample values: a real or complex array." }, BuiltinParamDescriptor { name: "Xq", ty: BuiltinParamType::Any, arity: BuiltinParamArity::Required, default: None, description: "Query x coordinates." }, BuiltinParamDescriptor { name: "Yq", ty: BuiltinParamType::Any, arity: BuiltinParamArity::Required, default: None, description: "Query y coordinates." }, BuiltinParamDescriptor { name: "Zq", ty: BuiltinParamType::Any, arity: BuiltinParamArity::Required, default: None, description: "Query z coordinates." }], outputs: &OUTPUT }, BuiltinSignatureDescriptor { label: "Vq = fixed.interp3(___,method)", inputs: &[BuiltinParamDescriptor { name: "___", ty: BuiltinParamType::Any, arity: BuiltinParamArity::Variadic, default: None, description: "Any of the input combinations above." }, BuiltinParamDescriptor { name: "method", ty: BuiltinParamType::StringScalar, arity: BuiltinParamArity::Required, default: None, description: "\"linear\" (default) or \"nearest\"; fixed.interp1 also takes \"next\" and \"previous\"." }], outputs: &OUTPUT }, BuiltinSignatureDescriptor { label: "Vq = fixed.interp3(___,method,extrapval)", inputs: &[BuiltinParamDescriptor { name: "___", ty: BuiltinParamType::Any, arity: BuiltinParamArity::Variadic, default: None, description: "Any of the input combinations above." }, BuiltinParamDescriptor { name: "method", ty: BuiltinParamType::StringScalar, arity: BuiltinParamArity::Required, default: None, description: "\"linear\" (default) or \"nearest\"; fixed.interp1 also takes \"next\" and \"previous\"." }, BuiltinParamDescriptor { name: "extrapval", ty: BuiltinParamType::Any, arity: BuiltinParamArity::Required, default: None, description: "Scalar returned for query points outside the grid (default NaN), clamped to the range of the sample values when nonzero." }], outputs: &OUTPUT }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[BuiltinErrorDescriptor { code: "RM.FIXED_INTERP3.INVALID_INPUT", identifier: Some("RunMat:fixed.interp3:InvalidInput"), when: "An input is not a half, single or double array, the sample points are not strictly increasing, the sizes do not match, or the argument count matches no syntax.", message: "Inputs must follow one of the documented syntaxes." }, BuiltinErrorDescriptor { code: "RM.FIXED_INTERP3.CLASS_MISMATCH", identifier: Some("RunMat:fixed.interp3:ClassMismatch"), when: "The inputs are not all the same data type.", message: "The sample points, sample values, query points and extrapval must all be the same data type." }, BuiltinErrorDescriptor { code: "RM.FIXED_INTERP3.INVALID_METHOD", identifier: Some("RunMat:fixed.interp3:InvalidMethod"), when: "The method is not one the function supports.", message: "Unsupported interpolation method." }, BuiltinErrorDescriptor { code: "RM.FIXED_INTERP3.TOO_MANY_OUTPUTS", identifier: Some("RunMat:fixed.interp3:TooManyOutputs"), when: "More than one output is requested.", message: "Only one output is defined." }],
};

pub const FIXED_INTERP3_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "fixed.interp3" },
    category: "math/interpolation",
    documentation: BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some("fixed.interp3"),
        slug: Some("fixed.interp3"),
        summary: "3-D lookup-table interpolation on meshgrid data with one data type for every input.",
        description: "`Vq = fixed.interp3(X,Y,Z,V,Xq,Yq,Zq)` interpolates the 3-D table `V`, sampled on the meshgrid points `X`, `Y` and `Z`, at the query points `Xq`, `Yq` and `Zq`. `fixed.interp3(V,Xq,Yq,Zq)` uses the grid `X = 1:n`, `Y = 1:m`, `Z = 1:p`, where `[m,n,p] = size(V)`. Every input must be the same data type, and points outside the grid take a constant `extrapval`.",
        keywords: &["fixed.interp3", "lookup table", "interpolation", "half", "fixed point", "extrapval"],
        related: &["fixed.interp1", "fixed.interp2", "fixed.interp3", "fixed.interpn", "griddedInterpolant", "interp1", "interp2", "half"],
        sections: &[BuiltinDocumentationSection { heading: "Sample grid", paragraphs: &["`X`, `Y` and `Z` are grid vectors, with `V` of size `[length(Y) length(X) length(Z)]`, or full grids in meshgrid format of the same size as `V`. The sample points must be strictly monotonically increasing in each dimension. Complex `V` is interpolated as separate real and imaginary parts.", "Query points: scalars give one point; vectors of the same size and orientation, or arrays of the same size, are scattered points and `Vq` has their size; vectors of different orientation are grid vectors and `Vq` is `[length(Yq) length(Xq) length(Zq)]`."] }, BuiltinDocumentationSection { heading: "Methods", paragraphs: &["`\"linear\"` (default) interpolates linearly along each dimension. `\"nearest\"` returns the nearest sample. Each needs at least two grid points per dimension. Other methods raise `RunMat:fixed.interp3:InvalidMethod`.", "RunMat evaluates every `fixed.interp*` function and `griddedInterpolant` on one N-D gridded interpolation engine."] }, BuiltinDocumentationSection { heading: "Points outside the grid", paragraphs: &["`extrapval` is a real or complex scalar of the same data type as the other inputs. Every query point outside the sample grid takes that value; the default is `NaN`. A nonzero `extrapval` outside the range of the sample values is set to the nearer of their minimum and maximum, so a lookup table never returns a value it does not hold (for complex sample values the real and imaginary parts are clamped against their own ranges). `0` is returned as given."] }, BuiltinDocumentationSection { heading: "Data types", paragraphs: &["The sample points, sample values, query points and `extrapval` must all be the same data type: `half`, `single` or `double`. Mixing them raises `RunMat:fixed.interp3:ClassMismatch`. The result has the data type of the sample values. Half inputs are widened exactly to double, interpolated, and rounded once to half. RunMat has no `fi` class, so the fixed-point forms of the reference (and the short name of the `fi` method) do not apply. A gpuArray input is gathered and the result is a host array."] }],
        examples: &[BuiltinExample { id: "volume", title: "Interpolate a 3-D table", program: "[X, Y, Z] = meshgrid(1:3, 1:2, 1:2);\nV = 100 * Z + 10 * Y + X;\nVq = fixed.interp3(X, Y, Z, V, 2.5, 1.5, 1.25)", display_output: Some("Vq = 142.5"), compatibility: BuiltinExampleCompatibility::Matlab, harness: BuiltinExampleHarness::Portable, fixture: BuiltinExampleFixture::None, requirements: BuiltinExampleRequirements::NONE, verification: BuiltinExampleVerification::Assertions { source: "assert(abs(Vq - 142.5) < 1e-12);" } }],
        example_exemption: None,
        faqs: &[],
        links: &[FIXED_INTERP3_REFERENCE, SOURCE],
        media: &[],
        evidence: BuiltinDocumentationEvidence {
            implementation: &[SOURCE],
            verification: &[BuiltinEvidenceReference {
                kind: BuiltinEvidenceKind::IntegrationTest,
                label: "fixed.interp1/2/3/n through the compiled VM",
                location: "crates/runmat-vm/tests/functions.rs::compiled_fixed_interp_lookup_tables",
            }],
            notes: &["Reviewed against the MathWorks fixed.interp3 reference (www.mathworks.com/help/fixedpoint/ref/fixed.interp3.html, R2026a): every syntax, the default grid, grid-vector and full-grid sample points, strictly increasing sample points, the methods, extrapval (default NaN for half/single/double, nonzero values clamped to the nearer of min(V) and max(V)), output size and data type rules, complex values interpolated as real and imaginary parts, and one data type for all inputs. The fi forms do not apply: RunMat has no fi class."],
        },
        introduced: None,
        status: Some(BuiltinDocumentationStatus::Stable),
    },
    descriptor: &FIXED_INTERP3_DESCRIPTOR,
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

const FIXED_INTERPN_REFERENCE: BuiltinDocumentationLink = BuiltinDocumentationLink {
    label: "MathWorks R2026a fixed.interpn reference",
    target: BuiltinDocumentationLinkTarget::External(
        "https://www.mathworks.com/help/fixedpoint/ref/fixed.interpn.html",
    ),
};

const FIXED_INTERPN_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor { label: "Vq = fixed.interpn(X1,X2,...,Xn,V,Xq1,Xq2,...,Xqn)", inputs: &[BuiltinParamDescriptor { name: "X1,...,Xn", ty: BuiltinParamType::Any, arity: BuiltinParamArity::Variadic, default: None, description: "Sample points: one grid vector or ndgrid full grid per dimension." }, BuiltinParamDescriptor { name: "V", ty: BuiltinParamType::Any, arity: BuiltinParamArity::Required, default: None, description: "Sample values: a real or complex array." }, BuiltinParamDescriptor { name: "Xq1,...,Xqn", ty: BuiltinParamType::Any, arity: BuiltinParamArity::Variadic, default: None, description: "Query coordinates, one input per dimension." }], outputs: &OUTPUT }, BuiltinSignatureDescriptor { label: "Vq = fixed.interpn(V,Xq1,Xq2,...,Xqn)", inputs: &[BuiltinParamDescriptor { name: "V", ty: BuiltinParamType::Any, arity: BuiltinParamArity::Required, default: None, description: "Sample values: a real or complex array." }, BuiltinParamDescriptor { name: "Xq1,...,Xqn", ty: BuiltinParamType::Any, arity: BuiltinParamArity::Variadic, default: None, description: "Query coordinates, one input per dimension." }], outputs: &OUTPUT }, BuiltinSignatureDescriptor { label: "Vq = fixed.interpn(V)", inputs: &[BuiltinParamDescriptor { name: "V", ty: BuiltinParamType::Any, arity: BuiltinParamArity::Required, default: None, description: "Sample values: a real or complex array." }], outputs: &OUTPUT }, BuiltinSignatureDescriptor { label: "Vq = fixed.interpn(___,method)", inputs: &[BuiltinParamDescriptor { name: "___", ty: BuiltinParamType::Any, arity: BuiltinParamArity::Variadic, default: None, description: "Any of the input combinations above." }, BuiltinParamDescriptor { name: "method", ty: BuiltinParamType::StringScalar, arity: BuiltinParamArity::Required, default: None, description: "\"linear\" (default) or \"nearest\"; fixed.interp1 also takes \"next\" and \"previous\"." }], outputs: &OUTPUT }, BuiltinSignatureDescriptor { label: "Vq = fixed.interpn(___,method,extrapval)", inputs: &[BuiltinParamDescriptor { name: "___", ty: BuiltinParamType::Any, arity: BuiltinParamArity::Variadic, default: None, description: "Any of the input combinations above." }, BuiltinParamDescriptor { name: "method", ty: BuiltinParamType::StringScalar, arity: BuiltinParamArity::Required, default: None, description: "\"linear\" (default) or \"nearest\"; fixed.interp1 also takes \"next\" and \"previous\"." }, BuiltinParamDescriptor { name: "extrapval", ty: BuiltinParamType::Any, arity: BuiltinParamArity::Required, default: None, description: "Scalar returned for query points outside the grid (default NaN), clamped to the range of the sample values when nonzero." }], outputs: &OUTPUT }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[BuiltinErrorDescriptor { code: "RM.FIXED_INTERPN.INVALID_INPUT", identifier: Some("RunMat:fixed.interpn:InvalidInput"), when: "An input is not a half, single or double array, the sample points are not strictly increasing, the sizes do not match, or the argument count matches no syntax.", message: "Inputs must follow one of the documented syntaxes." }, BuiltinErrorDescriptor { code: "RM.FIXED_INTERPN.CLASS_MISMATCH", identifier: Some("RunMat:fixed.interpn:ClassMismatch"), when: "The inputs are not all the same data type.", message: "The sample points, sample values, query points and extrapval must all be the same data type." }, BuiltinErrorDescriptor { code: "RM.FIXED_INTERPN.INVALID_METHOD", identifier: Some("RunMat:fixed.interpn:InvalidMethod"), when: "The method is not one the function supports.", message: "Unsupported interpolation method." }, BuiltinErrorDescriptor { code: "RM.FIXED_INTERPN.TOO_MANY_OUTPUTS", identifier: Some("RunMat:fixed.interpn:TooManyOutputs"), when: "More than one output is requested.", message: "Only one output is defined." }],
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
        keywords: &["fixed.interpn", "lookup table", "interpolation", "half", "fixed point", "extrapval"],
        related: &["fixed.interp1", "fixed.interp2", "fixed.interp3", "fixed.interpn", "griddedInterpolant", "interp1", "interp2", "half"],
        sections: &[BuiltinDocumentationSection { heading: "Sample grid", paragraphs: &["`X1,...,Xn` are grid vectors or full grids in ndgrid format of the same size, strictly monotonically increasing in each dimension. `V` has at least `n` dimensions whose sizes match the grid; any further trailing dimensions are additional sets of sample values, and `Vq` keeps those dimensions with the same sizes. Complex `V` is interpolated as separate real and imaginary parts.", "Query points: scalars give one point; vectors of the same size and orientation, or arrays of the same size (scattered points or a full ndgrid), give `Vq` of that size; vectors of different orientation are grid vectors and `Vq` has size `[length(Xq1) ... length(Xqn)]`.", "`fixed.interpn(V)` interpolates once between every pair of grid points: `Vq` has the dimensions of `V`, and the size of the ith dimension is `2*(size(V,i)-1)+1`."] }, BuiltinDocumentationSection { heading: "Methods", paragraphs: &["`\"linear\"` (default) interpolates linearly along each dimension. `\"nearest\"` returns the nearest sample. Each needs at least two grid points per dimension. Other methods raise `RunMat:fixed.interpn:InvalidMethod`.", "RunMat evaluates every `fixed.interp*` function and `griddedInterpolant` on one N-D gridded interpolation engine."] }, BuiltinDocumentationSection { heading: "Points outside the grid", paragraphs: &["`extrapval` is a real or complex scalar of the same data type as the other inputs. Every query point outside the sample grid takes that value; the default is `NaN`. A nonzero `extrapval` outside the range of the sample values is set to the nearer of their minimum and maximum, so a lookup table never returns a value it does not hold (for complex sample values the real and imaginary parts are clamped against their own ranges). `0` is returned as given."] }, BuiltinDocumentationSection { heading: "Data types", paragraphs: &["The sample points, sample values, query points and `extrapval` must all be the same data type: `half`, `single` or `double`. Mixing them raises `RunMat:fixed.interpn:ClassMismatch`. The result has the data type of the sample values. Half inputs are widened exactly to double, interpolated, and rounded once to half. RunMat has no `fi` class, so the fixed-point forms of the reference (and the short name of the `fi` method) do not apply. A gpuArray input is gathered and the result is a host array."] }],
        examples: &[BuiltinExample { id: "ndgrid", title: "Interpolate a 2-D table in ndgrid order", program: "[X1, X2] = ndgrid(1:2, 1:3);\nV = 10 * X1 + X2;\nVq = fixed.interpn(X1, X2, V, [1.5 2], [2.5 3])", display_output: Some("Vq = [17.5 23]"), compatibility: BuiltinExampleCompatibility::Matlab, harness: BuiltinExampleHarness::Portable, fixture: BuiltinExampleFixture::None, requirements: BuiltinExampleRequirements::NONE, verification: BuiltinExampleVerification::Assertions { source: "assert(isequal(Vq, [17.5 23]));" } }, BuiltinExample { id: "refine", title: "Refine a table once", program: "Vq = fixed.interpn([0 2; 4 6])", display_output: Some("Vq = [0 1 2; 2 3 4; 4 5 6]"), compatibility: BuiltinExampleCompatibility::Matlab, harness: BuiltinExampleHarness::Portable, fixture: BuiltinExampleFixture::None, requirements: BuiltinExampleRequirements::NONE, verification: BuiltinExampleVerification::Assertions { source: "assert(isequal(Vq, [0 1 2; 2 3 4; 4 5 6]));" } }],
        example_exemption: None,
        faqs: &[],
        links: &[FIXED_INTERPN_REFERENCE, SOURCE],
        media: &[],
        evidence: BuiltinDocumentationEvidence {
            implementation: &[SOURCE],
            verification: &[BuiltinEvidenceReference {
                kind: BuiltinEvidenceKind::IntegrationTest,
                label: "fixed.interp1/2/3/n through the compiled VM",
                location: "crates/runmat-vm/tests/functions.rs::compiled_fixed_interp_lookup_tables",
            }],
            notes: &["Reviewed against the MathWorks fixed.interpn reference (www.mathworks.com/help/fixedpoint/ref/fixed.interpn.html, R2026a): every syntax, the default grid, grid-vector and full-grid sample points, strictly increasing sample points, the methods, extrapval (default NaN for half/single/double, nonzero values clamped to the nearer of min(V) and max(V)), output size and data type rules, complex values interpolated as real and imaginary parts, and one data type for all inputs. The fi forms do not apply: RunMat has no fi class."],
        },
        introduced: None,
        status: Some(BuiltinDocumentationStatus::Stable),
    },
    descriptor: &FIXED_INTERPN_DESCRIPTOR,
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

pub(super) const ENTRIES: &[&crate::BuiltinCatalogEntry] = &[
    &FIXED_INTERP1_CATALOG_ENTRY,
    &FIXED_INTERP2_CATALOG_ENTRY,
    &FIXED_INTERP3_CATALOG_ENTRY,
    &FIXED_INTERPN_CATALOG_ENTRY,
];
