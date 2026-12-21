use crate::*;
use runmat_types::{EffectKind, ExecutionStackRequirement};

const fn entry(
    name: &'static str,
    documentation: BuiltinDocumentation,
    descriptor: &'static BuiltinDescriptor,
) -> BuiltinCatalogEntry {
    BuiltinCatalogEntry {
        audience: crate::BuiltinCatalogAudience::Public,
        provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
        identity: BuiltinCatalogIdentity { name },
        category: "geometry/triangulation",
        documentation,
        descriptor,
        contract: BuiltinContractDeclaration {
            maturity: BuiltinContractMaturity::Incomplete,
            inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(
                inference::infer,
            )),
            compatibility: BuiltinCompatibility::Matlab,
            async_behavior: BuiltinAsyncBehavior::MaySuspend,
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
            accelerator: BuiltinAcceleratorPolicy::Optional,
            residency: BuiltinResidencyPolicy::GatherToHost,
            fusion: BuiltinFusionPolicy::Boundary,
            distributed: BuiltinDistributedPolicy::MaterializeArguments,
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
    }
}

use runmat_types::{
    CallInference, CallRequest, NumericClass, NumericDomain, NumericFact, ResidencyFact, ShapeFact,
    StorageFact, ValueFact, ValueKindFact,
};
const fn numeric(name: &'static str, description: &'static str) -> BuiltinParamDescriptor {
    BuiltinParamDescriptor {
        name,
        ty: BuiltinParamType::NumericArray,
        arity: BuiltinParamArity::Required,
        default: None,
        description,
    }
}
const P: &[BuiltinParamDescriptor] = &[numeric("P", "N-by-2 matrix of finite planar points.")];
const XY: &[BuiltinParamDescriptor] = &[
    numeric("x", "Horizontal coordinates."),
    numeric("y", "Vertical coordinates."),
];
mod inference {
    use super::*;
    use crate::catalog::inference::{argument_error, finish_fixed_outputs};
    pub(super) fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
        let mut diagnostics = vec![];
        if !(1..=2).contains(&request.arguments.len()) {
            diagnostics.push(argument_error(
                "RM-PLANAR-ARITY",
                "Expected a point matrix or two coordinate vectors",
                request.arguments.len().saturating_sub(1),
            ));
        }
        let numeric = |shape: Vec<Option<usize>>| {
            let mut fact = ValueFact::proven(
                ValueKindFact::Numeric(NumericFact {
                    class: NumericClass::Double,
                    domain: NumericDomain::Real,
                }),
                ShapeFact::from(shape),
                StorageFact::Dense,
            );
            fact.residency = ResidencyFact::Host;
            fact
        };
        let outputs = if entry.identity.name == "convhull" {
            vec![
                numeric(vec![None, Some(1)]),
                numeric(vec![Some(1), Some(1)]),
            ]
        } else {
            vec![numeric(vec![None, Some(3)])]
        };
        finish_fixed_outputs(entry, request, outputs, diagnostics)
    }
}

pub const CONVHULL_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "k = convhull(P)",
            inputs: P,
            outputs: &[numeric("k", "Boundary indices.")],
        },
        BuiltinSignatureDescriptor {
            label: "[k,a] = convhull(P)",
            inputs: P,
            outputs: &[
                numeric("k", "Boundary indices."),
                numeric("a", "Area of the hull."),
            ],
        },
        BuiltinSignatureDescriptor {
            label: "k = convhull(x,y)",
            inputs: XY,
            outputs: &[numeric("k", "Boundary indices.")],
        },
        BuiltinSignatureDescriptor {
            label: "[k,a] = convhull(x,y)",
            inputs: XY,
            outputs: &[
                numeric("k", "Boundary indices."),
                numeric("a", "Area of the hull."),
            ],
        },
    ],
    output_mode: BuiltinOutputMode::ByRequestedOutputCount,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[
        super::DELAUNAY_TRI_ERROR_INVALID_ARGUMENT,
        super::DELAUNAY_TRI_ERROR_UNSUPPORTED,
    ],
};
pub const CONVHULL_CATALOG_ENTRY:BuiltinCatalogEntry=entry("convhull",BuiltinDocumentation{
 authority:BuiltinDocumentationAuthority::Catalog,title:Some("convhull"),slug:Some("convhull"),summary:"Find the convex hull of planar points.",description:"The column of one-based row indices follows the boundary counterclockwise and repeats the first index. The second output gives the enclosed area. Supply at least three noncollinear points.",
 keywords:&["convhull","geometry"],related:&["DelaunayTri"],
 sections:&[BuiltinDocumentationSection{heading:"Coordinates",paragraphs:&["Supply a two-column point matrix or two equal-length coordinate vectors. Use finite floating-point values."]}],
 examples:&[BuiltinExample{id:"convhull-planar",title:"Find the convex hull of planar points.",program:"[k,a] = convhull([0 0; 4 0; 0 4; 1 1]);",display_output:None,compatibility:BuiltinExampleCompatibility::Matlab,harness:BuiltinExampleHarness::Portable,fixture:BuiltinExampleFixture::None,requirements:BuiltinExampleRequirements::NONE,verification:BuiltinExampleVerification::Assertions{source:"assert(k(1)==k(end) && numel(k)==4 && a==8);"}}],
 example_exemption:None,faqs:&[],links:&[BuiltinDocumentationLink{label:"DelaunayTri",target:BuiltinDocumentationLinkTarget::Builtin("DelaunayTri")}],media:&[],
 evidence:BuiltinDocumentationEvidence{implementation:&[BuiltinDocumentationLink{label:"Planar geometry",target:BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/geometry/triangulation/planar.rs")}],verification:&[BuiltinEvidenceReference{kind:BuiltinEvidenceKind::UnitTest,label:"Planar coordinates",location:"builtins::geometry::triangulation::tests::delaunaytri_accepts_coordinate_vectors"}],notes:&[]},introduced:None,status:Some(BuiltinDocumentationStatus::Partial)
 },&CONVHULL_DESCRIPTOR);

pub const DELAUNAY_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "T = delaunay(P)",
            inputs: P,
            outputs: &[numeric("T", "Triangle vertex indices.")],
        },
        BuiltinSignatureDescriptor {
            label: "T = delaunay(x,y)",
            inputs: XY,
            outputs: &[numeric("T", "Triangle vertex indices.")],
        },
    ],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[
        super::DELAUNAY_TRI_ERROR_INVALID_ARGUMENT,
        super::DELAUNAY_TRI_ERROR_UNSUPPORTED,
    ],
};
pub const DELAUNAY_CATALOG_ENTRY:BuiltinCatalogEntry=entry("delaunay",BuiltinDocumentation{
 authority:BuiltinDocumentationAuthority::Catalog,title:Some("delaunay"),slug:Some("delaunay"),summary:"Triangulate planar points.",description:"Each row contains three one-based vertex indices in counterclockwise order. Duplicate points use the first input row. Collinear inputs produce an empty triangle list.",
 keywords:&["delaunay","geometry"],related:&["DelaunayTri"],
 sections:&[BuiltinDocumentationSection{heading:"Coordinates",paragraphs:&["Supply a two-column point matrix or two equal-length coordinate vectors. Use finite floating-point values."]}],
 examples:&[BuiltinExample{id:"delaunay-planar",title:"Triangulate planar points.",program:"t = delaunay([0 0; 4 0; 0 4; 1 1]);",display_output:None,compatibility:BuiltinExampleCompatibility::Matlab,harness:BuiltinExampleHarness::Portable,fixture:BuiltinExampleFixture::None,requirements:BuiltinExampleRequirements::NONE,verification:BuiltinExampleVerification::Assertions{source:"assert(isequal(size(t),[3 3]));"}}],
 example_exemption:None,faqs:&[],links:&[BuiltinDocumentationLink{label:"DelaunayTri",target:BuiltinDocumentationLinkTarget::Builtin("DelaunayTri")}],media:&[],
 evidence:BuiltinDocumentationEvidence{implementation:&[BuiltinDocumentationLink{label:"Planar geometry",target:BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/geometry/triangulation/planar.rs")}],verification:&[BuiltinEvidenceReference{kind:BuiltinEvidenceKind::UnitTest,label:"Planar coordinates",location:"builtins::geometry::triangulation::tests::delaunaytri_accepts_coordinate_vectors"}],notes:&[]},introduced:None,status:Some(BuiltinDocumentationStatus::Partial)
 },&DELAUNAY_DESCRIPTOR);
pub(super) const ENTRIES: &[&BuiltinCatalogEntry] =
    &[&CONVHULL_CATALOG_ENTRY, &DELAUNAY_CATALOG_ENTRY];
