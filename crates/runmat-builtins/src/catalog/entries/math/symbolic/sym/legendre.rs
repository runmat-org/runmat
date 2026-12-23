use crate::catalog::inference::{argument_error, finish_fixed_outputs};
use crate::*;
use runmat_types::{
    CallInference, CallRequest, DynamicReason, ShapeFact, StorageFact, ValueFact, ValueKindFact,
};
fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut y = ValueFact::unknown(DynamicReason::RuntimeValue);
    let mut diagnostics = Vec::new();
    if let [n, x] = request.arguments.as_slice() {
        if n.kind == ValueKindFact::Symbolic || x.kind == ValueKindFact::Symbolic {
            y.kind = ValueKindFact::Symbolic;
        }
        y.shape = if n.is_scalar() {
            x.shape.clone()
        } else if x.is_scalar() || n.shape == x.shape {
            n.shape.clone()
        } else {
            ShapeFact::Unknown
        };
        if n.storage == StorageFact::Sparse || x.storage == StorageFact::Sparse {
            diagnostics.push(argument_error(
                "RM-LEGENDREP-STORAGE",
                "Expected dense arrays",
                0,
            ));
        }
    } else {
        diagnostics.push(argument_error(
            "RM-LEGENDREP-ARITY",
            "Expected degree and evaluation point",
            0,
        ));
    }
    finish_fixed_outputs(entry, request, vec![y], diagnostics)
}
const DEGREE: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "n",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Nonnegative integer degree or symbolic degree.",
};
const SOURCE:&str="https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/math/symbolic/sym/legendre.rs";
pub(super) const ENTRY:BuiltinCatalogEntry=BuiltinCatalogEntry{
 provenance:BuiltinCatalogProvenance::new(file!(),module_path!()),identity:BuiltinCatalogIdentity{name:"legendreP"},
 descriptor:&BuiltinDescriptor{
 signatures:&[BuiltinSignatureDescriptor{label:"P = legendreP(n,x)",inputs:&[DEGREE,BuiltinParamDescriptor{name:"x",description:"Evaluation point.",..DEGREE}],outputs:&[BuiltinParamDescriptor{name:"P",description:"Legendre polynomial evaluated at x.",..DEGREE}]}],
 output_mode:BuiltinOutputMode::Fixed,completion_policy:BuiltinCompletionPolicy::Public,
 errors:&[BuiltinErrorDescriptor{code:"RM.LEGENDREP.INVALID_INPUT",identifier:Some("RunMat:legendreP:InvalidInput"),when:"Invalid degree or incompatible shapes.",message:"Expected an integer degree and scalar or equal-size inputs."}]},
 contract:BuiltinContractDeclaration{maturity:BuiltinContractMaturity::Incomplete,inference_rule:BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),async_behavior:BuiltinAsyncBehavior::MaySuspend,effects:&[runmat_types::EffectKind::MaySuspend,runmat_types::EffectKind::MayThrow],..super::SYM_CATALOG_ENTRY.contract},
 placement:BuiltinPlacementContract{accelerator:BuiltinAcceleratorPolicy::Optional,residency:BuiltinResidencyPolicy::GatherToHost,..super::SYM_CATALOG_ENTRY.placement},
 documentation:BuiltinDocumentation{
 authority:BuiltinDocumentationAuthority::Catalog,title:Some("legendreP"),slug:Some("legendreP"),summary:"Evaluate Legendre polynomials.",description:"Supply a nonnegative integer degree and a numeric or symbolic point. Arrays must have the same size unless one argument is scalar.",
 keywords:&["legendreP","polynomial"],related:&["sym","polyval"],sections:&[BuiltinDocumentationSection{heading:"Evaluation",paragraphs:&["Numeric evaluation uses the three-term recurrence. Symbolic degrees and symbolic expansions above degree 128 remain function calls."]}],
 examples:&[BuiltinExample{id:"quadratic",title:"Evaluate a quadratic polynomial.",program:"y = legendreP(2,0.5)",display_output:None,compatibility:BuiltinExampleCompatibility::Matlab,harness:BuiltinExampleHarness::Portable,fixture:BuiltinExampleFixture::None,requirements:BuiltinExampleRequirements::NONE,verification:BuiltinExampleVerification::Assertions{source:"assert(y == -0.125)"}}],
 example_exemption:None,faqs:&[],links:&[],media:&[],evidence:BuiltinDocumentationEvidence{implementation:&[BuiltinDocumentationLink{label:"Polynomial evaluation",target:BuiltinDocumentationLinkTarget::Source(SOURCE)}],verification:&[BuiltinEvidenceReference{kind:BuiltinEvidenceKind::UnitTest,label:"Symbolic and numeric values",location:"crates/runmat-runtime/src/builtins/math/symbolic/sym.rs"}],notes:&[]},introduced:None,status:Some(BuiltinDocumentationStatus::Stable)},
 integer_capabilities:&[],..super::SYM_CATALOG_ENTRY
};
