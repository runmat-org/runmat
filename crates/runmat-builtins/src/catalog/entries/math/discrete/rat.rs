use crate::catalog::inference::{argument_error, finish_fixed_outputs};
use crate::*;
use runmat_types::{
    CallInference, CallRequest, DynamicReason, NumericClass, ShapeFact, StorageFact, ValueFact,
    ValueKindFact,
};

const fn param(
    name: &'static str,
    description: &'static str,
    arity: BuiltinParamArity,
) -> BuiltinParamDescriptor {
    BuiltinParamDescriptor {
        name,
        description,
        arity,
        ty: BuiltinParamType::Any,
        default: None,
    }
}
use BuiltinParamArity::{Optional, Required};
const INPUTS: [BuiltinParamDescriptor; 2] = [
    param("X", "Single or double array.", Required),
    param("tol", "Nonnegative approximation tolerance.", Optional),
];
pub const RAT_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "R = rat(X,tol)",
            inputs: &INPUTS,
            outputs: &[param("R", "One continued fraction per row.", Required)],
        },
        BuiltinSignatureDescriptor {
            label: "[N,D] = rat(X,tol)",
            inputs: &INPUTS,
            outputs: &[
                param("N", "Numerators.", Required),
                param("D", "Denominators.", Required),
            ],
        },
    ],
    output_mode: BuiltinOutputMode::ByRequestedOutputCount,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[BuiltinErrorDescriptor {
        code: "RM.RAT.INVALID_INPUT",
        identifier: Some("RunMat:rat:InvalidInput"),
        when: "Invalid type, tolerance or arity.",
        message: "rat: invalid input",
    }],
};
fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut errors = vec![];
    if !(1..=2).contains(&request.arguments.len()) {
        errors.push(argument_error(
            "RM-CATALOG-RAT-ARITY",
            "expected one or two inputs",
            request.arguments.len().min(2),
        ));
    }
    let mut number = ValueFact::unknown(DynamicReason::RuntimeValue);
    if let Some(input) = request.arguments.first() {
        if let ValueKindFact::Numeric(f) = &input.kind {
            if !matches!(f.class, NumericClass::Double | NumericClass::Single) {
                errors.push(argument_error(
                    "RM-CATALOG-RAT-CLASS",
                    "expected single or double",
                    0,
                ));
            }
            number = ValueFact::proven(input.kind.clone(), input.shape.clone(), StorageFact::Dense);
        }
    }
    let values = match request.outputs.requested.known_count() {
        Some(0 | 1) => vec![ValueFact::proven(
            ValueKindFact::Character,
            ShapeFact::from(vec![None, None]),
            StorageFact::Dense,
        )],
        Some(_) => vec![number.clone(), number],
        None => vec![ValueFact::unknown(DynamicReason::RuntimeValue), number],
    };
    finish_fixed_outputs(entry, request, values, errors)
}
pub const RAT_CATALOG_ENTRY:BuiltinCatalogEntry=BuiltinCatalogEntry{
 provenance:BuiltinCatalogProvenance::new(file!(),module_path!()),identity:BuiltinCatalogIdentity{name:"rat"},
 descriptor:&RAT_DESCRIPTOR,
 contract:BuiltinContractDeclaration{maturity:BuiltinContractMaturity::Incomplete,inference_rule:BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),async_behavior:BuiltinAsyncBehavior::MaySuspend,effects:&[runmat_types::EffectKind::MaySuspend,runmat_types::EffectKind::MayThrow],..super::FACTOR_CATALOG_ENTRY.contract},
 placement:BuiltinPlacementContract{accelerator:BuiltinAcceleratorPolicy::Optional,residency:BuiltinResidencyPolicy::GatherToHost,..super::FACTOR_CATALOG_ENTRY.placement},
 integer_capabilities:&[],
 documentation:BuiltinDocumentation{
 authority:BuiltinDocumentationAuthority::Catalog,title:Some("rat"),slug:Some("rat"),summary:"Approximate floating-point values by continued fractions.",
 description:"One output gives the continued fractions as text. Request two outputs to obtain numeric numerators and denominators. The default tolerance is one millionth of the sum of absolute values.",
 keywords:&["fraction","rational"],related:&["gcd","round"],
 examples:&[BuiltinExample{id:"rat-pi",title:"Approximate pi",program:"[n,d]=rat(pi);",display_output:None,compatibility:BuiltinExampleCompatibility::Matlab,harness:BuiltinExampleHarness::Native,fixture:BuiltinExampleFixture::None,requirements:BuiltinExampleRequirements::NONE,verification:BuiltinExampleVerification::Assertions{source:"assert(n==355 && d==113);"}}],
 ..BuiltinDocumentation::EMPTY},
 ..super::FACTOR_CATALOG_ENTRY
};
