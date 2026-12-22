use crate::catalog::inference::{argument_error, finish_fixed};
use crate::*;
use runmat_types::{
    CallInference, CallRequest, DynamicReason, NumericClass, NumericDomain, StorageFact, ValueFact,
    ValueKindFact,
};

pub const REALLOG_ERRORS: [BuiltinErrorDescriptor; 2] = [
    BuiltinErrorDescriptor {
        code: "RM.REALLOG.INVALID_INPUT",
        identifier: Some("RunMat:reallog:InvalidInput"),
        when: "The input contains negative values or has an unsupported type.",
        message: "reallog: expected nonnegative real floating-point values",
    },
    BuiltinErrorDescriptor {
        code: "RM.REALLOG.TOO_MANY_OUTPUTS",
        identifier: Some("RunMat:reallog:TooManyOutputs"),
        when: "More than one output requested.",
        message: "reallog: too many outputs",
    },
];
pub const REALLOG_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "Y = reallog(X)",
        inputs: &[BuiltinParamDescriptor {
            name: "X",
            ty: BuiltinParamType::Any,
            arity: BuiltinParamArity::Required,
            default: None,
            description: "Nonnegative real single or double values.",
        }],
        outputs: &[BuiltinParamDescriptor {
            name: "Y",
            ty: BuiltinParamType::Any,
            arity: BuiltinParamArity::Required,
            default: None,
            description: "Real natural logarithms.",
        }],
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &REALLOG_ERRORS,
};
fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut errors = vec![];
    if request.arguments.len() != 1 {
        errors.push(argument_error(
            "RM-CATALOG-REALLOG-ARITY",
            "expected one argument",
            request.arguments.len().min(1),
        ));
    }
    let mut result = ValueFact::unknown(DynamicReason::RuntimeValue);
    if let Some(input) = request.arguments.first() {
        match &input.kind {
            ValueKindFact::Numeric(f)
                if matches!(f.class, NumericClass::Double | NumericClass::Single)
                    && f.domain != NumericDomain::Complex =>
            {
                let mut fact = f.clone();
                fact.domain = NumericDomain::Real;
                result = ValueFact::proven(
                    ValueKindFact::Numeric(fact),
                    input.shape.clone(),
                    StorageFact::Dense,
                );
            }
            ValueKindFact::Numeric(_) | ValueKindFact::Logical => errors.push(argument_error(
                "RM-CATALOG-REALLOG-TYPE",
                "expected real single or double input",
                0,
            )),
            _ => {}
        }
    }
    finish_fixed(entry, request, result, errors)
}
pub const REALLOG_CATALOG_ENTRY:BuiltinCatalogEntry=BuiltinCatalogEntry{
 identity:BuiltinCatalogIdentity{name:"reallog"},provenance:BuiltinCatalogProvenance::new(file!(),module_path!()),
 descriptor:&REALLOG_DESCRIPTOR,
 contract:BuiltinContractDeclaration{inference_rule:BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),..super::LOG_CATALOG_ENTRY.contract},
 placement:BuiltinPlacementContract{preparation:BuiltinOperandPreparation::RuntimeOwned,..super::LOG_CATALOG_ENTRY.placement},
 integer_capabilities:&[],extensions:&[],
 documentation:BuiltinDocumentation{
 authority:BuiltinDocumentationAuthority::Catalog,title:Some("reallog"),slug:Some("reallog"),summary:"Compute the natural logarithm of nonnegative real values.",
 description:"Zero returns negative infinity. Negative or complex input raises an error. Single precision and array dimensions are preserved.",
 keywords:&["logarithm","real"],related:&["log","realsqrt"],
 examples:&[BuiltinExample{id:"reallog-zero",title:"Evaluate zero and one",program:"y=reallog([0 1]);",display_output:None,compatibility:BuiltinExampleCompatibility::Matlab,harness:BuiltinExampleHarness::Native,fixture:BuiltinExampleFixture::None,requirements:BuiltinExampleRequirements::NONE,verification:BuiltinExampleVerification::Assertions{source:"assert(isequal(y,[-Inf 0]));"}}],
 ..BuiltinDocumentation::EMPTY},
 ..super::LOG_CATALOG_ENTRY
};
