use super::inference::{binary64_output, dimensions, factor_output, matrix_input, matrix_shape};
use crate::catalog::inference::{argument_error, finish_fixed_outputs};
use crate::*;
use runmat_types::{
    CallInference, CallRequest, DynamicReason, LiteralValue, ShapeFact, StorageFact, ValueFact,
    ValueKindFact,
};

#[derive(Default)]
pub struct LdlOptions {
    pub upper: Option<bool>,
    pub vector: Option<bool>,
    pub tolerance: Option<f64>,
}
impl LdlOptions {
    pub fn flag(&mut self, text: &str) -> Result<(), &'static str> {
        let (field, value) = match text.trim().to_ascii_lowercase().as_str() {
            "lower" => (&mut self.upper, false),
            "upper" => (&mut self.upper, true),
            "vector" => (&mut self.vector, true),
            "matrix" => (&mut self.vector, false),
            _ => return Err("expected upper, lower, vector or matrix"),
        };
        if field.replace(value).is_some() {
            return Err("duplicate factorization option");
        }
        Ok(())
    }
    pub fn threshold(&mut self, t: f64, index: usize, dense: bool) -> Result<(), &'static str> {
        if index != 1 || dense || !(0.0..=0.5).contains(&t) {
            return Err("pivot tolerance must follow a sparse matrix and lie in [0,0.5]");
        }
        self.tolerance = Some(t);
        Ok(())
    }
    pub fn validate(inputs: usize, outputs: usize, dense: bool) -> Result<(), &'static str> {
        if inputs > 4 || outputs > 4 || (dense && (inputs > 3 || outputs > 3)) {
            return Err("only sparse matrices allow a tolerance or fourth output");
        }
        Ok(())
    }
}
fn infer(r: &CallRequest, e: &BuiltinCatalogEntry) -> CallInference {
    let code = "RM.LDL.INVALID_INPUT";
    let mut diagnostics = matrix_input(r, 4, true, code, code);
    let a = r
        .arguments
        .first()
        .cloned()
        .unwrap_or_else(|| ValueFact::unknown(DynamicReason::RuntimeValue));
    let dense = !matches!(a.storage, StorageFact::Unknown | StorageFact::Sparse);
    match &a.kind {
        ValueKindFact::Numeric(n)
            if !matches!(
                n.class,
                runmat_types::NumericClass::Single | runmat_types::NumericClass::Double
            ) =>
        {
            diagnostics.push(argument_error(code, "expected a floating point matrix", 0))
        }
        ValueKindFact::Numeric(n)
            if a.storage == StorageFact::Sparse
                && n.domain == runmat_types::NumericDomain::Complex =>
        {
            diagnostics.push(argument_error(code, "expected a real sparse matrix", 0))
        }
        ValueKindFact::Logical => {
            diagnostics.push(argument_error(code, "expected a floating point matrix", 0))
        }
        _ => {}
    }
    let mut opts = LdlOptions::default();
    let mut dynamic = false;
    if let Err(msg) = LdlOptions::validate(
        r.arguments.len(),
        r.outputs.requested.known_count().unwrap_or(0),
        dense,
    ) {
        diagnostics.push(argument_error(code, msg, 0))
    }
    for i in 1..r.arguments.len() {
        let check = match r.literals.literal_args.get(i) {
            Some(
                LiteralValue::Character(s) | LiteralValue::String(s) | LiteralValue::Keyword(s),
            ) => opts.flag(s),
            Some(LiteralValue::Number(t)) => opts.threshold(*t, i, dense),
            _ => {
                dynamic = true;
                continue;
            }
        };
        if let Err(msg) = check {
            diagnostics.push(argument_error(code, msg, i))
        }
    }
    let n = dimensions(&a).and_then(|x| x.0);
    let mut l = factor_output(&a, a.shape.clone(), false, false, true);
    l.storage = a.storage;
    let mut scale = factor_output(&a, a.shape.clone(), true, false, true);
    scale.storage = StorageFact::Sparse;
    let p = match opts.vector {
        Some(true) => binary64_output(&a, matrix_shape(n, Some(1)), true, false),
        None if dynamic => {
            let mut v = ValueFact::unknown(DynamicReason::RuntimeValue);
            v.shape = ShapeFact::Ranked { rank: 2 };
            v.kind = ValueKindFact::Unknown;
            v
        }
        _ => {
            let mut v = scale.clone();
            v.storage = a.storage;
            v
        }
    };
    finish_fixed_outputs(e, r, vec![l.clone(), l, p, scale], diagnostics)
}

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
pub const LDL_CATALOG_ENTRY:BuiltinCatalogEntry=super::entry::host_factor_entry(super::entry::FactorEntrySpec{
 name:"ldl",provenance:BuiltinCatalogProvenance::new(file!(),module_path!()),
 documentation:BuiltinDocumentation{
 authority:BuiltinDocumentationAuthority::Catalog,title:Some("ldl"),slug:Some("ldl"),
 summary:"Factor a symmetric or Hermitian matrix into triangular and block diagonal factors.",
 description:"With two outputs A = L*D*L'. With three outputs P'*A*P = L*D*L'. Choose upper to read the upper triangle and return U with U'*D*U. For real sparse matrices the fourth output scales both sides of A before permutation.",
 keywords:&["factorization"],related:&["chol","lu"],examples:&[BuiltinExample{id:"ldl-indefinite",title:"Factor an indefinite matrix",program:"A=[0 2;2 0]; [L,D,P]=ldl(A);",display_output:None,compatibility:BuiltinExampleCompatibility::Matlab,harness:BuiltinExampleHarness::Native,fixture:BuiltinExampleFixture::None,requirements:BuiltinExampleRequirements::NONE,verification:BuiltinExampleVerification::Assertions{source:"assert(isequal(P'*A*P,L*D*L'));"} }],..BuiltinDocumentation::EMPTY},
 descriptor:&BuiltinDescriptor{signatures:&[BuiltinSignatureDescriptor{label:"[L,D,P,C] = ldl(A,tol,triangle,outputForm)",inputs:&[param("A","Square floating point matrix.",Required),param("tol","Optional sparse pivot tolerance from zero to 0.5.",Optional),param("triangle","Use lower or upper.",Optional),param("outputForm","Return a matrix or vector permutation.",Optional)],outputs:&[param("L","Triangular factor, permuted when P is omitted.",Required),param("D","Block diagonal matrix.",Optional),param("P","Permutation.",Optional),param("C","Sparse diagonal scaling.",Optional)]}],
 output_mode:BuiltinOutputMode::ByRequestedOutputCount,completion_policy:BuiltinCompletionPolicy::Public,
 errors:&[BuiltinErrorDescriptor{code:"RM.LDL.INVALID_INPUT",identifier:Some("RunMat:ldl:InvalidInput"),when:"Invalid coefficients, options or output count.",message:"ldl: invalid input"}]},
 inference:IdentityInferenceRule::new(infer),extensions:&[],integer_capabilities:&[],residency:BuiltinResidencyPolicy::Host,maturity:BuiltinContractMaturity::Complete
});
pub(super) const ENTRIES: &[&BuiltinCatalogEntry] = &[&LDL_CATALOG_ENTRY];
