use crate::catalog::inference::{argument_error, finish_fixed_outputs};
use crate::*;
use runmat_types::{
    CallInference, CallRequest, DynamicReason, NumericClass, NumericDomain, NumericFact,
    ResidencyFact, StorageFact, ValueFact, ValueKindFact,
};
fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut output = ValueFact::unknown(DynamicReason::RuntimeValue);
    let mut diagnostics = Vec::new();
    output.storage = StorageFact::Dense;
    output.residency = ResidencyFact::Host;
    if let Some(a) = request.arguments.first() {
        match &a.kind {
            ValueKindFact::Numeric(n)
                if n.domain == NumericDomain::Real
                    && matches!(n.class, NumericClass::Single | NumericClass::Double)
                    && a.storage != StorageFact::Sparse =>
            {
                output.kind = a.kind.clone()
            }
            ValueKindFact::Unknown => {}
            _ => diagnostics.push(argument_error(
                "RM-UNIQUETOL-INPUT",
                "Expected a real dense floating-point array",
                0,
            )),
        }
    } else {
        diagnostics.push(argument_error(
            "RM-UNIQUETOL-ARITY",
            "Expected input data",
            0,
        ));
    }
    let mut inverse = output.clone();
    inverse.kind = ValueKindFact::Numeric(NumericFact {
        domain: NumericDomain::Real,
        class: NumericClass::Double,
    });
    finish_fixed_outputs(
        entry,
        request,
        vec![
            output,
            ValueFact::unknown(DynamicReason::RuntimeValue),
            inverse,
        ],
        diagnostics,
    )
}
const A: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "A",
    ty: BuiltinParamType::NumericArray,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Dense real single or double input.",
};
const SOURCE:&str="https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/array/sorting_sets/unique/tolerance.rs";
pub(super) const ENTRY:BuiltinCatalogEntry=super::super::contract::entry(super::super::contract::Definition{
 provenance:BuiltinCatalogProvenance::new(file!(),
module_path!()),
name:"uniquetol",
 descriptor:&BuiltinDescriptor{
 signatures:&[BuiltinSignatureDescriptor{label:"[C,IA,IC] = uniquetol(A,options)",
inputs:&[A,
BuiltinParamDescriptor{name:"options",
ty:BuiltinParamType::Any,
arity:BuiltinParamArity::Variadic,
description:"Tolerance, occurrence and name-value options.",
..A}],
outputs:&[
 BuiltinParamDescriptor{name:"C",
description:"Sorted representatives.",
..A},
 BuiltinParamDescriptor{name:"IA",
ty:BuiltinParamType::Any,
arity:BuiltinParamArity::Optional,
description:"Representative indices or groups of indices.",
..A},
 BuiltinParamDescriptor{name:"IC",
arity:BuiltinParamArity::Optional,
description:"Group number for each original value or row.",
..A}]}],
 output_mode:BuiltinOutputMode::ByRequestedOutputCount,
completion_policy:BuiltinCompletionPolicy::Public,
 errors:&[BuiltinErrorDescriptor{code:"RM.UNIQUETOL.INVALID_INPUT",
identifier:Some("RunMat:uniquetol:InvalidInput"),
when:"Invalid class, tolerance or options.",
message:"Expected a real array and a positive tolerance."}]},
 documentation:BuiltinDocumentation{
 authority:BuiltinDocumentationAuthority::Catalog,
title:Some("uniquetol"),
slug:Some("uniquetol"),
summary:"Find unique values or rows within a scaled tolerance.",
description:"Select the lowest or highest representative of each group. Use ByRows to compare corresponding columns and DataScale to control their scales.",
 keywords:&["uniquetol",
"tolerance"],
related:&["unique"],
sections:&[BuiltinDocumentationSection{heading:"Tolerance",
paragraphs:&["The default relative tolerance is 1e-6 for single and 1e-12 for double. Set DataScale to 1 for an absolute tolerance."]}],
 examples:&[BuiltinExample{id:"nearby",
title:"Combine nearby readings.",
program:"C = uniquetol([1 1.01 2],0.02,'DataScale',1)",
display_output:None,
compatibility:BuiltinExampleCompatibility::Matlab,
harness:BuiltinExampleHarness::Portable,
fixture:BuiltinExampleFixture::None,
requirements:BuiltinExampleRequirements::NONE,
verification:BuiltinExampleVerification::Assertions{source:"assert(isequal(C,[1 2]))"}}],
 example_exemption:None,
faqs:&[],
links:&[],
media:&[],
evidence:BuiltinDocumentationEvidence{implementation:&[BuiltinDocumentationLink{label:"Tolerance grouping",
target:BuiltinDocumentationLinkTarget::Source(SOURCE)}],
verification:&[BuiltinEvidenceReference{kind:BuiltinEvidenceKind::UnitTest,
label:"Sorted values and indices",
location:"crates/runmat-runtime/src/builtins/array/sorting_sets/unique.rs"}],
notes:&[]},
introduced:None,
status:Some(BuiltinDocumentationStatus::Stable)},
 inference:infer,
compatibility:BuiltinCompatibility::Matlab,
residency:BuiltinResidencyPolicy::GatherToHost,
extensions:&[],
integer_capabilities:&[],
integer_audit:None,
 });
