use super::facts::*;
use crate::catalog::inference::{argument_error, finish_fixed};
use crate::*;
use runmat_types::*;
fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    arity(request, 2, Some(2), &mut diagnostics);
    for (i, input) in request.arguments.iter().take(2).enumerate() {
        let allowed = match &input.kind {
            ValueKindFact::Unknown => true,
            ValueKindFact::Object(o) => o
                .runtime_class
                .as_ref()
                .is_none_or(|c| c.is(standard::DURATION) || (i == 0 && c.is(standard::DATETIME))),
            ValueKindFact::String | ValueKindFact::Character | ValueKindFact::Cell(_) => i == 0,
            _ => false,
        };
        if !allowed || (i == 1 && input.shape.is_definitely_nonscalar()) {
            diagnostics.push(argument_error(
                "RM-WITHTOL-INPUT",
                "Expected times and a scalar duration tolerance.",
                i,
            ));
        }
    }
    let out = object(
        StaticClassIdentity::new("withtol"),
        &[
            ("Times", ValueFact::unknown(DynamicReason::RuntimeValue)),
            ("Tolerance", retained(request, 1)),
        ],
    );
    finish_fixed(entry, request, out, diagnostics)
}
const fn param(name: &'static str, description: &'static str) -> BuiltinParamDescriptor {
    BuiltinParamDescriptor {
        name,
        description,
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
    }
}
pub(super) const ENTRY:BuiltinCatalogEntry=super::contract::entry(super::contract::Definition{
provenance:BuiltinCatalogProvenance::new(file!(),module_path!()),
name:"withtol",category:"table",
documentation:BuiltinDocumentation{
authority:BuiltinDocumentationAuthority::Catalog,title:Some("withtol"),
        keywords: &["timetable","time","tolerance"],examples: &[crate::BuiltinExample::checked("Select rows within an hour","t = timetable(hours([1;2;5]),[10;20;50],'VariableNames',{'x'}); r = t(withtol(hours(2),hours(1)),:);","assert(isequal(r.x,[10;20]));",crate::BuiltinExampleHarness::Native)],

summary:"Select timetable rows within a time tolerance.",
description:concat!("Pass datetime values, durations or date text and a nonnegative scalar duration. ",
"TT(withtol(hours(1),minutes(5)),:) includes both endpoints of the five-minute window around one hour. ",
"Event filters are unavailable."),
status:Some(BuiltinDocumentationStatus::Partial),..BuiltinDocumentation::EMPTY},
descriptor:&BuiltinDescriptor{
signatures:&[BuiltinSignatureDescriptor{label:"s = withtol(times,tol)",inputs:&[param("times","Query times."),param("tol","Nonnegative scalar duration.")],outputs:&[param("s","Timetable row subscript.")]}],
errors:&[BuiltinErrorDescriptor{code:"RM.WITHTOL.INVALID",identifier:Some("RunMat:table:InvalidArgument"),when:"The tolerance is invalid.",message:"Expected a nonnegative duration."}],
output_mode:BuiltinOutputMode::Fixed,completion_policy:BuiltinCompletionPolicy::Public},
inference:infer,extensions:&[],integer_capabilities:&[],integer_audit:None});
