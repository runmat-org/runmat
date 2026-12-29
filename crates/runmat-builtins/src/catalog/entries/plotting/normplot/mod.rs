use crate::catalog::inference::{argument_error, finish_fixed_outputs, possible_axes_target};
use crate::*;
use runmat_types::*;

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    let args = &request.arguments;
    if !(args.len() == 1 || (args.len() == 2 && possible_axes_target(&args[0])))
        || args.last().is_some_and(|a| {
            a.shape.known_dims().is_some_and(|d| d.len() > 2)
                || (!matches!(a.kind, ValueKindFact::Unknown)
                    && a.numeric()
                        .is_none_or(|x| x.domain == NumericDomain::Complex))
        })
    {
        diagnostics.push(argument_error(
            "RM-NORMPLOT-DATA",
            "Expected a real vector or matrix after optional axes",
            0,
        ));
    }
    finish_fixed_outputs(
        entry,
        request,
        vec![ValueFact::unknown(DynamicReason::RuntimeValue)],
        diagnostics,
    )
}
const X: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "x",
    description: "Sample vector or matrix with one sample per column.",
    ty: BuiltinParamType::NumericArray,
    arity: BuiltinParamArity::Required,
    default: None,
};
const AX: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "ax",
    description: "Target axes.",
    ty: BuiltinParamType::AxesHandle,
    ..X
};
const H: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "h",
    description: "Handles to the data, quartile fits and extrapolations, in that order.",
    ty: BuiltinParamType::Any,
    ..X
};
pub const NORMPLOT_CATALOG_ENTRY:BuiltinCatalogEntry=BuiltinCatalogEntry{
identity:BuiltinCatalogIdentity{name:"normplot"},
provenance:BuiltinCatalogProvenance::new(file!(),module_path!()),
descriptor:&BuiltinDescriptor{signatures:&[
 BuiltinSignatureDescriptor{label:"normplot(x)",inputs:&[X],outputs:&[H]},
 BuiltinSignatureDescriptor{label:"normplot(ax,x)",inputs:&[AX,X],outputs:&[H]}],
 output_mode:BuiltinOutputMode::Fixed,completion_policy:BuiltinCompletionPolicy::Public,errors:&[COORDINATE_ERROR_TOO_MANY_OUTPUTS]},
documentation:BuiltinDocumentation{authority:BuiltinDocumentationAuthority::Catalog,title:Some("normplot"),slug:Some("normplot"),keywords:&["normal distribution","quantiles"],summary:"Draw a normal probability plot.",description:"Each column contributes a set of sorted observations, a solid line between the first and third quartiles and dashed extensions to the sample extremes. The vertical axis displays probabilities on a normal scale. RunMat skips NaN values and requires at least one finite observation per column.",
examples:&[BuiltinExample::checked("Plot two samples","h=normplot([1 2;3 4;5 6]);","assert(numel(h)==6);",BuiltinExampleHarness::BrowserGraphics)],
status:Some(BuiltinDocumentationStatus::Partial),..BuiltinDocumentation::EMPTY},
contract:BuiltinContractDeclaration{inference_rule:BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),..super::surf::SURF_CATALOG_ENTRY.contract},
integer_capabilities:&[],extensions:&[],..super::surf::SURF_CATALOG_ENTRY
};
pub(super) const ENTRIES: &[&BuiltinCatalogEntry] = &[&NORMPLOT_CATALOG_ENTRY];
