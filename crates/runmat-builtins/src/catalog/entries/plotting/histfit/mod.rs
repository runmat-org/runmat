use crate::catalog::inference::{argument_error, finish_fixed_outputs, possible_axes_target};
use crate::*;
use runmat_types::*;

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    let args = &request.arguments;
    let valid_data = |x: &ValueFact| {
        !x.shape
            .known_dims()
            .is_some_and(|d| d.len() > 2 || d.iter().flatten().filter(|&&n| n > 1).count() > 1)
            && (matches!(x.kind, ValueKindFact::Unknown)
                || x.numeric()
                    .is_some_and(|n| n.domain != NumericDomain::Complex))
    };
    if !((1..=3).contains(&args.len()) && valid_data(&args[0])
        || (2..=4).contains(&args.len()) && possible_axes_target(&args[0]) && valid_data(&args[1]))
    {
        diagnostics.push(argument_error(
            "RM-HISTFIT-DATA",
            "Expected a real vector, optional bin count and distribution after optional axes",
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
    name: "data",
    description: "Real single or double sample vector.",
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
const N: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "nbins",
    description: "Positive integer bin count or [] for the default.",
    ..X
};
const D: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "dist",
    description: "Distribution name or kernel.",
    ty: BuiltinParamType::StringScalar,
    ..X
};
const H: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "h",
    description: "A column containing the bar handle followed by the fitted line handle.",
    ty: BuiltinParamType::Any,
    ..X
};
pub const HISTFIT_CATALOG_ENTRY:BuiltinCatalogEntry=BuiltinCatalogEntry{
identity:BuiltinCatalogIdentity{name:"histfit"},
provenance:BuiltinCatalogProvenance::new(file!(),module_path!()),
descriptor:&BuiltinDescriptor{signatures:&[
 BuiltinSignatureDescriptor{label:"histfit(data)",inputs:&[X],outputs:&[H]},
 BuiltinSignatureDescriptor{label:"histfit(data,nbins)",inputs:&[X,N],outputs:&[H]},
 BuiltinSignatureDescriptor{label:"histfit(data,nbins,dist)",inputs:&[X,N,D],outputs:&[H]},
 BuiltinSignatureDescriptor{label:"histfit(ax,data)",inputs:&[AX,X],outputs:&[H]},
 BuiltinSignatureDescriptor{label:"histfit(ax,data,nbins)",inputs:&[AX,X,N],outputs:&[H]},
 BuiltinSignatureDescriptor{label:"histfit(ax,data,nbins,dist)",inputs:&[AX,X,N,D],outputs:&[H]}],
 output_mode:BuiltinOutputMode::Fixed,completion_policy:BuiltinCompletionPolicy::Public,errors:&[COORDINATE_ERROR_TOO_MANY_OUTPUTS]},
documentation:BuiltinDocumentation{authority:BuiltinDocumentationAuthority::Catalog,title:Some("histfit"),slug:Some("histfit"),keywords:&["histogram","density","fit"],summary:"Draw a histogram and a fitted density curve.",description:"RunMat omits NaN observations and draws one bar per bin. The default count is the square root of the sample size rounded up. The curve uses a normal fit by default and scales the density by the sample size and bin width. Pass [] for the bin count to select another distribution with the default bins. Explicit counts and discrete support lengths are limited to one million.",
examples:&[BuiltinExample::checked("Fit a normal curve","h=histfit([1 2 3 4],2);","assert(isequal(size(h),[2 1]));",BuiltinExampleHarness::BrowserGraphics)],
related:&["hist","fitdist","ksdensity"],
status:Some(BuiltinDocumentationStatus::Partial),..BuiltinDocumentation::EMPTY},
contract:BuiltinContractDeclaration{inference_rule:BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),..super::surf::SURF_CATALOG_ENTRY.contract},
integer_capabilities:&[],extensions:&[],..super::surf::SURF_CATALOG_ENTRY
};
pub(super) const ENTRIES: &[&BuiltinCatalogEntry] = &[&HISTFIT_CATALOG_ENTRY];
