use super::PLOT_CATALOG_ENTRY;
use crate::catalog::inference::{argument_error, default_double_scalar, finish_fixed_outputs};
use crate::*;
use runmat_types::*;
fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    if !entry
        .descriptor
        .accepts_input_count(request.arguments.len())
    {
        diagnostics.push(argument_error("RM-FPLOT-INPUT", "Expected a function", 0));
    }
    let unknown = ValueFact::unknown(DynamicReason::RuntimeValue);
    let first = match request.outputs.requested.known_count() {
        Some(0 | 1) => default_double_scalar(),
        _ => unknown.clone(),
    };
    finish_fixed_outputs(entry, request, vec![first, unknown], diagnostics)
}
const fn param(
    name: &'static str,
    ty: BuiltinParamType,
    arity: BuiltinParamArity,
    description: &'static str,
) -> BuiltinParamDescriptor {
    BuiltinParamDescriptor {
        name,
        ty,
        arity,
        description,
        default: None,
    }
}
use BuiltinParamArity::{Optional, Required, Variadic};
const AX: BuiltinParamDescriptor = param(
    "ax",
    BuiltinParamType::AxesHandle,
    Required,
    "Destination axes.",
);
const F: BuiltinParamDescriptor = param(
    "f",
    BuiltinParamType::Callable,
    Required,
    "Real vectorized function.",
);
const G: BuiltinParamDescriptor = param(
    "g",
    BuiltinParamType::Callable,
    Required,
    "Second coordinate of a parametric curve.",
);
const LIMIT: BuiltinParamDescriptor = param(
    "interval",
    BuiltinParamType::NumericArray,
    Optional,
    "Increasing endpoints. Defaults to [-5 5].",
);
const STYLE: BuiltinParamDescriptor = param(
    "options",
    BuiltinParamType::Any,
    Variadic,
    "Line specification, MeshDensity and line properties.",
);
const OUTPUTS: &[BuiltinParamDescriptor] = &[
    param(
        "h",
        BuiltinParamType::Any,
        Required,
        "Line handle or sampled x coordinates.",
    ),
    param(
        "y",
        BuiltinParamType::NumericArray,
        Optional,
        "Sampled y coordinates.",
    ),
];
const fn signature(
    label: &'static str,
    inputs: &'static [BuiltinParamDescriptor],
) -> BuiltinSignatureDescriptor {
    BuiltinSignatureDescriptor {
        label,
        inputs,
        outputs: OUTPUTS,
    }
}
pub const FPLOT_CATALOG_ENTRY:BuiltinCatalogEntry=BuiltinCatalogEntry{
    identity:BuiltinCatalogIdentity{name:"fplot"},
    provenance:BuiltinCatalogProvenance::new(file!(),module_path!()),
    descriptor:&BuiltinDescriptor{signatures:&[
        signature("fplot(f,interval,...)",&[F,LIMIT,STYLE]),
        signature("fplot(ax,f,interval,...)",&[AX,F,LIMIT,STYLE]),
        signature("fplot(f,g,interval,...)",&[F,G,LIMIT,STYLE]),
        signature("fplot(ax,f,g,interval,...)",&[AX,F,G,LIMIT,STYLE])],
        errors:&[BuiltinErrorDescriptor{code:"RM-FPLOT-INPUT",identifier:Some("RunMat:fplot:InvalidInput"),when:"A function, interval, sampling density or output request is invalid.",message:"Invalid function plot arguments"}],
        output_mode:BuiltinOutputMode::ByRequestedOutputCount,completion_policy:BuiltinCompletionPolicy::Public},
    contract:BuiltinContractDeclaration{inference_rule:BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),..PLOT_CATALOG_ENTRY.contract},
    documentation:BuiltinDocumentation{authority:BuiltinDocumentationAuthority::Catalog,title:Some("fplot"),
        keywords: &["function","curve","plot"],examples: &[crate::BuiltinExample::checked("Plot a sine wave","h = fplot(@sin,[0 2*pi]);","assert(isgraphics(h));",crate::BuiltinExampleHarness::BrowserGraphics)],
        summary:"Plot a function or a parametric curve.",description:"RunMat samples real vectorized functions on a uniform grid. Set MeshDensity to choose the number of samples. The default is 23. Request two outputs to obtain coordinates without rendering. The plotted line keeps its original samples when the axes change.",status:Some(BuiltinDocumentationStatus::Partial),..BuiltinDocumentation::EMPTY},
    integer_capabilities:&[],
    ..PLOT_CATALOG_ENTRY
};
