use super::*;
use crate::catalog::inference::{argument_error, default_double_scalar, finish_fixed_outputs};
use runmat_types::*;
fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let s = &entry.descriptor.signatures[0];
    let min = s
        .inputs
        .iter()
        .filter(|p| matches!(p.arity, Required))
        .count();
    let mut errors = Vec::new();
    if !(min..=s.inputs.len()).contains(&request.arguments.len())
        || (entry.identity.name == "exportgraphics" && request.arguments.len() == 3)
    {
        errors.push(argument_error(
            "RM-LAYOUT-ARITY",
            "Incorrect number of graphics arguments",
            0,
        ));
    }
    let outputs = match entry.identity.name {
        "tiledlayout" => vec![ValueFact::proven(
            ValueKindFact::Object(ObjectFact {
                class: None,
                runtime_class: Some(
                    StaticClassIdentity::new("matlab.graphics.layout.TiledChartLayout").owned(),
                ),
                properties: Default::default(),
                properties_complete: false,
                handle_semantics: Some(false),
            }),
            ShapeFact::Scalar,
            StorageFact::Opaque,
        )],
        "nexttile" => vec![default_double_scalar()],
        _ => vec![],
    };
    finish_fixed_outputs(entry, request, outputs, errors)
}
const fn param(
    name: &'static str,
    description: &'static str,
    arity: BuiltinParamArity,
) -> BuiltinParamDescriptor {
    BuiltinParamDescriptor {
        name,
        description,
        ty: BuiltinParamType::Any,
        arity,
        default: None,
    }
}
const ERRORS: &[BuiltinErrorDescriptor] = &[
    BuiltinErrorDescriptor {
        code: "RM.LAYOUT.ARGUMENT",
        identifier: Some("RunMat:graphics:InvalidLayout"),
        when: "A grid, tile or export target is invalid.",
        message: "Invalid graphics target",
    },
    BuiltinErrorDescriptor {
        code: "RM.LAYOUT.OUTPUTS",
        identifier: Some("RunMat:graphics:TooManyOutputs"),
        when: "The call requests more results than the operation provides.",
        message: "Too many output arguments",
    },
];
use BuiltinParamArity::{Optional, Required};
macro_rules! layout {
    ($id:ident,$name:literal,$summary:literal,$base:ident,$label:literal,[$($arg:expr),*],[$($output:expr),*])=>{
        pub const $id:BuiltinCatalogEntry=BuiltinCatalogEntry{
            identity:BuiltinCatalogIdentity{name:$name},
            provenance:BuiltinCatalogProvenance::new(file!(),module_path!()),
            descriptor:&BuiltinDescriptor{signatures:&[BuiltinSignatureDescriptor{label:$label,inputs:&[$($arg),*],outputs:&[$($output),*]}],errors:ERRORS,output_mode:BuiltinOutputMode::Fixed,completion_policy:BuiltinCompletionPolicy::Public},
            contract:BuiltinContractDeclaration{inference_rule:BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),..$base.contract},
            extensions:&[],integer_capabilities:&[],
            documentation:BuiltinDocumentation{
                authority:BuiltinDocumentationAuthority::Catalog,title:Some($name),summary:$summary,
                description:"Create a fixed grid in the current figure with tiledlayout(m,n). Use nexttile to select the first vacant tile or specify an index and a [rows columns] span. Export the whole figure or layout to PNG with an optional Resolution in dots per inch. Automatic grid resizing and single-axis export are unavailable.",
                status:Some(BuiltinDocumentationStatus::Partial),
                ..BuiltinDocumentation::EMPTY},
            ..$base
        };
    }
}
layout!(
    TILEDLAYOUT_CATALOG_ENTRY,
    "tiledlayout",
    "Replace the current figure contents with a fixed grid.",
    SUBPLOT_CATALOG_ENTRY,
    "t = tiledlayout(m,n)",
    [
        param("m", "Rows.", Required),
        param("n", "Columns.", Required)
    ],
    [param("t", "Layout.", Required)]
);
layout!(
    NEXTTILE_CATALOG_ENTRY,
    "nexttile",
    "Select or create axes in a chart grid.",
    SUBPLOT_CATALOG_ENTRY,
    "ax = nexttile(t,index,span)",
    [
        param("t", "Layout.", Optional),
        param("index", "One-based tile number.", Optional),
        param("span", "Row and column span.", Optional)
    ],
    [param("ax", "Axes handle.", Required)]
);
layout!(
    EXPORTGRAPHICS_CATALOG_ENTRY,
    "exportgraphics",
    "Write a figure or layout to PNG.",
    PRINT_CATALOG_ENTRY,
    "exportgraphics(target,filename,'Resolution',dpi)",
    [
        param("target", "Figure or layout.", Required),
        param("filename", "PNG file.", Required),
        param("option", "Resolution.", Optional),
        param("dpi", "Dots per inch.", Optional)
    ],
    []
);
