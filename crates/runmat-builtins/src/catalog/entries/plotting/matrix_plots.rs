use crate::catalog::inference::{argument_error, finish_fixed_outputs};
use crate::*;
use runmat_types::{CallInference, CallRequest, DynamicReason, ValueFact};

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    let plot = entry.identity.name;
    let n = request.arguments.len();
    if !entry.descriptor.accepts_input_count(n) {
        diagnostics.push(argument_error(
            "RM-CATALOG-MATRIX-PLOT-INPUTS",
            "expected a matrix and valid plotting options",
            0,
        ));
    }
    let outputs = if !matches!(
        plot,
        "pcolor" | "surfl" | "meshz" | "waterfall" | "annotation"
    ) {
        vec![]
    } else {
        vec![ValueFact::unknown(DynamicReason::RuntimeValue)]
    };
    finish_fixed_outputs(entry, request, outputs, diagnostics)
}

const fn matrix_plot(
    examples: &'static [BuiltinExample],
    name: &'static str,
    summary: &'static str,
    description: &'static str,
    descriptor: &'static BuiltinDescriptor,
) -> BuiltinCatalogEntry {
    BuiltinCatalogEntry {
        provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
        identity: BuiltinCatalogIdentity { name },
        documentation: BuiltinDocumentation {
            authority: BuiltinDocumentationAuthority::Catalog,
            title: Some(name),
            keywords: &["graphics", "plot"],
            examples,
            summary,
            description,
            status: Some(BuiltinDocumentationStatus::Partial),
            ..BuiltinDocumentation::EMPTY
        },
        descriptor,
        contract: BuiltinContractDeclaration {
            inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
            ..super::SURF_CATALOG_ENTRY.contract
        },
        extensions: &[],
        integer_capabilities: &[],
        integer_audit: None,
        ..super::SURF_CATALOG_ENTRY
    }
}
const INPUTS: &[BuiltinParamDescriptor] = &[
    BuiltinParamDescriptor {
        name: "data",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "Input matrix or first coordinate or axes argument.",
    },
    BuiltinParamDescriptor {
        name: "args",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Variadic,
        default: None,
        description: "Remaining plot data and options.",
    },
];
const SPY_INPUTS: &[BuiltinParamDescriptor] = &[
    INPUTS[0],
    BuiltinParamDescriptor {
        name: "LineSpec",
        description: "Marker specification.",
        arity: BuiltinParamArity::Optional,
        ..INPUTS[1]
    },
    BuiltinParamDescriptor {
        name: "MarkerSize",
        description: "Positive marker size.",
        arity: BuiltinParamArity::Optional,
        ..INPUTS[1]
    },
];
pub const SPY_CATALOG_ENTRY:BuiltinCatalogEntry=matrix_plot(&[crate::BuiltinExample::checked("Show nonzero entries","spy([1 0;0 2]);","assert(isgraphics(gcf));",crate::BuiltinExampleHarness::BrowserGraphics)],"spy","Plot nonzero entries by matrix row and column.","Pass a matrix, optionally followed by a line specification and a marker size. Row numbers increase down the plot.",&BuiltinDescriptor{
signatures:&[BuiltinSignatureDescriptor{label:"spy(S, LineSpec, MarkerSize)",inputs:SPY_INPUTS,outputs:&[]}],
output_mode:BuiltinOutputMode::Fixed,completion_policy:BuiltinCompletionPolicy::Public,errors:&[]});
pub const SURFL_CATALOG_ENTRY:BuiltinCatalogEntry=matrix_plot(&[crate::BuiltinExample::checked("Shade a central peak","h = surfl([0 0 0;0 1 0;0 0 0]);","assert(isgraphics(h));",crate::BuiltinExampleHarness::BrowserGraphics)],"surfl","Shade a surface using a directional light.","Pass Z or X, Y and Z with at least three rows and columns. Supply a direction as two angles or three coordinates and optional ambient, diffuse, specular and shine coefficients. Lighting uses color data. Separate light objects are unavailable.",&BuiltinDescriptor{
signatures:&[BuiltinSignatureDescriptor{label:"s = surfl(Z, ...)",inputs:INPUTS,outputs:&[BuiltinParamDescriptor{name:"s",ty:BuiltinParamType::NumericScalar,arity:BuiltinParamArity::Required,default:None,description:"Surface handle."}]}],
output_mode:BuiltinOutputMode::Fixed,completion_policy:BuiltinCompletionPolicy::Public,errors:&[]});
pub const ANNOTATION_CATALOG_ENTRY:BuiltinCatalogEntry=matrix_plot(&[crate::BuiltinExample::checked("Draw an arrow","f = figure; h = annotation(f,'arrow',[0.2 0.8],[0.3 0.7]);","assert(isgraphics(h)); assert(get(h,'Parent') == f); assert(findall(f,'Type','arrow') == h);",crate::BuiltinExampleHarness::BrowserGraphics)],"annotation","Add a shape or text box to a figure.","Supply normalized endpoints for lines and arrows or a position vector for a text box, ellipse or rectangle. An optional leading figure selects the canvas.",&BuiltinDescriptor{
signatures:&[BuiltinSignatureDescriptor{label:"h = annotation(shape, ...)",inputs:INPUTS,outputs:&[BuiltinParamDescriptor{name:"h",ty:BuiltinParamType::Any,arity:BuiltinParamArity::Required,default:None,description:"Annotation handle."}]}],
output_mode:BuiltinOutputMode::Fixed,completion_policy:BuiltinCompletionPolicy::Public,errors:&[]});
pub const PCOLOR_CATALOG_ENTRY:BuiltinCatalogEntry=matrix_plot(&[crate::BuiltinExample::checked("Display matrix colors","h = pcolor([1 2;3 4]);","assert(isgraphics(h));",crate::BuiltinExampleHarness::BrowserGraphics)],"pcolor","Plot matrix colors on a flat surface.","Pass C alone or X, Y and C. The view looks down on the grid. An optional first axes argument selects the target.",&BuiltinDescriptor{
signatures:&[BuiltinSignatureDescriptor{label:"s = pcolor(C, ...)",inputs:INPUTS,outputs:&[BuiltinParamDescriptor{name:"s",ty:BuiltinParamType::NumericScalar,arity:BuiltinParamArity::Required,default:None,description:"Surface handle."}]}],
output_mode:BuiltinOutputMode::Fixed,completion_policy:BuiltinCompletionPolicy::Public,errors:&[]});
const ALPHA_INPUTS: &[BuiltinParamDescriptor] = &[
    BuiltinParamDescriptor {
        name: "h",
        description: "Graphics target.",
        ..INPUTS[0]
    },
    BuiltinParamDescriptor {
        name: "opacity",
        description: "Opacity from zero to one.",
        ..INPUTS[0]
    },
];
pub const ALPHA_CATALOG_ENTRY:BuiltinCatalogEntry=matrix_plot(&[crate::BuiltinExample::checked("Set surface opacity","pcolor([1 2;3 4]); alpha(0.5);","assert(isgraphics(gcf));",crate::BuiltinExampleHarness::BrowserGraphics)],"alpha","Set uniform opacity on supported plots.","Pass a number from zero to one. Target an axes or chart with an optional first numeric handle. Applies to surfaces, patches, histograms and scatter plots.",&BuiltinDescriptor{
signatures:&[BuiltinSignatureDescriptor{label:"alpha(opacity)",inputs:&[BuiltinParamDescriptor{name:"opacity",ty:BuiltinParamType::Any,arity:BuiltinParamArity::Required,default:None,description:"Opacity from zero to one."}],outputs:&[]},BuiltinSignatureDescriptor{label:"alpha(h, opacity)",inputs:ALPHA_INPUTS,outputs:&[]}],
output_mode:BuiltinOutputMode::Fixed,completion_policy:BuiltinCompletionPolicy::Public,errors:&[]});
pub(super) const ENTRIES: &[&BuiltinCatalogEntry] = &[
    &ALPHA_CATALOG_ENTRY,
    &SPY_CATALOG_ENTRY,
    &PCOLOR_CATALOG_ENTRY,
    &ANNOTATION_CATALOG_ENTRY,
    &SURFL_CATALOG_ENTRY,
    &MESHZ_CATALOG_ENTRY,
    &WATERFALL_CATALOG_ENTRY,
];

const fn grid_parameter(name: &'static str, description: &'static str) -> BuiltinParamDescriptor {
    BuiltinParamDescriptor {
        name,
        description,
        ..INPUTS[0]
    }
}
const AX: BuiltinParamDescriptor = grid_parameter("ax", "Target axes.");
const X: BuiltinParamDescriptor = grid_parameter("X", "Grid or one coordinate for each column.");
const Y: BuiltinParamDescriptor = grid_parameter("Y", "Grid or one coordinate for each row.");
const Z: BuiltinParamDescriptor =
    grid_parameter("Z", "Matrix of heights with at least two rows and columns.");
const C: BuiltinParamDescriptor = BuiltinParamDescriptor {
    arity: BuiltinParamArity::Optional,
    ..grid_parameter("C", "Color values at grid points.")
};
const OPTIONS: BuiltinParamDescriptor = BuiltinParamDescriptor {
    description: "Graphics property names and values.",
    ..INPUTS[1]
};
const GRID_OUTPUTS: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    name: "h",
    description: "Graphics handle.",
    ty: BuiltinParamType::NumericScalar,
    ..INPUTS[0]
}];
const fn grid_form(
    label: &'static str,
    inputs: &'static [BuiltinParamDescriptor],
) -> BuiltinSignatureDescriptor {
    BuiltinSignatureDescriptor {
        label,
        inputs,
        outputs: GRID_OUTPUTS,
    }
}
macro_rules! curtain_plot {
    ($name:literal,$summary:literal,$kind:literal) => {
        matrix_plot(&[BuiltinExample::checked("Plot a grid of heights",concat!("h = ",$name,"([1 4 2; 3 2 5]);"),concat!("assert(isgraphics(h, '",$kind,"'));"),BuiltinExampleHarness::BrowserGraphics)],
            $name,$summary,"Supply Z alone to use column and row indices as coordinates. Pass X and Y before Z to choose coordinates. An optional color array follows Z.",
            &BuiltinDescriptor{
                signatures:&[
                    grid_form(concat!("h = ",$name,"(Z,C,...)"),&[Z,C,OPTIONS]),
                    grid_form(concat!("h = ",$name,"(X,Y,Z,C,...)"),&[X,Y,Z,C,OPTIONS]),
                    grid_form(concat!("h = ",$name,"(ax,Z,C,...)"),&[AX,Z,C,OPTIONS]),
                    grid_form(concat!("h = ",$name,"(ax,X,Y,Z,C,...)"),&[AX,X,Y,Z,C,OPTIONS]),
                ],output_mode:BuiltinOutputMode::Fixed,completion_policy:BuiltinCompletionPolicy::Public,errors:&[COORDINATE_ERROR_TOO_MANY_OUTPUTS]})
    };
}
pub const MESHZ_CATALOG_ENTRY: BuiltinCatalogEntry = curtain_plot!(
    "meshz",
    "Draw a mesh with a curtain around its perimeter.",
    "surface"
);
pub const WATERFALL_CATALOG_ENTRY: BuiltinCatalogEntry = curtain_plot!(
    "waterfall",
    "Draw each grid row as a patch extending down to the lowest height.",
    "patch"
);
