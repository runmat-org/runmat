use super::*;
use crate::catalog::inference::{argument_error, finish_fixed_outputs};
use runmat_types::*;
fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut errors = Vec::new();
    if !entry
        .descriptor
        .accepts_input_count(request.arguments.len())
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
        "nexttile" => vec![ValueFact::proven(
            ValueKindFact::Object(ObjectFact {
                class: None,
                runtime_class: Some(runmat_types::standard::AXES.owned()),
                properties: Default::default(),
                properties_complete: false,
                handle_semantics: Some(true),
            }),
            ShapeFact::Scalar,
            StorageFact::Opaque,
        )],
        "getframe" => {
            let fields = ["cdata", "colormap"]
                .into_iter()
                .map(|name| (name.into(), ValueFact::unknown(DynamicReason::RuntimeValue)))
                .collect();
            vec![ValueFact::scalar(ValueKindFact::Struct(
                StructFact::scalar(fields, true),
            ))]
        }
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
    ($id:ident,$name:literal,$examples:expr,$summary:literal,$base:ident,$label:literal,[$($arg:expr),*],[$($output:expr),*] $(, $extra:expr)?)=>{
        pub const $id:BuiltinCatalogEntry=BuiltinCatalogEntry{
            identity:BuiltinCatalogIdentity{name:$name},
            provenance:BuiltinCatalogProvenance::new(file!(),module_path!()),
            descriptor:&BuiltinDescriptor{signatures:&[BuiltinSignatureDescriptor{label:$label,inputs:&[$($arg),*],outputs:&[$($output),*]} $(,$extra)?],errors:ERRORS,output_mode:BuiltinOutputMode::Fixed,completion_policy:BuiltinCompletionPolicy::Public},
            contract:BuiltinContractDeclaration{inference_rule:BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),..$base.contract},
            extensions:&[],integer_capabilities:&[],
            documentation:BuiltinDocumentation{
                authority:BuiltinDocumentationAuthority::Catalog,title:Some($name),keywords: &["graphics","layout"],examples: $examples,summary:$summary,
                description:"Create a fixed grid in the current figure with tiledlayout(m,n). Use nexttile to select the first vacant tile or specify an index and a [rows columns] span. Export a figure, layout or individual axes to PNG with an optional Resolution in dots per inch. The grid size stays fixed.",
                status:Some(BuiltinDocumentationStatus::Partial),
                ..BuiltinDocumentation::EMPTY},
            ..$base
        };
    }
}
layout!(
    TILEDLAYOUT_CATALOG_ENTRY,
    "tiledlayout",
    &[crate::BuiltinExample::checked(
        "Create a two-panel layout",
        "t = tiledlayout(1,2); a = nexttile(t,1);",
        "assert(nexttile(t,1)==a);",
        crate::BuiltinExampleHarness::BrowserGraphics
    )],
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
    &[crate::BuiltinExample::checked(
        "Return to the first tile",
        "t = tiledlayout(1,2); a = nexttile(t,1); b = nexttile(t,2);",
        "assert(nexttile(t,1)==a);",
        crate::BuiltinExampleHarness::BrowserGraphics
    )],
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
    &[crate::BuiltinExample::checked(
        "Export a tiled figure",
        "t = tiledlayout(1,1); nexttile(t); plot(1:3); exportgraphics(t,'chart.png');",
        "assert(isfile('chart.png'));",
        crate::BuiltinExampleHarness::NativeFilesystem
    )],
    "Write a figure, layout or axes to PNG.",
    PRINT_CATALOG_ENTRY,
    "exportgraphics(target,filename,'Resolution',dpi)",
    [
        param("target", "Figure or layout.", Required),
        param("filename", "PNG file.", Required),
        param("option", "Resolution.", Required),
        param("dpi", "Dots per inch.", Required)
    ],
    [],
    BuiltinSignatureDescriptor {
        label: "exportgraphics(target,filename)",
        inputs: &[
            param("target", "Figure or layout.", Required),
            param("filename", "PNG file.", Required)
        ],
        outputs: &[],
    }
);

pub const GETFRAME_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    identity: BuiltinCatalogIdentity { name: "getframe" },
    descriptor: &BuiltinDescriptor {
        signatures: &[BuiltinSignatureDescriptor {
            label: "frame = getframe(target,rect)",
            inputs: &[
                param(
                    "target",
                    "Axes or figure. Defaults to the current axes.",
                    Optional,
                ),
                param(
                    "rect",
                    "Pixel rectangle relative to the lower left of the target.",
                    Optional,
                ),
            ],
            outputs: &[param("frame", "RGB pixels and empty colormap.", Required)],
        }],
        errors: &[
            BuiltinErrorDescriptor {
                code: "RM.GETFRAME.INPUT",
                identifier: Some("RunMat:getframe:InvalidInput"),
                when: "The target or pixel rectangle is invalid.",
                message: "Invalid frame capture.",
            },
            BuiltinErrorDescriptor {
                code: "RM.GETFRAME.OUTPUTS",
                identifier: Some("RunMat:graphics:TooManyOutputs"),
                when: "More than one output is requested.",
                message: "Too many output arguments",
            },
        ],
        output_mode: BuiltinOutputMode::Fixed,
        completion_policy: BuiltinCompletionPolicy::Public,
    },
    documentation: BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some("getframe"),
        keywords: &["figure", "pixels", "capture"],
        examples: &[crate::BuiltinExample::checked(
            "Capture a line plot",
            "f = figure; plot([1 2],[2 4]); fr = getframe(f);",
            "assert(isa(fr.cdata,'uint8'));",
            crate::BuiltinExampleHarness::BrowserGraphics,
        )],

        summary: "Capture a figure or axes as RGB pixels.",
        description: concat!(
    "Capture the current axes with getframe() or pass a figure handle for the entire figure. ",
    "Use [left bottom width height] in logical pixels to crop inside the figure. ",
    "The frame contains a uint8 cdata array and an empty colormap."
),
        status: Some(BuiltinDocumentationStatus::Partial),
        ..BuiltinDocumentation::EMPTY
    },
    contract: BuiltinContractDeclaration {
        semantic_kind: BuiltinSemanticKind::General,
        effects: &[
            EffectKind::EnvironmentRead,
            EffectKind::UserInterface,
            EffectKind::HostCallback,
            EffectKind::MaySuspend,
            EffectKind::MayThrow,
        ],
        capabilities: &[CapabilityRequirement::UserInterface],
        ..EXPORTGRAPHICS_CATALOG_ENTRY.contract
    },
    ..EXPORTGRAPHICS_CATALOG_ENTRY
};
