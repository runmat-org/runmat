use crate::catalog::inference::{argument_error, finish_fixed, known_invalid_text_scalar};
use crate::*;
use runmat_types::{CallInference, CallRequest, ObjectFact, ValueFact, ValueKindFact};

const OUTPUT: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    name: "fig",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "The live matlab.ui.Figure handle.",
}];

pub const UIFIGURE_ERROR_TOO_MANY_OUTPUTS: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.UIFIGURE.TOO_MANY_OUTPUTS",
    identifier: Some("RunMat:uifigure:TooManyOutputs"),
    when: "More than one output is requested.",
    message: "uifigure: too many output arguments",
};

pub const UIFIGURE_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "fig = uifigure",
            inputs: &[],
            outputs: OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "fig = uifigure(Name, Value, ...)",
            inputs: &[BuiltinParamDescriptor {
                name: "properties",
                ty: BuiltinParamType::NameValuePairs,
                arity: BuiltinParamArity::Variadic,
                default: None,
                description: "Figure property names and their values.",
            }],
            outputs: OUTPUT,
        },
    ],
    errors: &[UIFIGURE_ERROR_TOO_MANY_OUTPUTS],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
};

pub(super) const UIFIGURE_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "uifigure" },
    descriptor: &UIFIGURE_DESCRIPTOR,
    documentation: BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some("uifigure"),
        slug: Some("uifigure"),
        summary: "Create a figure for an application.",
        description: "Call `fig = uifigure` for a blank app figure, or set its initial properties with name-value arguments. The result is a live Figure handle.",
        related: &["figure", "get", "set", "theme"],
        keywords: &["app", "figure", "window", "graphics"],
        sections: &[
            BuiltinDocumentationSection {
                heading: "Set initial properties",
                paragraphs: &[
                    "Set `Name`, `Tag`, `Visible`, `Position`, `Color`, `NumberTitle`, `Theme`, `ThemeMode`, or `ThemeChangedFcn` when creating the figure.",
                    "`Position` is `[left bottom width height]`. Width and height must be positive. If a property is invalid, the call leaves the current figure unchanged.",
                ],
            },
            BuiltinDocumentationSection {
                heading: "Host support",
                paragraphs: &[
                    "This constructor requires an unrestricted graphics workspace. It records the figure's initial state in the graphics registry. Dedicated app-window presentation, window-style options, controls and figure callbacks remain incomplete.",
                ],
            },
        ],
        examples: &[BuiltinExample {
            id: "create-hidden-app-figure",
            title: "Create a hidden Results figure",
            program: "fig = uifigure('Name', 'Results', 'Visible', 'off');",
            display_output: None,
            compatibility: BuiltinExampleCompatibility::RunMat,
            harness: BuiltinExampleHarness::BrowserGraphics,
            fixture: BuiltinExampleFixture::None,
            requirements: BuiltinExampleRequirements::NONE,
            verification: BuiltinExampleVerification::Figure {
                minimum_figures: 1,
                assertions: "assert(strcmp(get(fig, 'Name'), 'Results'));\nassert(isempty(get(fig, 'CurrentAxes')));",
            },
        }],
        links: &[BuiltinDocumentationLink {
            label: "MATLAB R2026a reference",
            target: BuiltinDocumentationLinkTarget::External(
                "https://www.mathworks.com/help/releases/R2026a/matlab/ref/uifigure.html",
            ),
        }],
        status: Some(BuiltinDocumentationStatus::Partial),
        ..BuiltinDocumentation::EMPTY
    },
    contract: BuiltinContractDeclaration {
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
        ..super::FIGURE_CATALOG_ENTRY.contract
    },
    extensions: &[],
    integer_capabilities: &[],
    integer_audit: None,
    ..super::FIGURE_CATALOG_ENTRY
};

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    if !entry
        .descriptor
        .accepts_input_count(request.arguments.len())
    {
        diagnostics.push(argument_error(
            "RM-CATALOG-UIFIGURE-PAIRS",
            "property arguments must be name/value pairs",
            request.arguments.len() - 1,
        ));
    }
    for index in (0..request.arguments.len()).step_by(2) {
        if known_invalid_text_scalar(&request.arguments[index]) {
            diagnostics.push(argument_error(
                "RM-CATALOG-UIFIGURE-PROPERTY",
                "property names must be scalar text",
                index,
            ));
        }
    }
    finish_fixed(
        entry,
        request,
        ValueFact::scalar(ValueKindFact::Object(ObjectFact {
            class: None,
            runtime_class: Some(runmat_types::standard::FIGURE.owned()),
            properties: Default::default(),
            properties_complete: false,
            handle_semantics: Some(true),
        })),
        diagnostics,
    )
}
