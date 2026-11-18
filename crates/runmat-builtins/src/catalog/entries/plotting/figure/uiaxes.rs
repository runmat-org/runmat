use crate::catalog::inference::{
    argument_error, finish_fixed, known_invalid_scalar_object_handle, known_invalid_text_scalar,
};
use crate::*;
use runmat_types::{standard, CallInference, CallRequest, ObjectFact, ValueFact, ValueKindFact};

const PARENT: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "parent",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "A live app figure.",
};
const PROPERTIES: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "properties",
    ty: BuiltinParamType::PropertyName,
    arity: BuiltinParamArity::Variadic,
    default: None,
    description: "Initial property names and values.",
};
const OUTPUT: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    name: "ax",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "The live matlab.ui.control.UIAxes handle.",
}];

pub const UIAXES_ERROR_TOO_MANY_OUTPUTS: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.UIAXES.TOO_MANY_OUTPUTS",
    identifier: Some("RunMat:uiaxes:TooManyOutputs"),
    when: "More than one output is requested.",
    message: "uiaxes: too many output arguments",
};

pub const UIAXES_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "ax = uiaxes",
            inputs: &[],
            outputs: OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "ax = uiaxes(Name, Value, ...)",
            inputs: &[PROPERTIES],
            outputs: OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "ax = uiaxes(parent)",
            inputs: &[PARENT],
            outputs: OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "ax = uiaxes(parent, Name, Value, ...)",
            inputs: &[PARENT, PROPERTIES],
            outputs: OUTPUT,
        },
    ],
    errors: &[UIAXES_ERROR_TOO_MANY_OUTPUTS],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
};

pub(super) const UIAXES_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "uiaxes" },
    descriptor: &UIAXES_DESCRIPTOR,
    documentation: BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some("uiaxes"),
        slug: Some("uiaxes"),
        summary: "Create Cartesian axes for an app.",
        description: "Pass an app figure to add axes to it. When you omit the parent, RunMat creates a new app figure. Pass the returned axes handle to plotting functions such as `plot`.",
        related: &["axes", "uifigure", "plot"],
        keywords: &["app", "axes", "graphics"],
        sections: &[BuiltinDocumentationSection {
            heading: "Supported parents and initial properties",
            paragraphs: &[
                "RunMat currently supports app figures as parents. Constructor options include `Position` (`OuterPosition`), `Units`, `XLim`, `YLim`, `ZLim`, `FontSize`, `Visible`, and `Box`. The initial position is `[10 10 400 300]` in pixels.",
                "You can use pixels, normalized coordinates, inches, centimeters, or points. Changing `Units` converts the current rectangle using the parent figure dimensions and a scale of 96 logical pixels per inch. Set `Units` before `Position` to give a rectangle in the new units. Character units require host font metrics and are not available yet.",
                "The default `NextPlot` is `'replacechildren'`: a new plot clears children with visible handles and preserves axes settings such as limits. Use `'add'` to keep earlier plots, or `'replace'` to reset the selected axes. `'replaceall'` resets both sides of a shared two-sided axes if present.",
                "Panel, tab, grid and tiled-layout parents, additional properties and callbacks are still in development.",
            ],
        }],
        examples: &[BuiltinExample {
            id: "plot-in-app-axes",
            title: "Plot in an app figure",
            program: "fig = uifigure('Visible', 'off');\nax = uiaxes(fig, 'XLim', [0 3]);\nplot(ax, [1 2 3], [1 4 9]);",
            display_output: None,
            compatibility: BuiltinExampleCompatibility::RunMat,
            harness: BuiltinExampleHarness::BrowserGraphics,
            fixture: BuiltinExampleFixture::None,
            requirements: BuiltinExampleRequirements::NONE,
            verification: BuiltinExampleVerification::Figure {
                minimum_figures: 1,
                assertions: "assert(strcmp(class(ax), 'matlab.ui.control.UIAxes'));",
            },
        }],
        links: &[BuiltinDocumentationLink {
            label: "MATLAB R2026a reference",
            target: BuiltinDocumentationLinkTarget::External(
                "https://www.mathworks.com/help/releases/R2026a/matlab/ref/uiaxes.html",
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
    let args = &request.arguments;
    let mut diagnostics = Vec::new();
    let has_parent = args.first().is_some_and(|first| match first.kind {
        ValueKindFact::Object(_) => true,
        ValueKindFact::Unknown => !args.len().is_multiple_of(2),
        _ => false,
    });
    let offset = usize::from(has_parent);
    if has_parent && known_invalid_scalar_object_handle(&args[0], &[standard::FIGURE]) {
        diagnostics.push(argument_error(
            "RM-CATALOG-UIAXES-PARENT",
            "parent must be a scalar Figure handle",
            0,
        ));
    }
    if !(args.len() - offset).is_multiple_of(2) {
        diagnostics.push(argument_error(
            "RM-CATALOG-UIAXES-PAIRS",
            "property arguments must be name/value pairs",
            args.len() - 1,
        ));
    }
    for index in (offset..args.len()).step_by(2) {
        if known_invalid_text_scalar(&args[index]) {
            diagnostics.push(argument_error(
                "RM-CATALOG-UIAXES-PROPERTY",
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
            runtime_class: Some(standard::UI_AXES.owned()),
            properties: Default::default(),
            properties_complete: false,
            handle_semantics: Some(true),
        })),
        diagnostics,
    )
}
