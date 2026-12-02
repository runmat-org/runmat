use crate::catalog::inference::{argument_error, finish_fixed};
use crate::*;
use runmat_types::{
    CallInference, CallRequest, EffectKind, ObjectFact, ShapeFact, StaticClassIdentity,
    StorageFact, ValueFact, ValueKindFact,
};

const fn param(name: &'static str, description: &'static str) -> BuiltinParamDescriptor {
    BuiltinParamDescriptor {
        name,
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description,
    }
}

const FIGURE: BuiltinParamDescriptor = param(
    "fig",
    "Figure or array of figures. Omit it to use the current figure.",
);
const PALETTE: BuiltinParamDescriptor = param(
    "style",
    "'light', 'dark', 'auto', or a GraphicsTheme returned by theme.",
);
const OUTPUTS: &[BuiltinParamDescriptor] = &[param(
    "gt",
    "The effective GraphicsTheme for each selected figure.",
)];

const fn signature(
    label: &'static str,
    inputs: &'static [BuiltinParamDescriptor],
    outputs: &'static [BuiltinParamDescriptor],
) -> BuiltinSignatureDescriptor {
    BuiltinSignatureDescriptor {
        label,
        inputs,
        outputs,
    }
}

const DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        signature("gt = theme", &[], OUTPUTS),
        signature("gt = theme(fig)", &[FIGURE], OUTPUTS),
        signature("theme(style)", &[PALETTE], &[]),
        signature("theme(fig, style)", &[FIGURE, PALETTE], &[]),
        signature("gt = theme(style)", &[PALETTE], OUTPUTS),
        signature("gt = theme(fig, style)", &[FIGURE, PALETTE], OUTPUTS),
    ],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[BuiltinErrorDescriptor {
        code: "RM.THEME.INVALID_ARGUMENT",
        identifier: None,
        when: "The selection is invalid, or the number of inputs or outputs is invalid.",
        message: "Invalid figure theme arguments.",
    }],
};

pub(super) const THEME_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "theme" },
    descriptor: &DESCRIPTOR,
    documentation: BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some("theme"),
        slug: Some("theme"),
        summary: "Read or change a figure's color theme.",
        description: "Call `theme('dark')` to use RunMat's dark palette for the current figure. Pass a figure or an array of figures as the first input to change only those figures. Use `'auto'` to follow the host palette.",
        related: &["figure", "gcf", "get", "set"],
        keywords: &["figure", "theme", "color", "dark mode"],
        sections: &[
            BuiltinDocumentationSection {
                heading: "Read or copy a theme",
                paragraphs: &[
                    "`gt = theme(fig)` returns the effective theme. Read `gt.Name` or `gt.BaseColorStyle`, or pass `gt` to `theme(otherFigure, gt)` to apply the same palette elsewhere.",
                    "An explicit palette sets the figure's `ThemeMode` to `'manual'`. Set `ThemeMode` back to `'auto'` to follow the host. The `Theme` property takes an explicit palette or a GraphicsTheme.",
                ],
            },
            BuiltinDocumentationSection {
                heading: "Host support",
                paragraphs: &[
                    "RunMat uses its own figure palettes and keeps the host's typography and layout. Theme reads and `theme` require an unrestricted graphics workspace.",
                ],
            },
            BuiltinDocumentationSection {
                heading: "Run code when the theme changes",
                paragraphs: &[
                    "Set the figure's `ThemeChangedFcn` to a function handle, a cell array whose first element is a function handle, or a command character vector. RunMat runs it after `theme(fig, ...)`, `fig.Theme = ...` or `set(fig, 'Theme', ...)` changes the palette the figure shows. Setting the palette the figure already shows does not run the callback.",
                    "A function handle receives the figure and a `matlab.ui.eventdata.ThemeChangedData` object with `Theme` and `PreviousTheme` (GraphicsTheme objects), `Source` (the figure) and `EventName` (`'ThemeChanged'`). Extra cell array elements follow those two inputs. A command runs in the base workspace and receives no inputs. Set `ThemeChangedFcn` to `''` to remove the callback.",
                    "A figure in `ThemeMode` `'auto'` also follows the host palette. When the host switches between a light and a dark palette, RunMat queues `ThemeChangedFcn` for each such figure and runs it the next time the session processes graphics callbacks, as it does for a button press callback, for example during `drawnow`. If the host switches back before the callback runs, the callback does not run.",
                ],
            },
        ],
        examples: &[BuiltinExample {
            id: "theme-changed-callback",
            title: "Record theme changes with ThemeChangedFcn",
            program: "fig = figure('Visible', 'off');\ntheme(fig, 'light');\nfig.ThemeChangedFcn = @(src, event) set(src, 'Name', ...\n    [event.PreviousTheme.BaseColorStyle ' to ' event.Theme.BaseColorStyle]);\ntheme(fig, 'dark');\nchange = fig.Name",
            display_output: None,
            compatibility: BuiltinExampleCompatibility::RunMat,
            harness: BuiltinExampleHarness::BrowserGraphics,
            fixture: BuiltinExampleFixture::None,
            requirements: BuiltinExampleRequirements::NONE,
            verification: BuiltinExampleVerification::Figure {
                minimum_figures: 1,
                assertions: "assert(strcmp(change, 'light to dark'));",
            },
        }, BuiltinExample {
            id: "copy-figure-palette",
            title: "Use the same palette in two figures",
            program: "first = figure('Visible', 'off');\nsecond = figure('Visible', 'off');\ngt = theme(first, 'dark');\ntheme(second, gt);\nsecondTheme = theme(second);",
            display_output: None,
            compatibility: BuiltinExampleCompatibility::RunMat,
            harness: BuiltinExampleHarness::BrowserGraphics,
            fixture: BuiltinExampleFixture::None,
            requirements: BuiltinExampleRequirements::NONE,
            verification: BuiltinExampleVerification::Figure {
                minimum_figures: 2,
                assertions: "assert(strcmp(secondTheme.BaseColorStyle, 'dark'));",
            },
        }],
        status: Some(BuiltinDocumentationStatus::Partial),
        ..BuiltinDocumentation::EMPTY
    },
    contract: BuiltinContractDeclaration {
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
        async_behavior: BuiltinAsyncBehavior::MaySuspend,
        effects: &[
            EffectKind::EnvironmentRead,
            EffectKind::UserInterface,
            EffectKind::HostCallback,
            EffectKind::MaySuspend,
            EffectKind::MayThrow,
        ],
        ..super::FIGURE_CATALOG_ENTRY.contract
    },
    extensions: &[],
    integer_capabilities: &[],
    integer_audit: Some(&BuiltinIntegerAuditDescriptor {
        kind: BuiltinIntegerAuditKind::NotApplicable,
        canonical_builtin: None,
        notes: "The only numeric input is the compatibility figure-handle alias.",
    }),
    ..super::FIGURE_CATALOG_ENTRY
};

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let diagnostics = if request.arguments.len() > 2 {
        vec![argument_error(
            "RM.THEME.ARITY",
            "theme takes at most two inputs",
            2,
        )]
    } else {
        vec![]
    };
    let shape = if request.arguments.is_empty() {
        ShapeFact::Scalar
    } else {
        ShapeFact::Unknown
    };
    let properties = ["Name", "BaseColorStyle"]
        .into_iter()
        .map(|name| {
            (
                name.into(),
                ValueFact::proven(
                    ValueKindFact::Character,
                    ShapeFact::from(vec![Some(1), None]),
                    StorageFact::Dense,
                ),
            )
        })
        .collect();
    finish_fixed(
        entry,
        request,
        ValueFact::proven(
            ValueKindFact::Object(ObjectFact {
                class: None,
                runtime_class: Some(StaticClassIdentity::new("GraphicsTheme").owned()),
                properties,
                properties_complete: false,
                handle_semantics: Some(false),
            }),
            shape,
            StorageFact::Dense,
        ),
        diagnostics,
    )
}
