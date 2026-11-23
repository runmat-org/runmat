//! Catalog entry for `uibutton`.

use super::shared::*;
use crate::*;

const UIBUTTON_OUTPUT: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    name: "btn",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "The live matlab.ui.control.Button or matlab.ui.control.StateButton handle.",
}];

pub const UIBUTTON_ERROR_TOO_MANY_OUTPUTS: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.UIBUTTON.TOO_MANY_OUTPUTS",
    identifier: Some("RunMat:uibutton:TooManyOutputs"),
    when: "More than one output is requested.",
    message: "uibutton: too many output arguments",
};

pub const UIBUTTON_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "btn = uibutton",
            inputs: &[],
            outputs: UIBUTTON_OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "btn = uibutton(style)",
            inputs: &[STYLE],
            outputs: UIBUTTON_OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "btn = uibutton(parent)",
            inputs: &[PARENT],
            outputs: UIBUTTON_OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "btn = uibutton(parent, style)",
            inputs: &[PARENT, STYLE],
            outputs: UIBUTTON_OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "btn = uibutton(___, Name, Value)",
            inputs: &[PARENT_OPTIONAL, PROPERTIES],
            outputs: UIBUTTON_OUTPUT,
        },
    ],
    errors: &[UIBUTTON_ERROR_TOO_MANY_OUTPUTS],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
};

pub const UIBUTTON_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "uibutton" },
    category: "plotting",
    documentation: BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some("uibutton"),
        slug: Some("uibutton"),
        summary: "Create a push button or state button in an app.",
        description: "Use `uibutton` to add a push button that runs `ButtonPushedFcn` when clicked, or a state button (`'state'`) that toggles its logical `Value` and runs `ValueChangedFcn`.",
        related: &["uifigure", "uicheckbox", "uilabel"],
        keywords: &["app", "button", "callback", "ui"],
        sections: &[
            BuiltinDocumentationSection {
                heading: "Properties",
                paragraphs: &["Supported properties: `Text`, `Value` (state buttons), `Position`, `FontName`, `FontSize`, `FontWeight`, `FontAngle`, `FontColor`, `BackgroundColor`, `HorizontalAlignment`, `VerticalAlignment`, `Tooltip`, `Visible`, `Enable`, `Tag`, `UserData`, `HandleVisibility`, `Layout`, `ContextMenu`, `ButtonPushedFcn`, `ValueChangedFcn`, `CreateFcn` and `DeleteFcn`. The style is `'push'` (default) or `'state'`.", "Example:\n\n```matlab\nfig = uifigure;\nbtn = uibutton(fig, 'Text', 'Run', 'Position', [20 20 100 22]);\nbtn.ButtonPushedFcn = @(src, event) disp('clicked');\n```"],
            },
            HOST_SECTION,
        ],
        example_exemption: Some(EXAMPLE_EXEMPTION),
        links: &[BuiltinDocumentationLink {
            label: "MATLAB R2026a reference",
            target: BuiltinDocumentationLinkTarget::Source("https://www.mathworks.com/help/releases/R2026a/matlab/ref/uibutton.html"),
        }],
        introduced: Some("0.7.3"),
        status: Some(BuiltinDocumentationStatus::Partial),
        ..BuiltinDocumentation::EMPTY
    },
    descriptor: &UIBUTTON_DESCRIPTOR,
    contract: CONTRACT,
    placement: PLACEMENT,
    link: LINK,
    bindings: &REQUIRED_DEFAULT_BINDING,
    extensions: &[],
    integer_capabilities: &[],
    integer_audit: None,
    suppress_auto_output: true,
};
