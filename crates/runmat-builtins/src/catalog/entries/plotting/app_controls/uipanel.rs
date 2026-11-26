//! Catalog entry for `uipanel`.

use super::shared::*;
use crate::*;

const UIPANEL_OUTPUT: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    name: "p",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "The live matlab.ui.container.Panel handle.",
}];

pub const UIPANEL_ERROR_TOO_MANY_OUTPUTS: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.UIPANEL.TOO_MANY_OUTPUTS",
    identifier: Some("RunMat:uipanel:TooManyOutputs"),
    when: "More than one output is requested.",
    message: "uipanel: too many output arguments",
};

pub const UIPANEL_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "p = uipanel",
            inputs: &[],
            outputs: UIPANEL_OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "p = uipanel(Name, Value)",
            inputs: &[PROPERTIES],
            outputs: UIPANEL_OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "p = uipanel(parent)",
            inputs: &[PARENT],
            outputs: UIPANEL_OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "p = uipanel(parent, Name, Value)",
            inputs: &[PARENT, PROPERTIES],
            outputs: UIPANEL_OUTPUT,
        },
    ],
    errors: &[UIPANEL_ERROR_TOO_MANY_OUTPUTS],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
};

pub const UIPANEL_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "uipanel" },
    category: "plotting",
    documentation: BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some("uipanel"),
        slug: Some("uipanel"),
        summary: "Create a panel container in an app.",
        description: "Use `uipanel` to group components inside a figure, tab, grid layout or another panel. The panel can show a title and a border.",
        related: &["uifigure", "uibuttongroup", "uigridlayout"],
        keywords: &["app", "panel", "container", "ui"],
        sections: &[
            BuiltinDocumentationSection {
                heading: "Properties",
                paragraphs: &["Supported properties: `Title`, `ForegroundColor`, `BackgroundColor`, `Position`, `Visible`, `Tag`, `UserData`, `HandleVisibility`, `Layout`, `ContextMenu`, `CreateFcn` and `DeleteFcn`. With no parent, `uipanel` uses the current figure, or creates a figure when there is none. A panel can be placed in a figure created with `figure`, and classic `uicontrol` controls can be placed in it or moved into it by setting their `Parent`.", "Example:\n\n```matlab\nfig = uifigure;\np = uipanel(fig, 'Title', 'Inputs', 'Position', [10 10 200 150]);\nuilabel(p, 'Text', 'Gain');\n```"],
            },
            HOST_SECTION,
        ],
        example_exemption: Some(EXAMPLE_EXEMPTION),
        links: &[BuiltinDocumentationLink {
            label: "MATLAB R2026a reference",
            target: BuiltinDocumentationLinkTarget::Source("https://www.mathworks.com/help/releases/R2026a/matlab/ref/uipanel.html"),
        }],
        introduced: Some("0.7.3"),
        status: Some(BuiltinDocumentationStatus::Partial),
        ..BuiltinDocumentation::EMPTY
    },
    descriptor: &UIPANEL_DESCRIPTOR,
    contract: CONTRACT,
    placement: PLACEMENT,
    link: LINK,
    bindings: &REQUIRED_DEFAULT_BINDING,
    extensions: &[],
    integer_capabilities: &[],
    integer_audit: None,
    suppress_auto_output: true,
};
