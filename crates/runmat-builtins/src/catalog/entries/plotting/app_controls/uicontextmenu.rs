//! Catalog entry for `uicontextmenu`.

use super::shared::*;
use crate::*;

const UICONTEXTMENU_OUTPUT: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    name: "cm",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "The live matlab.ui.container.ContextMenu handle.",
}];

pub const UICONTEXTMENU_ERROR_TOO_MANY_OUTPUTS: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.UICONTEXTMENU.TOO_MANY_OUTPUTS",
    identifier: Some("RunMat:uicontextmenu:TooManyOutputs"),
    when: "More than one output is requested.",
    message: "uicontextmenu: too many output arguments",
};

pub const UICONTEXTMENU_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "cm = uicontextmenu",
            inputs: &[],
            outputs: UICONTEXTMENU_OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "cm = uicontextmenu(parent)",
            inputs: &[PARENT],
            outputs: UICONTEXTMENU_OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "cm = uicontextmenu(___, Name, Value)",
            inputs: &[PARENT_OPTIONAL, PROPERTIES],
            outputs: UICONTEXTMENU_OUTPUT,
        },
    ],
    errors: &[UICONTEXTMENU_ERROR_TOO_MANY_OUTPUTS],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
};

pub const UICONTEXTMENU_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "uicontextmenu" },
    category: "plotting",
    documentation: BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some("uicontextmenu"),
        slug: Some("uicontextmenu"),
        summary: "Create a context menu.",
        description: "Use `uicontextmenu` to create a right-click menu in a figure. Add items with `uimenu(cm, ...)` and assign the menu to a component's `ContextMenu` property.",
        related: &["uimenu", "uifigure", "uibutton"],
        keywords: &["app", "menu", "context", "right-click", "ui"],
        sections: &[
            BuiltinDocumentationSection {
                heading: "Properties",
                paragraphs: &["Supported properties: `Tag`, `UserData`, `HandleVisibility`, `ContextMenuOpeningFcn`, `CreateFcn` and `DeleteFcn`. The parent must be the figure that holds the components that use the menu.", "Example:\n\n```matlab\nfig = uifigure;\ncm = uicontextmenu(fig);\nuimenu(cm, 'Text', 'Reset');\nbtn = uibutton(fig, 'ContextMenu', cm);\n```"],
            },
            HOST_SECTION,
        ],
        example_exemption: Some(EXAMPLE_EXEMPTION),
        links: &[BuiltinDocumentationLink {
            label: "MATLAB R2026a reference",
            target: BuiltinDocumentationLinkTarget::Source("https://www.mathworks.com/help/releases/R2026a/matlab/ref/uicontextmenu.html"),
        }],
        introduced: Some("0.7.3"),
        status: Some(BuiltinDocumentationStatus::Partial),
        ..BuiltinDocumentation::EMPTY
    },
    descriptor: &UICONTEXTMENU_DESCRIPTOR,
    contract: CONTRACT,
    placement: PLACEMENT,
    link: LINK,
    bindings: &REQUIRED_DEFAULT_BINDING,
    extensions: &[],
    integer_capabilities: &[],
    integer_audit: None,
    suppress_auto_output: true,
};
