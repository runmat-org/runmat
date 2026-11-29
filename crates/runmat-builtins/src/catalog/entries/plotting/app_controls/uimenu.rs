//! Catalog entry for `uimenu`.

use super::shared::*;
use crate::*;

const UIMENU_OUTPUT: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    name: "m",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "The live matlab.ui.container.Menu handle.",
}];

pub const UIMENU_ERROR_TOO_MANY_OUTPUTS: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.UIMENU.TOO_MANY_OUTPUTS",
    identifier: Some("RunMat:uimenu:TooManyOutputs"),
    when: "More than one output is requested.",
    message: "uimenu: too many output arguments",
};

pub const UIMENU_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "m = uimenu",
            inputs: &[],
            outputs: UIMENU_OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "m = uimenu(Name, Value)",
            inputs: &[PROPERTIES],
            outputs: UIMENU_OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "m = uimenu(parent)",
            inputs: &[PARENT],
            outputs: UIMENU_OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "m = uimenu(parent, Name, Value)",
            inputs: &[PARENT, PROPERTIES],
            outputs: UIMENU_OUTPUT,
        },
    ],
    errors: &[UIMENU_ERROR_TOO_MANY_OUTPUTS],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
};

pub const UIMENU_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "uimenu" },
    category: "plotting",
    documentation: BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some("uimenu"),
        slug: Some("uimenu"),
        summary: "Create a menu or menu item.",
        description: "Use `uimenu` with a figure parent to add a top-level menu to its menu bar. Use a menu or context menu as the parent to add an item. `MenuSelectedFcn` runs when the user chooses the item.",
        related: &["uicontextmenu", "uifigure", "figure"],
        keywords: &["app", "menu", "ui"],
        sections: &[
            BuiltinDocumentationSection {
                heading: "Properties",
                paragraphs: &["Supported properties: `Text`, `Accelerator`, `Separator`, `Checked`, `Enable`, `Visible`, `ForegroundColor`, `Tag`, `UserData`, `HandleVisibility`, `MenuSelectedFcn`, `Callback` (the older name for `MenuSelectedFcn`), `Label` (the older name for `Text`), `Position` (the menu's order among its siblings), `Interruptible`, `BusyAction`, `BeingDeleted`, `Type`, `Parent`, `Children`, `CreateFcn` and `DeleteFcn`.", "`MenuSelectedFcn` runs when the user chooses the item from the menu bar or a context menu, or presses its `Accelerator` key with Ctrl. It receives the menu and an event with `Source` and `EventName` `'MenuSelected'`. A menu with child menus opens a submenu instead.", "Example:\n\n```matlab\nfig = uifigure;\nm = uimenu(fig, 'Text', 'File');\nitem = uimenu(m, 'Text', 'Export');\nitem.MenuSelectedFcn = @(src, event) disp('export');\n```"],
            },
            HOST_SECTION,
        ],
        example_exemption: Some(EXAMPLE_EXEMPTION),
        links: &[BuiltinDocumentationLink {
            label: "MATLAB R2026a reference",
            target: BuiltinDocumentationLinkTarget::Source("https://www.mathworks.com/help/releases/R2026a/matlab/ref/uimenu.html"),
        }],
        introduced: Some("0.7.3"),
        status: Some(BuiltinDocumentationStatus::Partial),
        ..BuiltinDocumentation::EMPTY
    },
    descriptor: &UIMENU_DESCRIPTOR,
    contract: CONTRACT,
    placement: PLACEMENT,
    link: LINK,
    bindings: &REQUIRED_DEFAULT_BINDING,
    extensions: &[],
    integer_capabilities: &[],
    integer_audit: None,
    suppress_auto_output: true,
};
