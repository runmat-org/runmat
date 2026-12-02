//! Catalog entry for `uigridlayout`.

use super::shared::*;
use crate::*;

const UIGRIDLAYOUT_OUTPUT: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    name: "g",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "The live matlab.ui.container.GridLayout handle.",
}];

pub const UIGRIDLAYOUT_ERROR_TOO_MANY_OUTPUTS: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.UIGRIDLAYOUT.TOO_MANY_OUTPUTS",
    identifier: Some("RunMat:uigridlayout:TooManyOutputs"),
    when: "More than one output is requested.",
    message: "uigridlayout: too many output arguments",
};

pub const UIGRIDLAYOUT_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "g = uigridlayout",
            inputs: &[],
            outputs: UIGRIDLAYOUT_OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "g = uigridlayout(parent)",
            inputs: &[PARENT],
            outputs: UIGRIDLAYOUT_OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "g = uigridlayout(parent, sz)",
            inputs: &[PARENT, SIZE],
            outputs: UIGRIDLAYOUT_OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "g = uigridlayout(___, Name, Value)",
            inputs: &[PARENT_OPTIONAL, PROPERTIES],
            outputs: UIGRIDLAYOUT_OUTPUT,
        },
    ],
    errors: &[UIGRIDLAYOUT_ERROR_TOO_MANY_OUTPUTS],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
};

pub const UIGRIDLAYOUT_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "uigridlayout" },
    category: "plotting",
    documentation: BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some("uigridlayout"),
        slug: Some("uigridlayout"),
        summary: "Arrange app components in rows and columns.",
        description: "Use `uigridlayout` to lay out components in a grid that resizes with its container. Set a child's `Layout.Row` and `Layout.Column` to place it.",
        related: &["uifigure", "uilabel", "uiaxes"],
        keywords: &["app", "layout", "grid", "ui"],
        sections: &[
            BuiltinDocumentationSection {
                heading: "Properties",
                paragraphs: &["Supported properties: `RowHeight`, `ColumnWidth` (fixed pixels, `'fit'` or weighted `'1x'` sizes), `Padding`, `RowSpacing`, `ColumnSpacing`, `Scrollable`, `BackgroundColor`, `Visible`, `Layout`, `Parent`, `Children`, `HandleVisibility`, `BusyAction`, `Interruptible`, `BeingDeleted`, `CreateFcn`, `DeleteFcn`, `Type`, `Tag` and `UserData`. These are the R2026a GridLayout properties. The default grid is 2-by-2 with `'1x'` rows and columns.", "Example:\n\n```matlab\nfig = uifigure;\ng = uigridlayout(fig, [2 2], 'RowHeight', {30, '1x'});\nlbl = uilabel(g, 'Text', 'Title');\nlbl.Layout.Column = [1 2];\nax = uiaxes(g);\nax.Layout.Row = 2;\nax.Layout.Column = [1 2];\n```"],
            },
            HOST_SECTION,
        ],
        example_exemption: Some(EXAMPLE_EXEMPTION),
        links: &[BuiltinDocumentationLink {
            label: "MATLAB R2026a reference",
            target: BuiltinDocumentationLinkTarget::Source("https://www.mathworks.com/help/releases/R2026a/matlab/ref/uigridlayout.html"),
        }],
        introduced: Some("0.7.3"),
        status: Some(BuiltinDocumentationStatus::Partial),
        ..BuiltinDocumentation::EMPTY
    },
    descriptor: &UIGRIDLAYOUT_DESCRIPTOR,
    contract: CONTRACT,
    placement: PLACEMENT,
    link: LINK,
    bindings: &REQUIRED_DEFAULT_BINDING,
    extensions: &[],
    integer_capabilities: &[],
    integer_audit: None,
    suppress_auto_output: true,
};
