//! Catalog entry for `uitab`.

use super::shared::*;
use crate::*;

const UITAB_OUTPUT: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    name: "t",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "The live matlab.ui.container.Tab handle.",
}];

pub const UITAB_ERROR_TOO_MANY_OUTPUTS: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.UITAB.TOO_MANY_OUTPUTS",
    identifier: Some("RunMat:uitab:TooManyOutputs"),
    when: "More than one output is requested.",
    message: "uitab: too many output arguments",
};

pub const UITAB_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "t = uitab",
            inputs: &[],
            outputs: UITAB_OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "t = uitab(Name, Value)",
            inputs: &[PROPERTIES],
            outputs: UITAB_OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "t = uitab(parent)",
            inputs: &[PARENT],
            outputs: UITAB_OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "t = uitab(parent, Name, Value)",
            inputs: &[PARENT, PROPERTIES],
            outputs: UITAB_OUTPUT,
        },
    ],
    errors: &[UITAB_ERROR_TOO_MANY_OUTPUTS],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
};

pub const UITAB_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "uitab" },
    category: "plotting",
    documentation: BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some("uitab"),
        slug: Some("uitab"),
        summary: "Create a tab in a tab group.",
        description: "Use `uitab` to add a tab to a `uitabgroup`. Place controls, axes or a grid layout in the tab to show them when the tab is selected.",
        related: &["uitabgroup", "uifigure", "uilabel"],
        keywords: &["app", "tab", "container", "ui"],
        sections: &[
            BuiltinDocumentationSection {
                heading: "Properties",
                paragraphs: &["Supported properties: `Title`, `BackgroundColor`, `ForegroundColor`, `Tooltip`, `Scrollable`, `Tag`, `UserData`, `HandleVisibility`, `ContextMenu`, `CreateFcn` and `DeleteFcn`. Without a parent, RunMat adds the tab to a new tab group in a new app figure.", "Example:\n\n```matlab\nfig = uifigure;\ntg = uitabgroup(fig);\nt = uitab(tg, 'Title', 'Settings');\nuilabel(t, 'Text', 'Tolerance');\n```"],
            },
            HOST_SECTION,
        ],
        example_exemption: Some(EXAMPLE_EXEMPTION),
        links: &[BuiltinDocumentationLink {
            label: "MATLAB R2026a reference",
            target: BuiltinDocumentationLinkTarget::Source("https://www.mathworks.com/help/releases/R2026a/matlab/ref/uitab.html"),
        }],
        introduced: Some("0.7.3"),
        status: Some(BuiltinDocumentationStatus::Partial),
        ..BuiltinDocumentation::EMPTY
    },
    descriptor: &UITAB_DESCRIPTOR,
    contract: CONTRACT,
    placement: PLACEMENT,
    link: LINK,
    bindings: &REQUIRED_DEFAULT_BINDING,
    extensions: &[],
    integer_capabilities: &[],
    integer_audit: None,
    suppress_auto_output: true,
};
