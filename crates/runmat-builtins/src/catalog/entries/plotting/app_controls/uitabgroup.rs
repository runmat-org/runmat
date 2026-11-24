//! Catalog entry for `uitabgroup`.

use super::shared::*;
use crate::*;

const UITABGROUP_OUTPUT: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    name: "tg",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "The live matlab.ui.container.TabGroup handle.",
}];

pub const UITABGROUP_ERROR_TOO_MANY_OUTPUTS: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.UITABGROUP.TOO_MANY_OUTPUTS",
    identifier: Some("RunMat:uitabgroup:TooManyOutputs"),
    when: "More than one output is requested.",
    message: "uitabgroup: too many output arguments",
};

pub const UITABGROUP_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "tg = uitabgroup",
            inputs: &[],
            outputs: UITABGROUP_OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "tg = uitabgroup(Name, Value)",
            inputs: &[PROPERTIES],
            outputs: UITABGROUP_OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "tg = uitabgroup(parent)",
            inputs: &[PARENT],
            outputs: UITABGROUP_OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "tg = uitabgroup(parent, Name, Value)",
            inputs: &[PARENT, PROPERTIES],
            outputs: UITABGROUP_OUTPUT,
        },
    ],
    errors: &[UITABGROUP_ERROR_TOO_MANY_OUTPUTS],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
};

pub const UITABGROUP_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "uitabgroup" },
    category: "plotting",
    documentation: BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some("uitabgroup"),
        slug: Some("uitabgroup"),
        summary: "Create a container for tabbed panels.",
        description: "Use `uitabgroup` to hold `uitab` objects. The group shows one tab at a time; `SelectedTab` names it and `SelectionChangedFcn` runs when the user picks another tab.",
        related: &["uitab", "uifigure", "uigridlayout"],
        keywords: &["app", "tab", "container", "ui"],
        sections: &[
            BuiltinDocumentationSection {
                heading: "Properties",
                paragraphs: &["Supported properties: `SelectedTab`, `TabLocation` (`'top'`, `'bottom'`, `'left'` or `'right'`), `Position`, `Visible`, `Tag`, `UserData`, `HandleVisibility`, `Layout`, `ContextMenu`, `SelectionChangedFcn`, `CreateFcn` and `DeleteFcn`.", "Example:\n\n```matlab\nfig = uifigure;\ntg = uitabgroup(fig, 'Position', [10 10 300 200]);\nt1 = uitab(tg, 'Title', 'Data');\nt2 = uitab(tg, 'Title', 'Plot');\ntg.SelectedTab = t2;\n```"],
            },
            HOST_SECTION,
        ],
        example_exemption: Some(EXAMPLE_EXEMPTION),
        links: &[BuiltinDocumentationLink {
            label: "MATLAB R2026a reference",
            target: BuiltinDocumentationLinkTarget::Source("https://www.mathworks.com/help/releases/R2026a/matlab/ref/uitabgroup.html"),
        }],
        introduced: Some("0.7.3"),
        status: Some(BuiltinDocumentationStatus::Partial),
        ..BuiltinDocumentation::EMPTY
    },
    descriptor: &UITABGROUP_DESCRIPTOR,
    contract: CONTRACT,
    placement: PLACEMENT,
    link: LINK,
    bindings: &REQUIRED_DEFAULT_BINDING,
    extensions: &[],
    integer_capabilities: &[],
    integer_audit: None,
    suppress_auto_output: true,
};
