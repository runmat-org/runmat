//! Catalog entry for `uibuttongroup`.

use super::shared::*;
use crate::*;

const UIBUTTONGROUP_OUTPUT: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    name: "bg",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "The live matlab.ui.container.ButtonGroup handle.",
}];

pub const UIBUTTONGROUP_ERROR_TOO_MANY_OUTPUTS: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.UIBUTTONGROUP.TOO_MANY_OUTPUTS",
    identifier: Some("RunMat:uibuttongroup:TooManyOutputs"),
    when: "More than one output is requested.",
    message: "uibuttongroup: too many output arguments",
};

pub const UIBUTTONGROUP_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "bg = uibuttongroup",
            inputs: &[],
            outputs: UIBUTTONGROUP_OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "bg = uibuttongroup(Name, Value)",
            inputs: &[PROPERTIES],
            outputs: UIBUTTONGROUP_OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "bg = uibuttongroup(parent)",
            inputs: &[PARENT],
            outputs: UIBUTTONGROUP_OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "bg = uibuttongroup(parent, Name, Value)",
            inputs: &[PARENT, PROPERTIES],
            outputs: UIBUTTONGROUP_OUTPUT,
        },
    ],
    errors: &[UIBUTTONGROUP_ERROR_TOO_MANY_OUTPUTS],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
};

pub const UIBUTTONGROUP_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "uibuttongroup" },
    category: "plotting",
    documentation: BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some("uibuttongroup"),
        slug: Some("uibuttongroup"),
        summary: "Create a button group container in an app.",
        description: "Use `uibuttongroup` to group buttons inside a figure, tab, grid layout or panel. The group can show a title and a border.",
        related: &["uipanel", "uifigure", "uibutton"],
        keywords: &["app", "button", "group", "container", "ui"],
        sections: &[
            BuiltinDocumentationSection {
                heading: "Properties",
                paragraphs: &["Supported properties: `Title`, `ForegroundColor`, `BackgroundColor`, `Position`, `Visible`, `Tag`, `UserData`, `HandleVisibility`, `Layout`, `ContextMenu`, `CreateFcn` and `DeleteFcn`. With no parent, `uibuttongroup` uses the current figure, or creates a figure when there is none. Exclusive radio and toggle button selection (`SelectedObject`, `SelectionChangedFcn`) is not available yet.", "Example:\n\n```matlab\nfig = uifigure;\nbg = uibuttongroup(fig, 'Title', 'Mode', 'Position', [10 10 160 100]);\nuibutton(bg, 'Text', 'Run', 'Position', [10 10 100 22]);\n```"],
            },
            HOST_SECTION,
        ],
        example_exemption: Some(EXAMPLE_EXEMPTION),
        links: &[BuiltinDocumentationLink {
            label: "MATLAB R2026a reference",
            target: BuiltinDocumentationLinkTarget::Source("https://www.mathworks.com/help/releases/R2026a/matlab/ref/uibuttongroup.html"),
        }],
        introduced: Some("0.7.3"),
        status: Some(BuiltinDocumentationStatus::Partial),
        ..BuiltinDocumentation::EMPTY
    },
    descriptor: &UIBUTTONGROUP_DESCRIPTOR,
    contract: CONTRACT,
    placement: PLACEMENT,
    link: LINK,
    bindings: &REQUIRED_DEFAULT_BINDING,
    extensions: &[],
    integer_capabilities: &[],
    integer_audit: None,
    suppress_auto_output: true,
};
