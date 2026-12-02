//! Catalog entry for `uicheckbox`.

use super::shared::*;
use crate::*;

const UICHECKBOX_OUTPUT: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    name: "cbx",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "The live matlab.ui.control.CheckBox handle.",
}];

pub const UICHECKBOX_ERROR_TOO_MANY_OUTPUTS: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.UICHECKBOX.TOO_MANY_OUTPUTS",
    identifier: Some("RunMat:uicheckbox:TooManyOutputs"),
    when: "More than one output is requested.",
    message: "uicheckbox: too many output arguments",
};

pub const UICHECKBOX_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "cbx = uicheckbox",
            inputs: &[],
            outputs: UICHECKBOX_OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "cbx = uicheckbox(parent)",
            inputs: &[PARENT],
            outputs: UICHECKBOX_OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "cbx = uicheckbox(___, Name, Value)",
            inputs: &[PARENT_OPTIONAL, PROPERTIES],
            outputs: UICHECKBOX_OUTPUT,
        },
    ],
    errors: &[UICHECKBOX_ERROR_TOO_MANY_OUTPUTS],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
};

pub const UICHECKBOX_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "uicheckbox" },
    category: "plotting",
    documentation: BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some("uicheckbox"),
        slug: Some("uicheckbox"),
        summary: "Create a check box in an app.",
        description: "Use `uicheckbox` to add a check box with a text label. Clicking it toggles the logical `Value` and runs `ValueChangedFcn`.",
        related: &["uifigure", "uibutton", "uilabel"],
        keywords: &["app", "checkbox", "toggle", "ui"],
        sections: &[
            BuiltinDocumentationSection {
                heading: "Properties",
                paragraphs: &["Supported properties: `Value`, `Text`, `WordWrap`, `Interpreter` (`'none'`, `'tex'`, `'latex'` or `'html'`), `FontName`, `FontSize`, `FontWeight`, `FontAngle`, `FontColor`, `Visible`, `Enable`, `Tooltip`, `ContextMenu`, `Position`, `InnerPosition`, `OuterPosition`, `Layout`, `ValueChangedFcn`, `CreateFcn`, `DeleteFcn`, `Interruptible`, `BusyAction`, `BeingDeleted`, `Parent`, `HandleVisibility`, `Type`, `Tag` and `UserData`. These are the R2026a CheckBox properties.", "Clicking the box or its text toggles `Value` and runs `ValueChangedFcn` with a `ValueChangedData` event whose `Value` and `PreviousValue` fields hold the new and old states. Setting `Value` in code does not run the callback.", "Example:\n\n```matlab\nfig = uifigure;\ncbx = uicheckbox(fig, 'Text', 'Show grid', 'Value', true);\ncbx.ValueChangedFcn = @(src, event) disp(src.Value);\n```"],
            },
            HOST_SECTION,
        ],
        example_exemption: Some(EXAMPLE_EXEMPTION),
        links: &[BuiltinDocumentationLink {
            label: "MATLAB R2026a reference",
            target: BuiltinDocumentationLinkTarget::Source("https://www.mathworks.com/help/releases/R2026a/matlab/ref/uicheckbox.html"),
        }],
        introduced: Some("0.7.3"),
        status: Some(BuiltinDocumentationStatus::Partial),
        ..BuiltinDocumentation::EMPTY
    },
    descriptor: &UICHECKBOX_DESCRIPTOR,
    contract: CONTRACT,
    placement: PLACEMENT,
    link: LINK,
    bindings: &REQUIRED_DEFAULT_BINDING,
    extensions: &[],
    integer_capabilities: &[],
    integer_audit: None,
    suppress_auto_output: true,
};
