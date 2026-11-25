//! Catalog entry for `uicontrol`.

use super::shared::*;
use crate::*;

const UICONTROL_OUTPUT: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    name: "c",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "The live matlab.ui.control.UIControl handle.",
}];

pub const UICONTROL_ERROR_TOO_MANY_OUTPUTS: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.UICONTROL.TOO_MANY_OUTPUTS",
    identifier: Some("RunMat:uicontrol:TooManyOutputs"),
    when: "More than one output is requested.",
    message: "uicontrol: too many output arguments",
};

pub const UICONTROL_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "c = uicontrol",
            inputs: &[],
            outputs: UICONTROL_OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "c = uicontrol(Name, Value)",
            inputs: &[PROPERTIES],
            outputs: UICONTROL_OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "c = uicontrol(parent)",
            inputs: &[PARENT],
            outputs: UICONTROL_OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "c = uicontrol(parent, Name, Value)",
            inputs: &[PARENT, PROPERTIES],
            outputs: UICONTROL_OUTPUT,
        },
    ],
    errors: &[UICONTROL_ERROR_TOO_MANY_OUTPUTS],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
};

pub const UICONTROL_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "uicontrol" },
    category: "plotting",
    documentation: BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some("uicontrol"),
        slug: Some("uicontrol"),
        summary: "Create a classic user interface control.",
        description: "Use `uicontrol` to add a classic control to a figure. The `Style` property selects the control: `'pushbutton'` (default), `'togglebutton'`, `'checkbox'`, `'radiobutton'`, `'edit'` or `'text'`. With no parent, RunMat uses the current figure or creates one.",
        related: &["figure", "uibutton", "uicheckbox"],
        keywords: &["gui", "control", "button", "slider", "ui"],
        sections: &[
            BuiltinDocumentationSection {
                heading: "Properties",
                paragraphs: &["Supported properties: `Style`, `String`, `Value`, `Min`, `Max`, `Position`, `FontName`, `FontSize`, `FontWeight`, `FontAngle`, `BackgroundColor`, `HorizontalAlignment`, `Visible`, `Enable`, `Tag`, `UserData`, `HandleVisibility`, `Callback`, `CreateFcn` and `DeleteFcn`. The `'slider'`, `'listbox'`, `'popupmenu'` and `'frame'` styles are not available yet. An `'edit'` control's `Callback` must be command text.", "A `'radiobutton'` placed directly in a figure, panel or tab works alone: a click switches its `Value` between `Max` and `Min` and runs its `Callback`. Radio buttons placed directly in a `uibuttongroup` are mutually exclusive: the first one is selected when it is created, and setting the group's `SelectedObject` to another radio selects it and clears the others. Create grouped radio buttons without `Value` or `Callback`, and select them through the group. The selected radio of a group cannot be deleted until another radio is selected.", "Example:\n\n```matlab\nf = figure;\nc = uicontrol(f, 'Style', 'pushbutton', 'String', 'Plot', 'Position', [20 20 80 24]);\nc.Callback = @(src, event) plot(rand(5, 1));\n```"],
            },
            HOST_SECTION,
        ],
        example_exemption: Some(EXAMPLE_EXEMPTION),
        links: &[BuiltinDocumentationLink {
            label: "MATLAB R2026a reference",
            target: BuiltinDocumentationLinkTarget::Source("https://www.mathworks.com/help/releases/R2026a/matlab/ref/uicontrol.html"),
        }],
        introduced: Some("0.7.3"),
        status: Some(BuiltinDocumentationStatus::Partial),
        ..BuiltinDocumentation::EMPTY
    },
    descriptor: &UICONTROL_DESCRIPTOR,
    contract: CONTRACT,
    placement: PLACEMENT,
    link: LINK,
    bindings: &REQUIRED_DEFAULT_BINDING,
    extensions: &[],
    integer_capabilities: &[],
    integer_audit: None,
    suppress_auto_output: true,
};
