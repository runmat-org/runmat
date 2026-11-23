//! Catalog entries for the app control, layout and menu constructors.

use crate::*;
use runmat_types::{standard, CallInference, CallRequest, ObjectFact, ValueFact, ValueKindFact};

const PARENT: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "parent",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "A live figure or container handle.",
};
const PARENT_OPTIONAL: BuiltinParamDescriptor = BuiltinParamDescriptor {
    arity: BuiltinParamArity::Optional,
    ..PARENT
};
const STYLE: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "style",
    ty: BuiltinParamType::String,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "The component style.",
};
const SIZE: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "sz",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "The grid size as [rows columns].",
};
const PROPERTIES: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "properties",
    ty: BuiltinParamType::PropertyName,
    arity: BuiltinParamArity::Variadic,
    default: None,
    description: "Property names and values.",
};

/// Every constructor in this family shares one contract: it reads and
/// changes the selected graphics host and may run callbacks.
const CONTRACT: BuiltinContractDeclaration = BuiltinContractDeclaration {
    maturity: BuiltinContractMaturity::Incomplete,
    inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
    compatibility: BuiltinCompatibility::Matlab,
    async_behavior: BuiltinAsyncBehavior::MaySuspend,
    purity: BuiltinPurity::Impure,
    semantic_kind: BuiltinSemanticKind::General,
    workspace_effect: None,
    environment_effect: None,
    effects: &[
        runmat_types::EffectKind::EnvironmentRead,
        runmat_types::EffectKind::UserInterface,
        runmat_types::EffectKind::HostCallback,
        runmat_types::EffectKind::MaySuspend,
        runmat_types::EffectKind::MayThrow,
    ],
    capabilities: &[runmat_types::CapabilityRequirement::UserInterface],
};

const PLACEMENT: BuiltinPlacementContract = BuiltinPlacementContract {
    preparation: BuiltinOperandPreparation::RuntimeOwned,
    portability: BuiltinPortability::NativeAndWasm,
    accelerator: BuiltinAcceleratorPolicy::Forbidden,
    residency: BuiltinResidencyPolicy::Host,
    fusion: BuiltinFusionPolicy::Boundary,
    distributed: BuiltinDistributedPolicy::Unsupported,
};

const LINK: BuiltinLinkContract = BuiltinLinkContract {
    reachability: BuiltinReachability::Always,
    policy: BuiltinLinkPolicy::PortableRuntime,
    execution_stack: runmat_types::ExecutionStackRequirement::Any,
    artifact_dependencies: &[],
};

const HOST_SECTION: BuiltinDocumentationSection = BuiltinDocumentationSection {
    heading: "Where controls appear",
    paragraphs: &[
        "Controls belong to their figure. RunMat draws them in the same native window or browser canvas as the figure, and clicks, typing and menu choices run the callbacks you set. A session without a graphics host, such as a headless batch run, cannot create app controls and reports `RunMat:graphics:AppHostUnavailable`.",
        "Get and set properties with dot notation or with `get` and `set`. Use `findobj` with `Tag` to find a control later, and `delete` or `close` to remove it.",
    ],
};

const EXAMPLE_EXEMPTION: &str = "App controls need a live native window or browser app surface, which the documentation example harness does not provide. The control fixtures in runmat-runtime and the headless Chromium tests in runmat-wasm run these calls.";

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    use crate::catalog::inference::finish_fixed;
    finish_fixed(
        entry,
        request,
        ValueFact::scalar(ValueKindFact::Object(ObjectFact {
            class: None,
            runtime_class: None,
            properties: Default::default(),
            properties_complete: false,
            handle_semantics: Some(true),
        })),
        Vec::new(),
    )
}

const UILABEL_OUTPUT: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    name: "lbl",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "The live matlab.ui.control.Label handle.",
}];

pub const UILABEL_ERROR_TOO_MANY_OUTPUTS: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.UILABEL.TOO_MANY_OUTPUTS",
    identifier: Some("RunMat:uilabel:TooManyOutputs"),
    when: "More than one output is requested.",
    message: "uilabel: too many output arguments",
};

pub const UILABEL_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "lbl = uilabel",
            inputs: &[],
            outputs: UILABEL_OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "lbl = uilabel(parent)",
            inputs: &[PARENT],
            outputs: UILABEL_OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "lbl = uilabel(___, Name, Value)",
            inputs: &[PARENT_OPTIONAL, PROPERTIES],
            outputs: UILABEL_OUTPUT,
        },
    ],
    errors: &[UILABEL_ERROR_TOO_MANY_OUTPUTS],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
};

pub const UILABEL_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "uilabel" },
    category: "plotting",
    documentation: BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some("uilabel"),
        slug: Some("uilabel"),
        summary: "Create a text label in an app.",
        description: "Use `uilabel` to show static text in an app figure, panel, tab or grid layout. With no parent, RunMat creates a new app figure for the label.",
        related: &["uifigure", "uibutton", "uigridlayout"],
        keywords: &["app", "label", "text", "ui"],
        sections: &[
            BuiltinDocumentationSection {
                heading: "Properties",
                paragraphs: &["Supported properties: `Text`, `Position`, `InnerPosition`, `FontName`, `FontSize`, `FontWeight`, `FontAngle`, `FontColor`, `BackgroundColor`, `HorizontalAlignment`, `VerticalAlignment`, `WordWrap`, `Tooltip`, `Visible`, `Enable`, `Tag`, `UserData`, `HandleVisibility`, `Layout`, `ContextMenu`, `CreateFcn` and `DeleteFcn`.", "Example:\n\n```matlab\nfig = uifigure('Name', 'Status');\nlbl = uilabel(fig, 'Text', 'Ready', 'Position', [20 20 120 22]);\nlbl.FontWeight = 'bold';\n```"],
            },
            HOST_SECTION,
        ],
        example_exemption: Some(EXAMPLE_EXEMPTION),
        links: &[BuiltinDocumentationLink {
            label: "MATLAB R2026a reference",
            target: BuiltinDocumentationLinkTarget::Source("https://www.mathworks.com/help/releases/R2026a/matlab/ref/uilabel.html"),
        }],
        introduced: Some("0.7.3"),
        status: Some(BuiltinDocumentationStatus::Partial),
        ..BuiltinDocumentation::EMPTY
    },
    descriptor: &UILABEL_DESCRIPTOR,
    contract: CONTRACT,
    placement: PLACEMENT,
    link: LINK,
    bindings: &REQUIRED_DEFAULT_BINDING,
    extensions: &[],
    integer_capabilities: &[],
    integer_audit: None,
    suppress_auto_output: true,
};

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
                paragraphs: &["Supported properties: `Text`, `Value`, `Position`, `FontName`, `FontSize`, `FontWeight`, `FontAngle`, `FontColor`, `Tooltip`, `Visible`, `Enable`, `Tag`, `UserData`, `HandleVisibility`, `Layout`, `ContextMenu`, `ValueChangedFcn`, `CreateFcn` and `DeleteFcn`.", "Example:\n\n```matlab\nfig = uifigure;\ncbx = uicheckbox(fig, 'Text', 'Show grid', 'Value', true);\ncbx.ValueChangedFcn = @(src, event) disp(src.Value);\n```"],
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

const UIEDITFIELD_OUTPUT: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    name: "edt",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "The live matlab.ui.control.EditField or matlab.ui.control.NumericEditField handle.",
}];

pub const UIEDITFIELD_ERROR_TOO_MANY_OUTPUTS: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.UIEDITFIELD.TOO_MANY_OUTPUTS",
    identifier: Some("RunMat:uieditfield:TooManyOutputs"),
    when: "More than one output is requested.",
    message: "uieditfield: too many output arguments",
};

pub const UIEDITFIELD_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "edt = uieditfield",
            inputs: &[],
            outputs: UIEDITFIELD_OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "edt = uieditfield(style)",
            inputs: &[STYLE],
            outputs: UIEDITFIELD_OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "edt = uieditfield(parent)",
            inputs: &[PARENT],
            outputs: UIEDITFIELD_OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "edt = uieditfield(parent, style)",
            inputs: &[PARENT, STYLE],
            outputs: UIEDITFIELD_OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "edt = uieditfield(___, Name, Value)",
            inputs: &[PARENT_OPTIONAL, PROPERTIES],
            outputs: UIEDITFIELD_OUTPUT,
        },
    ],
    errors: &[UIEDITFIELD_ERROR_TOO_MANY_OUTPUTS],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
};

pub const UIEDITFIELD_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "uieditfield" },
    category: "plotting",
    documentation: BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some("uieditfield"),
        slug: Some("uieditfield"),
        summary: "Create a text or numeric edit field in an app.",
        description: "Use `uieditfield` to let the user type a value. The default style, `'text'`, stores a character vector in `Value`. The `'numeric'` style stores a double and rejects text that is not a number.",
        related: &["uifigure", "uilabel", "uibutton"],
        keywords: &["app", "edit", "input", "text", "numeric", "ui"],
        sections: &[
            BuiltinDocumentationSection {
                heading: "Properties",
                paragraphs: &["Supported properties: `Value`, `Placeholder`, `Position`, `InnerPosition`, `FontName`, `FontSize`, `FontWeight`, `FontAngle`, `FontColor`, `BackgroundColor`, `HorizontalAlignment`, `Tooltip`, `Visible`, `Enable`, `Tag`, `UserData`, `HandleVisibility`, `Layout`, `ContextMenu`, `ValueChangedFcn`, `ValueChangingFcn` (text style), `CreateFcn` and `DeleteFcn`. Numeric fields also take `Limits`, `LowerLimitInclusive`, `UpperLimitInclusive`, `RoundFractionalValues` and `ValueDisplayFormat`.", "Example:\n\n```matlab\nfig = uifigure;\nedt = uieditfield(fig, 'numeric', 'Value', 42, 'Limits', [0 100]);\nedt.ValueChangedFcn = @(src, event) disp(src.Value);\n```"],
            },
            HOST_SECTION,
        ],
        example_exemption: Some(EXAMPLE_EXEMPTION),
        links: &[BuiltinDocumentationLink {
            label: "MATLAB R2026a reference",
            target: BuiltinDocumentationLinkTarget::Source("https://www.mathworks.com/help/releases/R2026a/matlab/ref/uieditfield.html"),
        }],
        introduced: Some("0.7.3"),
        status: Some(BuiltinDocumentationStatus::Partial),
        ..BuiltinDocumentation::EMPTY
    },
    descriptor: &UIEDITFIELD_DESCRIPTOR,
    contract: CONTRACT,
    placement: PLACEMENT,
    link: LINK,
    bindings: &REQUIRED_DEFAULT_BINDING,
    extensions: &[],
    integer_capabilities: &[],
    integer_audit: None,
    suppress_auto_output: true,
};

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
        description: "Use `uicontrol` to add a classic control to a figure. The `Style` property selects the control: `'pushbutton'` (default), `'togglebutton'`, `'checkbox'`, `'edit'` or `'text'`. With no parent, RunMat uses the current figure or creates one.",
        related: &["figure", "uibutton", "uicheckbox"],
        keywords: &["gui", "control", "button", "slider", "ui"],
        sections: &[
            BuiltinDocumentationSection {
                heading: "Properties",
                paragraphs: &["Supported properties: `Style`, `String`, `Value`, `Min`, `Max`, `Position`, `FontName`, `FontSize`, `FontWeight`, `FontAngle`, `BackgroundColor`, `HorizontalAlignment`, `Visible`, `Enable`, `Tag`, `UserData`, `HandleVisibility`, `Callback`, `CreateFcn` and `DeleteFcn`. The `'radiobutton'`, `'slider'`, `'listbox'`, `'popupmenu'` and `'frame'` styles are not available yet. An `'edit'` control's `Callback` must be command text.", "Example:\n\n```matlab\nf = figure;\nc = uicontrol(f, 'Style', 'pushbutton', 'String', 'Plot', 'Position', [20 20 80 24]);\nc.Callback = @(src, event) plot(rand(5, 1));\n```"],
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
                paragraphs: &["Supported properties: `RowHeight`, `ColumnWidth` (fixed pixels, `'fit'` or weighted `'1x'` sizes), `Padding`, `RowSpacing`, `ColumnSpacing`, `Scrollable`, `BackgroundColor`, `Visible`, `Tag`, `UserData`, `HandleVisibility`, `Layout`, `Interruptible`, `CreateFcn` and `DeleteFcn`. The default grid is 2-by-2 with `'1x'` rows and columns.", "Example:\n\n```matlab\nfig = uifigure;\ng = uigridlayout(fig, [2 2], 'RowHeight', {30, '1x'});\nlbl = uilabel(g, 'Text', 'Title');\nlbl.Layout.Column = [1 2];\nax = uiaxes(g);\nax.Layout.Row = 2;\nax.Layout.Column = [1 2];\n```"],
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
                paragraphs: &["Supported properties: `Text`, `Accelerator`, `Separator`, `Checked`, `Enable`, `Visible`, `ForegroundColor`, `Tag`, `UserData`, `HandleVisibility`, `MenuSelectedFcn`, `CreateFcn` and `DeleteFcn`.", "Example:\n\n```matlab\nfig = uifigure;\nm = uimenu(fig, 'Text', 'File');\nitem = uimenu(m, 'Text', 'Export');\nitem.MenuSelectedFcn = @(src, event) disp('export');\n```"],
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
                paragraphs: &["Supported properties: `Title`, `ForegroundColor`, `BackgroundColor`, `Position`, `Visible`, `Tag`, `UserData`, `HandleVisibility`, `Layout`, `ContextMenu`, `CreateFcn` and `DeleteFcn`. RunMat requires an explicit parent; the forms `uipanel` and `uipanel(Name, Value)` are not available yet.", "Example:\n\n```matlab\nfig = uifigure;\np = uipanel(fig, 'Title', 'Inputs', 'Position', [10 10 200 150]);\nuilabel(p, 'Text', 'Gain');\n```"],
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
                paragraphs: &["Supported properties: `Title`, `ForegroundColor`, `BackgroundColor`, `Position`, `Visible`, `Tag`, `UserData`, `HandleVisibility`, `Layout`, `ContextMenu`, `CreateFcn` and `DeleteFcn`. RunMat requires an explicit parent. Exclusive radio and toggle button selection (`SelectedObject`, `SelectionChangedFcn`) is not available yet.", "Example:\n\n```matlab\nfig = uifigure;\nbg = uibuttongroup(fig, 'Title', 'Mode', 'Position', [10 10 160 100]);\nuibutton(bg, 'Text', 'Run', 'Position', [10 10 100 22]);\n```"],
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

pub(super) const ENTRIES: &[&BuiltinCatalogEntry] = &[
    &UILABEL_CATALOG_ENTRY,
    &UIBUTTON_CATALOG_ENTRY,
    &UICHECKBOX_CATALOG_ENTRY,
    &UIEDITFIELD_CATALOG_ENTRY,
    &UICONTROL_CATALOG_ENTRY,
    &UITABGROUP_CATALOG_ENTRY,
    &UITAB_CATALOG_ENTRY,
    &UIGRIDLAYOUT_CATALOG_ENTRY,
    &UIMENU_CATALOG_ENTRY,
    &UICONTEXTMENU_CATALOG_ENTRY,
    &UIPANEL_CATALOG_ENTRY,
    &UIBUTTONGROUP_CATALOG_ENTRY,
];
