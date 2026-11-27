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
                paragraphs: &["Supported properties: `Title`, `TitlePosition`, `ForegroundColor`, `BackgroundColor`, `BorderType`, `BorderWidth`, `BorderColor`, `HighlightColor`, `FontName`, `FontSize`, `FontWeight`, `FontAngle`, `FontUnits`, `Visible`, `Enable`, `Tooltip`, `Scrollable`, `Position`, `InnerPosition`, `OuterPosition`, `Units`, `AutoResizeChildren`, `Layout`, `SizeChangedFcn`, `ResizeFcn`, `ButtonDownFcn`, `Interruptible`, `BusyAction`, `HitTest`, `Selected`, `SelectionHighlight`, `Clipping`, `Parent`, `Children`, `Tag`, `UserData`, `HandleVisibility`, `ContextMenu`, `CreateFcn` and `DeleteFcn`.", "`BorderType` is `'line'` (default), `'none'`, `'etchedin'`, `'etchedout'`, `'beveledin'` or `'beveledout'`. A line border is drawn `BorderWidth` pixels wide in `BorderColor`; etched and beveled borders draw their shaded side in `BorderColor` and their lit side in `HighlightColor`. `InnerPosition` is the area inside the border and below the title, and is read-only. `Position`, `InnerPosition` and `OuterPosition` are in `Units`. In a figure created with `figure`, `Units` defaults to `'normalized'` and `Position` to `[0 0 1 1]`, so the panel fills its parent; in a `uifigure`, `Units` defaults to `'pixels'`. `'inches'`, `'centimeters'`, `'points'` and `'characters'` also convert against the parent. `Enable` `'off'` dims the panel's children and stops them taking input. `ButtonDownFcn` runs when the panel body is pressed outside its child controls. `SizeChangedFcn` runs when the panel is first shown and each time its displayed size changes; `ResizeFcn` runs in its place when `SizeChangedFcn` is empty. Both receive an event with `Source` and `EventName` `'SizeChanged'`. With `Clipping` `'off'`, children draw past the panel's edges. With `Units` `'normalized'`, `Position` is a fraction of the parent's content area (values outside `[0 1]` place the panel partly or wholly outside it); the panel keeps that fraction when the window or its parent is resized, and `SizeChangedFcn` runs after each resize that changes its displayed size. With `Scrollable` `'on'`, children placed past the panel's content area can be scrolled into view with the mouse wheel or with `scroll(p, location)`, where `location` is `'top'`, `'bottom'`, `'left'`, `'right'`, a corner such as `scroll(p, 'bottom', 'right')`, `[x y]` (the point placed at the bottom-left of the view), or a child component; scroll bars along the right and bottom edges show the visible part. `AutoResizeChildren` is stored and read back. With no parent, `uipanel` uses the current figure, or creates a figure when there is none. A panel can be placed in a figure created with `figure`, and classic `uicontrol` controls can be placed in it or moved into it by setting their `Parent`.", "Example:\n\n```matlab\nfig = uifigure;\np = uipanel(fig, 'Title', 'Inputs', 'Position', [10 10 200 150]);\nuilabel(p, 'Text', 'Gain');\n```"],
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
