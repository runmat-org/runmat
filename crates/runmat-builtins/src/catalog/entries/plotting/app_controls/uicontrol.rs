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
        description: "Use `uicontrol` to add a classic control to a figure. The `Style` property selects the control: `'pushbutton'` (default), `'togglebutton'`, `'checkbox'`, `'radiobutton'`, `'edit'`, `'text'`, `'slider'`, `'listbox'` or `'popupmenu'`. The parent is a figure, panel, button group, tab or grid layout. With no parent, RunMat uses the current figure or creates one. In a `uigridlayout` the control takes the next free cell, or the cell in its `Layout` property, and the grid sets its `Position`.",
        related: &["figure", "uibutton", "uicheckbox"],
        keywords: &["gui", "control", "button", "slider", "ui"],
        sections: &[
            BuiltinDocumentationSection {
                heading: "Properties",
                paragraphs: &["Supported properties: `Style`, `String`, `Value`, `Min`, `Max`, `SliderStep`, `ListboxTop`, `Position`, `InnerPosition`, `OuterPosition`, `Units`, `Extent`, `FontName`, `FontSize`, `FontUnits`, `FontWeight`, `FontAngle`, `ForegroundColor`, `BackgroundColor`, `CData`, `HorizontalAlignment`, `Tooltip`, \
                    `TooltipString`, `Visible`, `Enable`, `Tag`, `UserData`, `HandleVisibility`, `ContextMenu`, `Callback`, `ButtonDownFcn`, `KeyPressFcn`, `KeyReleaseFcn`, `CreateFcn`, `DeleteFcn`, `BeingDeleted`, `Interruptible`, `BusyAction`, `HitTest`, `Selected`, `SelectionHighlight`, `Parent`, `Children` and `Type`. \
                    Every style keeps `Value`, `Min`, `Max`, `SliderStep` and `ListboxTop`; `SliderStep` changes how a slider moves and `ListboxTop` which item a list box shows first, and the other styles store them. A push button, text or edit control stores `Value` as a number (default 0). An `'edit'` control's `Callback` \
                    must be command text. A `'text'` control stores its `Callback` but never runs it. You can change `Style` after creating the control: it keeps `String`, `Value`, `Min`, `Max`, `SliderStep`, `ListboxTop` and `Callback`, and the `Callback` runs on the new style's action. `Enable` is `'on'` (default), `'off'` \
                    (dimmed, takes no input) or `'inactive'` (drawn as enabled, takes no input). When `Value` does not suit the new style, such as `Value` 0 for a pop-up menu, the control is not drawn until you set a valid `Value`. A radio button or toggle button inside a `uibuttongroup` cannot change its `Style`.", "`Units` sets the units of `Position`, `InnerPosition`, `OuterPosition` and `Extent`: `'pixels'` (default), `'normalized'` (fractions of the parent panel, tab or figure), `'inches'`, `'centimeters'`, `'points'` or `'characters'` (the width of the letter x and the line height of the default control font). \
                    RunMat uses 96 pixels per inch. Changing `Units` converts the values you read; the control does not move. `FontUnits` does the same for `FontSize`: `'points'` (default), `'pixels'`, `'inches'`, `'centimeters'` or `'normalized'` (a fraction of the control's height). `Extent` is the read-only size `[0 \
                    0 width height]` of the `String` text in the control's font. `OuterPosition` and `InnerPosition` equal `Position`.", "`ForegroundColor` sets the text color of every style and `BackgroundColor` the face color; both read `[]` until you set them, and assigning `[]` restores the theme colors. `CData` is a truecolor image (an m-by-n-by-3 array) drawn centered on a push button or toggle button face with the text over it; \
                    images larger than 128 pixels are scaled down to fit. `TooltipString` is another name for `Tooltip`; the tooltip appears when the pointer rests on the control. `Children` is always empty.", "`ButtonDownFcn` runs when you press the right mouse button on the control, or the left button while `Enable` is `'off'` or `'inactive'`; it gets empty event data. `KeyPressFcn` and `KeyReleaseFcn` run for keys pressed and released while the control has keyboard focus (click it or tab to it). Their event \
                    data has `Character`, `Modifier` (a cell array of `'shift'`, `'control'`, `'alt'` and `'command'`), `Key` (the key name, such as `'a'`, `'return'`, `'uparrow'` or `'f5'`), `Source` and `EventName`. With `HitTest` set to `'off'`, presses never run `ButtonDownFcn`. `Interruptible` `'off'` makes the control's \
                    callbacks finish before other callbacks start; while one runs, `BusyAction` `'queue'` (default) runs incoming callbacks afterwards and `'cancel'` drops them. `Selected` `'on'` with `SelectionHighlight` `'on'` (default) draws a dashed selection outline around the control.", "A `'slider'` has `Value` between `Min` (default 0) and `Max` (default 1). It is horizontal when wider than tall, with `Min` at the left; otherwise `Min` is at the bottom. Dragging the thumb sets `Value` where it is released; a click on the track moves `Value` one major step toward the pointer and the \
                    arrow keys move one minor step. `SliderStep` is `[minor major]`, fractions of `Max - Min` (default `[0.01 0.10]`); both must be greater than `1e-6` and `minor` must not exceed `major`. A slider whose `Min` is not less than `Max`, or whose `Value` is outside the range, keeps its properties and is not \
                    drawn until they are consistent.", "A `'listbox'` or `'popupmenu'` takes its items from `String`: a cell array of character vectors, a string array, a categorical array, the rows of a character matrix, or a character vector with items separated by `|`, such as `'One|Two|Three'`. `Value` holds one-based item indices (default 1). A list \
                    box admits several selected items when `Max - Min > 1`: Ctrl-click (Cmd-click on macOS) adds or removes an item and Shift-click selects a range; `Value` can then be a vector or empty. `ListboxTop` is the item shown in the top row (default 1; noninteger values are rounded down). Scrolling the list with \
                    the mouse wheel sets `ListboxTop` and does not run the `Callback`. A pop-up menu shows its selected item; a click opens the list and a click on an item selects it. A list box or pop-up menu whose `Value` names an item that does not exist (or, for a pop-up menu, whose `String` is empty) is not drawn until \
                    its properties are consistent. Each selection runs the control's `Callback`.", "A `'radiobutton'` placed directly in a figure, panel or tab works alone: a click switches its `Value` between `Max` and `Min` and runs its `Callback`. Radio buttons placed directly in a `uibuttongroup` are mutually exclusive: the first one is selected when it is created, and setting the group's `SelectedObject` \
                    to another radio selects it and clears the others. Create grouped radio buttons without `Value` or `Callback`, and select them through the group. The selected radio of a group cannot be deleted until another radio is selected.", "Example:\n\n```matlab\nf = figure;\nc = uicontrol(f, 'Style', 'pushbutton', 'String', 'Plot', 'Position', [20 20 80 24]);\nc.Callback = @(src, event) plot(rand(5, 1));\nm = uicontrol(f, 'Style', 'popupmenu', 'String', {'sin', 'cos'}, 'Position', [120 20 100 24]);\ns = uicontrol(f, 'Style', 'slider', \
                    'Min', 0, 'Max', 10, 'Value', 5, 'Position', [240 20 160 20]);\n```"],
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
