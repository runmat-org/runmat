//! Catalog entry for `uieditfield`.

use super::shared::*;
use crate::*;

const UIEDITFIELD_OUTPUT: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    name: "edt",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description:
        "The live matlab.ui.control.EditField or matlab.ui.control.NumericEditField handle.",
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
                paragraphs: &["Supported properties: `Value`, `Placeholder`, `Position`, `InnerPosition`, `FontName`, `FontSize`, `FontWeight`, `FontAngle`, `FontColor`, `BackgroundColor`, `HorizontalAlignment`, `Tooltip`, `Visible`, `Enable`, `Editable`, `Tag`, `UserData`, `HandleVisibility`, `Layout`, `ContextMenu`, `ValueChangedFcn`, \
                    `ValueChangingFcn` (text style), `CreateFcn`, `DeleteFcn`, `Interruptible` and `BusyAction`. `Interruptible` `'off'` makes the field's callbacks finish before other callbacks start; while one runs, `BusyAction` `'queue'` (default) runs incoming callbacks afterwards and `'cancel'` drops them. Text fields \
                    also take `CharacterLimits` and `InputType` (`'text'`, `'letters'`, `'digits'` or `'alphanumerics'`). Numeric fields also take `Limits`, `LowerLimitInclusive`, `UpperLimitInclusive`, `AllowEmpty`, `RoundFractionalValues` and `ValueDisplayFormat`. The field shows its value in `ValueDisplayFormat` (default \
                    `'%11.4g'`), such as `55.00 kPa` for `'%.2f kPa'`; while you edit, it shows the plain number.", "`ValueChangedFcn` runs when the user commits an edit (Enter, or focus leaving the field), with an event whose `Value` and `PreviousValue` hold the new and old values. Setting `Value` outside `Limits` in code is an error. With `Editable` `'off'`, the text can be selected and copied but not changed.", "Example:\n\n```matlab\nfig = uifigure;\nedt = uieditfield(fig, 'numeric', 'Value', 42, 'Limits', [0 100]);\nedt.ValueChangedFcn = @(src, event) disp(src.Value);\n```"],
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
