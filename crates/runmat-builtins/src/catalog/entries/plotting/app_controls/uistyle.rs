//! Catalog entries for `uistyle`, `addStyle` and `removeStyle`.

use super::shared::*;
use crate::*;

const fn param(name: &'static str, description: &'static str) -> BuiltinParamDescriptor {
    BuiltinParamDescriptor {
        name,
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description,
    }
}

fn infer_style(
    request: &runmat_types::CallRequest,
    entry: &BuiltinCatalogEntry,
) -> runmat_types::CallInference {
    if entry.descriptor.output_limit(Some(request.arguments.len())) == Some(1) {
        return infer(request, entry);
    }
    crate::catalog::inference::finish_positional(
        entry,
        request,
        runmat_types::ValueFact::unknown(runmat_types::DynamicReason::RuntimeValue),
    )
}

const STYLE_OUTPUT: &[BuiltinParamDescriptor] = &[param(
    "s",
    "A matlab.ui.style.Style object to pass to addStyle.",
)];
const STYLE_PROPERTIES: BuiltinParamDescriptor = BuiltinParamDescriptor {
    ty: BuiltinParamType::NameValuePairs,
    arity: BuiltinParamArity::Variadic,
    ..param(
        "Name, Value",
        "Style properties: BackgroundColor, FontColor, FontName, FontWeight, FontAngle, HorizontalAlignment, HorizontalClipping, Interpreter, Icon and IconAlignment.",
    )
};
const TABLE: BuiltinParamDescriptor = param("uit", "A live uitable in a uifigure.");
const STYLE: BuiltinParamDescriptor = param("s", "A Style created by uistyle in this session.");
const TARGET: BuiltinParamDescriptor = param("tableTarget", "'table', 'row', 'column' or 'cell'.");
const TARGET_INDEX: BuiltinParamDescriptor = param(
    "tableIndex",
    "Row or column numbers, column names, an n-by-2 array of cell subscripts, or '' for 'table'.",
);
const ORDER: BuiltinParamDescriptor = param(
    "ordernum",
    "Positions in the StyleConfigurations list of the styles to remove.",
);

pub const UISTYLE_ERROR_TOO_MANY_OUTPUTS: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.UISTYLE.TOO_MANY_OUTPUTS",
    identifier: Some("RunMat:uistyle:TooManyOutputs"),
    when: "More than one output is requested.",
    message: "uistyle: returns one Style",
};

pub const UISTYLE_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "s = uistyle",
            inputs: &[],
            outputs: STYLE_OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "s = uistyle(Name, Value)",
            inputs: &[STYLE_PROPERTIES],
            outputs: STYLE_OUTPUT,
        },
    ],
    errors: &[UISTYLE_ERROR_TOO_MANY_OUTPUTS],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
};

pub const ADDSTYLE_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "addStyle(uit, s)",
            inputs: &[TABLE, STYLE],
            outputs: &[],
        },
        BuiltinSignatureDescriptor {
            label: "addStyle(uit, s, tableTarget, tableIndex)",
            inputs: &[TABLE, STYLE, TARGET, TARGET_INDEX],
            outputs: &[],
        },
    ],
    errors: &[],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
};

pub const REMOVESTYLE_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "removeStyle(uit)",
            inputs: &[TABLE],
            outputs: &[],
        },
        BuiltinSignatureDescriptor {
            label: "removeStyle(uit, ordernum)",
            inputs: &[TABLE, ORDER],
            outputs: &[],
        },
    ],
    errors: &[],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
};

const LINKS_UISTYLE: &[BuiltinDocumentationLink] = &[BuiltinDocumentationLink {
    label: "MATLAB R2026a reference",
    target: BuiltinDocumentationLinkTarget::Source(
        "https://www.mathworks.com/help/releases/R2026a/matlab/ref/uistyle.html",
    ),
}];
const LINKS_ADD: &[BuiltinDocumentationLink] = &[BuiltinDocumentationLink {
    label: "MATLAB R2026a reference",
    target: BuiltinDocumentationLinkTarget::Source(
        "https://www.mathworks.com/help/releases/R2026a/matlab/ref/matlab.ui.control.table.addstyle.html",
    ),
}];
const LINKS_REMOVE: &[BuiltinDocumentationLink] = &[BuiltinDocumentationLink {
    label: "MATLAB R2026a reference",
    target: BuiltinDocumentationLinkTarget::Source(
        "https://www.mathworks.com/help/releases/R2026a/matlab/ref/matlab.ui.control.table.removestyle.html",
    ),
}];

const TARGETS_SECTION: BuiltinDocumentationSection = BuiltinDocumentationSection {
    heading: "Targets",
    paragraphs: &[
        "`addStyle(uit, s)` styles the whole table. `addStyle(uit, s, 'row', [2 4])` styles rows 2 and 4, `addStyle(uit, s, 'column', 3)` or `addStyle(uit, s, 'column', \"Age\")` styles a column by number or name, and `addStyle(uit, s, 'cell', [1 2; 3 1])` styles the cells at row 1, column 2 and row 3, column 1.",
        "Row and cell targets refer to the table's displayed positions. When several styles set the same property on one cell, the style added last wins.",
        "Tables are the only style targets in this release. Trees, list boxes and drop-down menus are not available as app components yet, so `addStyle` reports an error for any other target.",
    ],
};

const STYLE_SECTION: BuiltinDocumentationSection = BuiltinDocumentationSection {
    heading: "Style properties",
    paragraphs: &[
        "`BackgroundColor` and `FontColor` take an RGB triplet, a hexadecimal color code or a color name. `FontWeight` is `'normal'` or `'bold'`, `FontAngle` is `'normal'` or `'italic'`, and `FontName` names a font. `HorizontalAlignment` is `'left'`, `'center'` or `'right'`, and `HorizontalClipping` is `'left'` or `'right'`, the side where text too long for the cell is cut off.",
        "`Icon` takes a predefined icon (`'info'`, `'success'`, `'warning'`, `'error'`, `'question'` or `'none'`), an image file name or an m-by-n-by-3 image array. `IconAlignment` places it at the `'left'`, `'right'`, `'center'`, `'leftmargin'` or `'rightmargin'` of the cell.",
        "`Interpreter` accepts `'none'`, `'tex'`, `'latex'` and `'html'`. Cells in the style's target draw their text with that markup, as a `uilabel` with the same `Interpreter` does: TeX subscripts, superscripts and Greek letters, LaTeX math between `$` signs, and HTML bold, italic, underline and font color tags. `'none'` draws the text as written and overrides markup from an earlier style.",
        "A style that sets `BackgroundColor` without `FontColor` keeps the theme's text color when it reads against that background. On a background where it would not, such as a light fill in the dark theme, the cell text switches to the other theme's text color.",
        "Read a property with dot notation, for example `s.FontColor`. A property the Style does not set reads as `[]` for the two colors and `''` for the others, and colors read back as RGB triplets.",
    ],
};

pub const UISTYLE_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "uistyle" },
    category: "plotting",
    documentation: BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some("uistyle"),
        slug: Some("uistyle"),
        summary: "Create a style for cells, rows or columns of an app table.",
        description: "Use `s = uistyle('BackgroundColor', 'yellow', 'FontWeight', 'bold')` to describe a look, then `addStyle(uit, s, 'row', 2)` to apply it to part of a uitable.",
        related: &["addStyle", "removeStyle", "uitable", "uifigure"],
        keywords: &["app", "table", "style", "highlight", "ui"],
        sections: &[STYLE_SECTION, TARGETS_SECTION],
        example_exemption: Some(EXAMPLE_EXEMPTION),
        links: LINKS_UISTYLE,
        introduced: Some("0.7.3"),
        status: Some(BuiltinDocumentationStatus::Partial),
        ..BuiltinDocumentation::EMPTY
    },
    descriptor: &UISTYLE_DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer_style)),
        ..CONTRACT
    },
    placement: PLACEMENT,
    link: LINK,
    bindings: &REQUIRED_DEFAULT_BINDING,
    extensions: &[],
    integer_capabilities: &[],
    integer_audit: None,
    suppress_auto_output: false,
};

pub const ADDSTYLE_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    identity: BuiltinCatalogIdentity { name: "addStyle" },
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    documentation: BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some("addStyle"),
        slug: Some("addstyle"),
        summary: "Apply a uistyle Style to a table, its rows, columns or cells.",
        description: "Use `addStyle(uit, s, 'cell', [2 3])` to color or format part of a live uitable. Each call adds one entry to the table's `StyleConfigurations`, in call order.",
        related: &["uistyle", "removeStyle", "uitable"],
        keywords: &["app", "table", "style", "conditional formatting", "ui"],
        sections: &[
            TARGETS_SECTION,
            BuiltinDocumentationSection {
                heading: "Read and change applied styles",
                paragraphs: &[
                    "`uit.StyleConfigurations` returns a table with one row per applied style and the variables `Target`, `TargetIndex` and `Style`, in the order the styles were added. `Target` is categorical (`table`, `row`, `column` or `cell`), `TargetIndex` is a cell array holding each style's index argument, and the rows are named `'1'`, `'2'`, and so on, by application order. Pass a row number of that table to `removeStyle` to remove that style.",
                    "Changing a Style object after `addStyle` does not change the table. Call `addStyle` again with the changed Style.",
                ],
            },
            HOST_SECTION,
        ],
        example_exemption: Some(EXAMPLE_EXEMPTION),
        links: LINKS_ADD,
        introduced: Some("0.7.3"),
        status: Some(BuiltinDocumentationStatus::Partial),
        ..BuiltinDocumentation::EMPTY
    },
    descriptor: &ADDSTYLE_DESCRIPTOR,
    suppress_auto_output: true,
    ..UISTYLE_CATALOG_ENTRY
};

pub const REMOVESTYLE_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    identity: BuiltinCatalogIdentity { name: "removeStyle" },
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    documentation: BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some("removeStyle"),
        slug: Some("removestyle"),
        summary: "Remove styles that addStyle applied to a table.",
        description: "Use `removeStyle(uit)` to remove every applied style, or `removeStyle(uit, 2)` to remove the second row of `uit.StyleConfigurations`.",
        related: &["addStyle", "uistyle", "uitable"],
        keywords: &["app", "table", "style", "ui"],
        sections: &[
            BuiltinDocumentationSection {
                heading: "Choose styles to remove",
                paragraphs: &[
                    "`ordernum` is a row number or a vector of row numbers of `uit.StyleConfigurations`. The remaining styles keep their order and move up to fill the gaps. A number larger than the number of applied styles is an error and leaves the table unchanged.",
                ],
            },
            HOST_SECTION,
        ],
        example_exemption: Some(EXAMPLE_EXEMPTION),
        links: LINKS_REMOVE,
        introduced: Some("0.7.3"),
        status: Some(BuiltinDocumentationStatus::Partial),
        ..BuiltinDocumentation::EMPTY
    },
    descriptor: &REMOVESTYLE_DESCRIPTOR,
    suppress_auto_output: true,
    ..UISTYLE_CATALOG_ENTRY
};
