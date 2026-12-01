//! Catalog entry for `uilabel`.

use super::shared::*;
use crate::*;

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
                paragraphs: &["Supported properties: `Text`, `Position`, `InnerPosition`, `FontName`, `FontSize`, `FontWeight`, `FontAngle`, `FontColor`, `BackgroundColor`, `HorizontalAlignment`, `VerticalAlignment`, `WordWrap`, `Interpreter`, `Tooltip`, `Visible`, `Enable`, `Tag`, `UserData`, `HandleVisibility`, `Layout`, `ContextMenu`, \
                    `CreateFcn` and `DeleteFcn`.", "`Interpreter` is `'none'` (default: the text is drawn as written), `'tex'`, `'latex'` or `'html'`. With `'tex'`, `^` and `_` raise or lower the next character or a `{}` group, `\\alpha`, `\\leq`, `\\infty` and the other TeX character names draw their symbols, `\\bf`, `\\it` and `\\rm` set bold, italic \
                    and normal text, and `\\fontname{name}`, `\\fontsize{n}`, `\\color{name}` and `\\color[rgb]{r g b}` change the font and color, each until the end of the enclosing `{}` group. With `'latex'`, math goes between `$...$`, `$$...$$`, `\\(...\\)` or `\\[...\\]`: letters are set in italics, `^` and `_` take \
                    scripts, `\\frac{a}{b}` reads `a/b` and `\\sqrt{x}` reads `√x` on one line (parenthesized when longer than one character), `\\mathrm`, `\\mathbf`, `\\text` and function names such as `\\sin` are upright, and the TeX symbol names draw their symbols; outside math, `\\textbf{...}`, `\\textit{...}` and `\\emph{...}` \
                    style text, `\\%`, `\\$` and `\\_` print the character and `\\\\` starts a new line. With `'html'`, the label displays inline HTML: `<b>`, `<strong>`, `<i>`, `<em>`, `<u>`, `<sup>`, `<sub>`, `<br>`, `<p>`, `<div>`, headings (bold), `<ul>`/`<ol>` lists with `<li>`, `<font color face size>`, `<span style>` \
                    with `color`, `font-weight`, `font-style`, `font-size`, `font-family` and `text-decoration`, and `<a href>` (drawn as an underlined link). Character references such as `&lt;`, `&amp;` and `&#956;` are decoded, runs of white space collapse to one space, and other tags are dropped with their text kept.", "Example:\n\n```matlab\nfig = uifigure('Name', 'Status');\nlbl = uilabel(fig, 'Text', 'Ready', 'Position', [20 20 120 22]);\nlbl.FontWeight = 'bold';\nhtml = uilabel(fig, 'Interpreter', 'html', 'Position', [20 50 220 22], ...\n    'Text', '<b>Pressure</b> in <font color=\"blue\">kPa</font>');\neq = uilabel(fig, \
                    'Interpreter', 'latex', 'Position', [20 80 220 22], ...\n    'Text', '$\\omega_n = \\sqrt{k/m}$');\n```"],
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
