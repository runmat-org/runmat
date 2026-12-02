use crate::catalog::inference::{argument_error, finish_fixed};
use crate::*;
use runmat_types::{
    CallInference, CallRequest, CellFact, EffectKind, ShapeFact, StorageFact, ValueFact,
    ValueKindFact,
};

const fn param(
    name: &'static str,
    ty: BuiltinParamType,
    description: &'static str,
) -> BuiltinParamDescriptor {
    BuiltinParamDescriptor {
        name,
        ty,
        arity: BuiltinParamArity::Required,
        default: None,
        description,
    }
}

const PROMPT: BuiltinParamDescriptor = param(
    "prompt",
    BuiltinParamType::Any,
    "Field labels as a character vector, string array, or cell array of character vectors. The default is 'Input:'.",
);
const TITLE: BuiltinParamDescriptor = param(
    "title",
    BuiltinParamType::StringScalar,
    "Dialog title as a character vector or string scalar. The default is a blank title.",
);
const SIZE: BuiltinParamDescriptor = param(
    "fieldsize",
    BuiltinParamType::NumericArray,
    "Field height in lines and optional width in character units. The default is one line at the available width.",
);
const DEFAULTS: BuiltinParamDescriptor = param(
    "definput",
    BuiltinParamType::Any,
    "One initial value per prompt as a string array or a cell array of character vectors. The default is an empty field.",
);
const OPTIONS: BuiltinParamDescriptor = param(
    "opts",
    BuiltinParamType::Any,
    "'on' enables resizing. A scalar struct can set Resize, WindowStyle, and Interpreter.",
);
const OUTPUT: &[BuiltinParamDescriptor] = &[param(
    "answer",
    BuiltinParamType::Any,
    "Column cell array of character vectors in prompt order. An empty cell array indicates dismissal or Return with no supplied defaults.",
)];

const fn signature(
    label: &'static str,
    inputs: &'static [BuiltinParamDescriptor],
) -> BuiltinSignatureDescriptor {
    BuiltinSignatureDescriptor {
        label,
        inputs,
        outputs: OUTPUT,
    }
}

const DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        signature("answer = inputdlg(prompt)", &[PROMPT]),
        signature("answer = inputdlg(prompt, title)", &[PROMPT, TITLE]),
        signature(
            "answer = inputdlg(prompt, title, fieldsize)",
            &[PROMPT, TITLE, SIZE],
        ),
        signature(
            "answer = inputdlg(prompt, title, fieldsize, definput)",
            &[PROMPT, TITLE, SIZE, DEFAULTS],
        ),
        signature(
            "answer = inputdlg(prompt, title, fieldsize, definput, opts)",
            &[PROMPT, TITLE, SIZE, DEFAULTS, OPTIONS],
        ),
        signature("answer = inputdlg()", &[]),
    ],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[
        BuiltinErrorDescriptor {
            code: "RM-INPUTDLG-ARGUMENT",
            identifier: Some("RunMat:inputdlg:InvalidArgument"),
            when: "The prompts, field sizes, defaults, options, or output count are invalid.",
            message: "invalid input dialog arguments",
        },
        BuiltinErrorDescriptor {
            code: "RM-INPUTDLG-UNAVAILABLE",
            identifier: Some("RunMat:host:InputDialogUnavailable"),
            when: "The selected host has no text-input dialog service.",
            message: "The active host does not provide text input dialogs",
        },
        BuiltinErrorDescriptor {
            code: "RM-INPUTDLG-HOST-RESPONSE",
            identifier: Some("RunMat:inputdlg:InvalidHostResponse"),
            when: "The host returns answers that do not match the requested fields.",
            message: "invalid input dialog response",
        },
    ],
};

pub(super) const INPUTDLG_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "inputdlg" },
    descriptor: &DESCRIPTOR,
    documentation: BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some("inputdlg"),
        slug: Some("inputdlg"),
        summary: "Collect text from one or more fields in a dialog.",
        description: "Call `answer = inputdlg('Project name:')` to ask for one value. Check `isempty(answer)` before reading `answer{1}`. Cancel or closing the dialog returns an empty cell array.",
        keywords: &["input", "dialog", "prompt", "modal"],
        related: &["questdlg", "uigetfile", "input"],
        sections: &[
            BuiltinDocumentationSection {
                heading: "Examples",
                paragraphs: &[
                    "Default values: `prompt = {'Enter matrix size:', 'Enter colormap name:'}; answer = inputdlg(prompt, 'Input', [1 35], {'20', 'hsv'});` opens two 35-character fields filled with `20` and `hsv`.",
                    "Different field sizes: `answer = inputdlg(prompt, 'Input', [1 45; 1 20]);` gives each field its own width.",
                    "Numeric input: `answer = inputdlg('Enter spot number:', 'Spot', [1 50]); if ~isempty(answer), n = str2double(answer{1}); end` converts the text after checking for Cancel.",
                    "Resizable dialog with TeX prompts: `opts.Resize = 'on'; opts.WindowStyle = 'normal'; opts.Interpreter = 'tex'; answer = inputdlg({'Enter \\alpha', 'Enter \\beta'}, 'Parameters', [1 40], {'0.5', '2'}, opts);` renders the Greek letters and lets the user widen the dialog.",
                ],
            },
            BuiltinDocumentationSection {
                heading: "Collect more than one answer",
                paragraphs: &[
                    "`answer = inputdlg({'Name:', 'Code:'}, 'Project', [1 24; 1 12], {'Trial', 'A1'})` shows two fields with individual widths and initial values. OK returns the text in an N-by-1 cell array in field order. If Return closes the dialog, it returns the supplied `definput` values, or an empty cell array if you omitted `definput`. Return inside a multiline field inserts a line break. A field taller than one line answers a character matrix with one row per entered line, padded with spaces.",
                ],
            },
            BuiltinDocumentationSection {
                heading: "Set field sizes and window options",
                paragraphs: &[
                    "A scalar sets a common height. A row `[height width]` sets both dimensions for every field. A vector with one element per prompt sets individual heights, and an N-by-2 matrix sets individual heights and widths. Heights are positive whole numbers of lines. Widths are positive whole numbers of character units. One-line fields accept a single line; taller fields accept multiline text.",
                    "Pass `'on'` as the last input to enable resizing. An options struct can set `Resize` to `'on'` or `'off'`, `WindowStyle` to `'normal'` or `'modal'`, and `Interpreter` to `'tex'` or `'none'`. The default is a fixed-size modal dialog with plain labels. TeX applies only to prompt labels and requires host support.",
                ],
            },
            BuiltinDocumentationSection {
                heading: "Host support",
                paragraphs: &[
                    "The selected session host supplies the dialog. A headless session or an application without a presenter reports that the dialog is unavailable. Executions with a finite workspace memory limit cannot open the dialog.",
                ],
            },
        ],
        example_exemption: Some("The documentation runner does not drive an interactive input dialog."),
        evidence: BuiltinDocumentationEvidence {
            verification: &[BuiltinEvidenceReference {
                kind: BuiltinEvidenceKind::UnitTest,
                label: "Field sizes and response shapes",
                location: "crates/runmat-runtime/src/builtins/io/repl_fs/inputdlg.rs",
            }],
            ..BuiltinDocumentationEvidence::EMPTY
        },
        status: Some(BuiltinDocumentationStatus::Partial),
        ..BuiltinDocumentation::EMPTY
    },
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Incomplete,
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
        effects: &[EffectKind::UserInterface, EffectKind::HostCallback, EffectKind::MaySuspend, EffectKind::MayThrow],
        ..super::super::uigetdir::UIGETDIR_CATALOG_ENTRY.contract
    },
    integer_audit: Some(&BuiltinIntegerAuditDescriptor {
        kind: BuiltinIntegerAuditKind::NotApplicable,
        canonical_builtin: None,
        notes: "Field sizes are control values validated before conversion to host geometry.",
    }),
    ..super::super::uigetdir::UIGETDIR_CATALOG_ENTRY
};

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let diagnostics = if request.arguments.len() > 5 {
        vec![argument_error(
            "RM-INPUTDLG-ARITY",
            "inputdlg accepts at most five arguments",
            0,
        )]
    } else {
        vec![]
    };
    finish_fixed(
        entry,
        request,
        ValueFact::proven(
            ValueKindFact::Cell(CellFact {
                element: Box::new(ValueFact::proven(
                    ValueKindFact::Character,
                    ShapeFact::from(vec![None, None]),
                    StorageFact::Dense,
                )),
                elements: vec![],
                elements_complete: false,
            }),
            ShapeFact::from(vec![None, None]),
            StorageFact::Dense,
        ),
        diagnostics,
    )
}
