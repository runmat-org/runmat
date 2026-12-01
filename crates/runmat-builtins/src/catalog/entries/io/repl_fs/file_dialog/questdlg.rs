use crate::catalog::inference::{argument_error, finish_fixed};
use crate::*;
use runmat_types::{
    CallInference, CallRequest, EffectKind, ShapeFact, StorageFact, ValueFact, ValueKindFact,
};

const fn text(name: &'static str, description: &'static str) -> BuiltinParamDescriptor {
    BuiltinParamDescriptor {
        name,
        ty: BuiltinParamType::StringScalar,
        arity: BuiltinParamArity::Required,
        default: None,
        description,
    }
}

const QUESTION: BuiltinParamDescriptor = BuiltinParamDescriptor {
    ty: BuiltinParamType::Any,
    ..text(
        "question",
        "Question text as a character vector, string array, or cell array of character vectors.",
    )
};
const TITLE: BuiltinParamDescriptor =
    text("title", "Dialog title. Omit it to leave the title blank.");
const FIRST: BuiltinParamDescriptor = text("first", "Label for the first button.");
const SECOND: BuiltinParamDescriptor = text("second", "Label for the second button.");
const THIRD: BuiltinParamDescriptor = text("third", "Label for the third button.");
const DEFAULT: BuiltinParamDescriptor = text("default", "Label of the button activated by Enter. When omitted with standard buttons, the default is 'Yes'.");
const OPTIONS: BuiltinParamDescriptor = BuiltinParamDescriptor {
    ty: BuiltinParamType::Any,
    ..text(
        "options",
        "Scalar struct with Default and Interpreter fields. Interpreter is 'none' or 'tex'.",
    )
};
const OUTPUT: &[BuiltinParamDescriptor] = &[text(
    "answer",
    "Character vector containing the selected label, or an empty character vector when dismissed.",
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
        signature("answer = questdlg(question)", &[QUESTION]),
        signature("answer = questdlg(question, title)", &[QUESTION, TITLE]),
        signature(
            "answer = questdlg(question, title, default)",
            &[QUESTION, TITLE, DEFAULT],
        ),
        signature(
            "answer = questdlg(question, title, first, second, default)",
            &[QUESTION, TITLE, FIRST, SECOND, DEFAULT],
        ),
        signature(
            "answer = questdlg(question, title, first, second, third, default)",
            &[QUESTION, TITLE, FIRST, SECOND, THIRD, DEFAULT],
        ),
        signature(
            "answer = questdlg(question, title, options)",
            &[QUESTION, TITLE, OPTIONS],
        ),
        signature(
            "answer = questdlg(question, title, first, second, options)",
            &[QUESTION, TITLE, FIRST, SECOND, OPTIONS],
        ),
        signature(
            "answer = questdlg(question, title, first, second, third, options)",
            &[QUESTION, TITLE, FIRST, SECOND, THIRD, OPTIONS],
        ),
    ],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[
        BuiltinErrorDescriptor {
            code: "RM-QUESTDLG-ARGUMENT",
            identifier: Some("RunMat:questdlg:InvalidArgument"),
            when: "The inputs, options, or output count are invalid.",
            message: "invalid question dialog arguments",
        },
        BuiltinErrorDescriptor {
            code: "RM-QUESTDLG-UNAVAILABLE",
            identifier: Some("RunMat:host:QuestionDialogUnavailable"),
            when: "The selected host has no question-dialog service.",
            message: "The active host does not provide question dialogs",
        },
    ],
};

pub(in super::super) const QUESTDLG_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "questdlg" },
    descriptor: &DESCRIPTOR,
    documentation: BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some("questdlg"),
        slug: Some("questdlg"),
        summary: "Ask a question and wait for the user to select a reply.",
        description: "Call `questdlg('Save results?')` to show Yes, No, and Cancel. The function waits for a choice and returns the chosen label as a character vector. Closing the dialog or pressing Escape returns the empty character vector `''` (0-by-0). The dialog is modal: the session waits, and the rest of the app does not take input until the user answers.",
        keywords: &["question", "dialog", "modal", "confirm"],
        related: &["uigetfile", "uigetdir"],
        sections: &[
            BuiltinDocumentationSection { heading: "Examples", paragraphs: &[
                "Encode the choice as a number: `answer = questdlg('Would you like a dessert?', 'Dessert Menu', 'Ice cream', 'Cake', 'No thank you', 'No thank you');` shows three buttons with No thank you selected by Enter. Then `switch answer, case 'Ice cream', dessert = 1; case 'Cake', dessert = 2; case 'No thank you', dessert = 0; end` maps the label to a number. Closing the dialog leaves `answer` empty, so no case matches.",
                "Format the question with TeX: `opts.Interpreter = 'tex'; opts.Default = 'Don''t know'; answer = questdlg('Is \u{005c}Sigma(\u{005c}alpha - \u{005c}beta) < 0?', 'Boundary Condition', 'Yes', 'No', 'Don''t know', opts);` renders the Greek letters in the question. Button labels and the title stay plain text.",
            ] },
            BuiltinDocumentationSection { heading: "Choose the buttons and the Enter action", paragraphs: &[
                "The default buttons are Yes, No, and Cancel. Enter selects Yes unless you supply another default. For two or three custom labels, list the labels after the title and put the default label last.",
                "For example, `answer = questdlg('Replace the result?', 'Results', 'Replace', 'Keep', 'Keep')` shows Replace and Keep, with Keep selected by Enter. If the default label matches no button, Enter leaves the dialog open.",
            ] },
            BuiltinDocumentationSection { heading: "Format the question", paragraphs: &[
                "Pass a string array or a cell array of character vectors to supply multiple lines. Replace the final default label with a struct containing both `Default` and `Interpreter`. Set `Interpreter` to `'none'` for plain text or `'tex'` to format the question. Titles and button labels stay plain.",
                "In RunMat Desktop, TeX supports common symbols such as `\u{005c}alpha`, superscripts such as `x^2`, subscripts such as `x_{i}`, and font and color changes. The presenter reports unsupported or malformed markup before opening the dialog.",
            ] },
            BuiltinDocumentationSection { heading: "Host support", paragraphs: &[
                "The selected session host presents the dialog. RunMat Desktop supplies a presenter for its browser and native sessions. A headless session or an SDK session without a presenter reports that the dialog is unavailable. An execution with a finite workspace memory limit cannot open the dialog.",
            ] },
        ],
        example_exemption: Some("Desktop example playback does not yet supply a question-dialog response. Selected-host Runtime tests exercise label selection, dismissal, and unavailable hosts."),
        evidence: BuiltinDocumentationEvidence {
            verification: &[BuiltinEvidenceReference {
                kind: BuiltinEvidenceKind::UnitTest,
                label: "Request, selection, and dismissal",
                location: "crates/runmat-runtime/src/builtins/io/repl_fs/questdlg.rs",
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
        kind: BuiltinIntegerAuditKind::NotApplicable, canonical_builtin: None,
        notes: "Question, title, labels and option fields are text. The final input may be a scalar options struct.",
    }),
    ..super::super::uigetdir::UIGETDIR_CATALOG_ENTRY
};

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let diagnostics = if matches!(request.arguments.len(), 1..=3 | 5..=6) {
        vec![]
    } else {
        vec![argument_error(
            "RM-QUESTDLG-ARITY",
            "questdlg accepts one, two, three, five or six arguments",
            0,
        )]
    };
    finish_fixed(
        entry,
        request,
        ValueFact::proven(
            ValueKindFact::Character,
            ShapeFact::from(vec![Some(1), None]),
            StorageFact::Dense,
        ),
        diagnostics,
    )
}
