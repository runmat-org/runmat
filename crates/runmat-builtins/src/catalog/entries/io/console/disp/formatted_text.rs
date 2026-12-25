use super::DISP_CATALOG_ENTRY;
use crate::catalog::inference::{argument_error, finish_fixed};
use crate::*;
use runmat_types::{
    CallInference, CallRequest, EffectKind, ResidencyFact, ValueFact, ValueKindFact,
};

const INPUT: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "X",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Value to display.",
};
const OUTPUT: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    name: "str",
    ty: BuiltinParamType::StringScalar,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Captured display text as a string scalar.",
}];
const DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "str = formattedDisplayText(X)",
            inputs: &[INPUT],
            outputs: OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "str = formattedDisplayText(X, Name=Value, ...)",
            inputs: &[INPUT, BuiltinParamDescriptor {
                name: "options",
                ty: BuiltinParamType::NameValuePairs,
        arity: BuiltinParamArity::Variadic,
                default: None,
                description: "Choose NumericFormat, LineSpacing, SuppressMarkup, or UseTrueFalseForLogical.",
            }],
            outputs: OUTPUT,
        },
    ],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[
        BuiltinErrorDescriptor {
            code: "RM-FORMATTED-DISPLAY-TEXT-ARGUMENT",
            identifier: Some("RunMat:formattedDisplayText:InvalidArgument"),
            when: "The call uses an unsupported option, invalid option value, or too many outputs.",
            message: "formattedDisplayText: invalid display arguments",
        },
        BuiltinErrorDescriptor {
            code: "RM-FORMATTED-DISPLAY-TEXT-RECURSION",
            identifier: Some("RunMat:formattedDisplayText:RecursionLimit"),
            when: "Authored display methods nest more than 32 capture calls.",
            message: "formattedDisplayText: authored display capture nesting limit exceeded",
        },
    ],
};
const DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    title: Some("formattedDisplayText"),
    slug: Some("formatteddisplaytext"),
    summary: "Capture console display text as a string.",
    description: "Capture the text disp(X) would write, including a selected class's authored disp method. Display options apply to this call and leave the caller's format unchanged.",
    keywords: &["display", "text", "capture", "format"],
    related: &["disp", "display", "format"],
    sections: &[
        BuiltinDocumentationSection {
            heading: "Set the numeric style or spacing",
            paragraphs: &[
                "Pass options after X, for example NumericFormat='bank'. Quoted name-value pairs such as 'NumericFormat', 'bank' also work.",
                "NumericFormat defaults to the current format. Choose short, long, shortE, longE, shortG, longG, shortEng, longEng, bank, +, hex, or rational. Set LineSpacing to compact or loose to control blank lines around generated headings.",
            ],
        },
        BuiltinDocumentationSection {
            heading: "Render logical values and markup",
            paragraphs: &["Set UseTrueFalseForLogical=true to write true and false instead of 1 and 0. Set SuppressMarkup=true to omit the <strong> markup around table headings and underlines. Markup in an input string is preserved. Both options take a logical scalar or the numbers 0 and 1.", "A table is written in the disp layout: each variable name centered over an underline as wide as its column, a blank line under the underlines in loose spacing, and the rows indented by four spaces with four spaces between columns. Numbers align right in the compact numeric style (5670, 868.54), or in the selected NumericFormat."],
        },
        BuiltinDocumentationSection {
            heading: "Capture output from a class",
            paragraphs: &[
                "When X has an authored disp method, RunMat invokes it without requesting an output and captures what it writes to the command window. Captured text does not go to the live console or diary. If the method fails, RunMat propagates its error and discards the captured text.",
            ],
        },
        BuiltinDocumentationSection {
            heading: "Workspace limits",
            paragraphs: &[
                "Managed execution uses the same display layout for host numbers, text, logical arrays, supported cell and struct values, and tables with supported columns. The result keeps the rendered line endings and any markup in the input text. The workspace must have room for the result and any layout scratch.",
                "A scalar object with an executable disp method retained by its exact class can capture that method's output under the caller's workspace limit. The method's operations remain subject to the same limit. Legacy name-based dispatch, device-resident values, and values without a bounded renderer require an unbounded host workspace.",
            ],
        },
    ],
    examples: &[BuiltinExample {
        id: "formatted-display-bank",
        title: "Capture a number with two decimal places",
        program: "str = formattedDisplayText(12.5, NumericFormat='bank');",
        display_output: None,
        compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::Native,
        fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions {
            source: "assert(contains(str, \"12.50\"));",
        },
    }],
    faqs: &[],
    links: &[],
    evidence: BuiltinDocumentationEvidence {
        implementation: &[BuiltinDocumentationLink {
            label: "Shared display capture",
            target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/io/disp/formatted_text.rs"),
        }],
        verification: &[BuiltinEvidenceReference {
            kind: BuiltinEvidenceKind::UnitTest,
            label: "Scoped capture options and markup",
            location: "crates/runmat-runtime/src/builtins/io/disp/tests.rs",
        }],
        notes: &["Reviewed against the MathWorks formattedDisplayText reference (www.mathworks.com/help/matlab/ref/formatteddisplaytext.html; introduced R2021a, no later changes): both syntaxes, the four name-value arguments with their documented values and defaults, and string output are implemented. A finite-memory session renders device-resident values and values without a bounded renderer only in an unbounded host workspace."],
    },
    status: Some(BuiltinDocumentationStatus::Partial),
    ..DISP_CATALOG_ENTRY.documentation
};

pub const FORMATTED_DISPLAY_TEXT_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity {
        name: "formattedDisplayText",
    },
    documentation: DOCUMENTATION,
    descriptor: &DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
        purity: BuiltinPurity::Impure,
        effects: &[
            EffectKind::EnvironmentRead,
            EffectKind::HostCallback,
            EffectKind::MaySuspend,
            EffectKind::MayThrow,
            EffectKind::Unknown,
        ],
        ..DISP_CATALOG_ENTRY.contract
    },
    integer_capabilities: &[],
    integer_audit: None,
    suppress_auto_output: false,
    ..DISP_CATALOG_ENTRY
};

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    if request.arguments.is_empty() {
        diagnostics.push(argument_error(
            "RM-FORMATTED-DISPLAY-ARITY",
            "expected a display value",
            0,
        ));
    } else if !entry
        .descriptor
        .accepts_input_count(request.arguments.len())
    {
        diagnostics.push(argument_error(
            "RM-FORMATTED-DISPLAY-OPTIONS",
            "expected name-value pairs after the display value",
            1,
        ));
    }
    let mut value = ValueFact::scalar(ValueKindFact::String);
    value.residency = ResidencyFact::Host;
    let mut result = finish_fixed(entry, request, value, diagnostics);
    if request.arguments.first().is_some_and(|value| {
        matches!(
            value.kind,
            ValueKindFact::Numeric(_)
                | ValueKindFact::Logical
                | ValueKindFact::Character
                | ValueKindFact::String
                | ValueKindFact::Symbolic
        )
    }) {
        result.effects.0.remove(&EffectKind::HostCallback);
        result.effects.0.remove(&EffectKind::Unknown);
    }
    result
}
