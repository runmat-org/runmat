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
            label: "str = formattedDisplayText(X, Name, Value, ...)",
            inputs: &[INPUT, BuiltinParamDescriptor {
                name: "options",
                ty: BuiltinParamType::Any,
                arity: BuiltinParamArity::Variadic,
                default: None,
                description: "Choose NumericFormat, LineSpacing, SuppressMarkup, or UseTrueFalseforLogical.",
            }],
            outputs: OUTPUT,
        },
    ],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[BuiltinErrorDescriptor {
        code: "RM-FORMATTED-DISPLAY-TEXT-ARGUMENT",
        identifier: Some("RunMat:formattedDisplayText:InvalidArgument"),
        when: "The call uses an unsupported option, invalid option value, or too many outputs.",
        message: "formattedDisplayText: invalid display arguments",
    }],
};
const DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    title: Some("formattedDisplayText"),
    slug: Some("formatteddisplaytext"),
    summary: "Capture console display text as a string.",
    description: "Capture the text produced by the shared display renderer. Use display options for this call without changing how later values are displayed.",
    keywords: &["display", "text", "capture", "format"],
    related: &["disp", "display", "format"],
    sections: &[
        BuiltinDocumentationSection {
            heading: "Set the numeric style or spacing",
            paragraphs: &["NumericFormat defaults to the current format. Choose short, long, shortE, longE, shortG, longG, shortEng, longEng, bank, +, hex, or rational. Set LineSpacing to compact or loose to control blank lines around generated headings."],
        },
        BuiltinDocumentationSection {
            heading: "Render logical values and markup",
            paragraphs: &["Use UseTrueFalseforLogical=true to write true and false instead of 1 and 0. Set SuppressMarkup=true to omit generated table-heading markup. Markup in an input string is preserved."],
        },
        BuiltinDocumentationSection {
            heading: "Current limits",
            paragraphs: &[
                "Managed execution supports scalar text with one display line, missing strings and logical scalars. The result includes a terminal newline and preserves markup in input text. Logical scalar arrays are supported when their shape describes one value.",
                "Multiline text, string-array containers, numeric rendering, tables and other structured values still require an unbounded host workspace. Capturing user-defined display methods is not yet supported.",
            ],
        },
    ],
    examples: &[BuiltinExample {
        id: "formatted-display-bank",
        title: "Capture a number with two decimal places",
        program: "str = formattedDisplayText(12.5, 'NumericFormat', 'bank');",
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
        notes: &[],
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
        purity: BuiltinPurity::DeterministicReadOnly,
        effects: &[
            EffectKind::EnvironmentRead,
            EffectKind::MaySuspend,
            EffectKind::MayThrow,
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
    } else if request.arguments.len().is_multiple_of(2) {
        diagnostics.push(argument_error(
            "RM-FORMATTED-DISPLAY-OPTIONS",
            "expected name-value pairs after the display value",
            1,
        ));
    }
    let mut value = ValueFact::scalar(ValueKindFact::String);
    value.residency = ResidencyFact::Host;
    finish_fixed(entry, request, value, diagnostics)
}
