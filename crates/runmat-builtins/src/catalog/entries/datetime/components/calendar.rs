use super::declarations::DATE_CATALOG_ENTRY;
use super::documentation::DATE;
use crate::catalog::inference::{argument_error, finish_fixed};
use crate::*;
use runmat_types::{
    CallInference, CallRequest, DimensionFact, EffectKind, NumericClass, NumericDomain,
    NumericFact, ResidencyFact, ShapeFact, StorageFact, ValueFact, ValueKindFact,
};

const OUTPUT: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    name: "c",
    ty: BuiltinParamType::NumericArray,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "6-by-7 double matrix, with Sunday as the first column.",
}];

const CALENDAR_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "c = calendar()",
            inputs: &[],
            outputs: OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "c = calendar(timestamp)",
            inputs: &[BuiltinParamDescriptor {
                name: "timestamp",
                ty: BuiltinParamType::Any,
                arity: BuiltinParamArity::Required,
                default: None,
                description: "A scalar datetime, text timestamp, or serial date number.",
            }],
            outputs: OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "c = calendar(year, month)",
            inputs: &[
                BuiltinParamDescriptor {
                    name: "year",
                    ty: BuiltinParamType::IntegerScalar,
                    arity: BuiltinParamArity::Required,
                    default: None,
                    description: "Nonnegative year number.",
                },
                BuiltinParamDescriptor {
                    name: "month",
                    ty: BuiltinParamType::IntegerScalar,
                    arity: BuiltinParamArity::Required,
                    default: None,
                    description: "Month number from 1 to 12.",
                },
            ],
            outputs: OUTPUT,
        },
    ],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[BuiltinErrorDescriptor {
        code: "RM-CALENDAR-ARGUMENT",
        identifier: Some("RunMat:calendar:InvalidArgument"),
        when: "The input form or requested number of outputs is invalid.",
        message: "calendar: invalid input or output arguments",
    }],
};

pub(super) const ENTRIES: &[&BuiltinCatalogEntry] = &[&CALENDAR_CATALOG_ENTRY];

pub const CALENDAR_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "calendar" },
    descriptor: &CALENDAR_DESCRIPTOR,
    documentation: BuiltinDocumentation {
        title: Some("calendar"),
        slug: Some("calendar"),
        summary: "Display or return a calendar for one month.",
        description: "Call calendar with no inputs to display the current month. Pass a year and month or a scalar timestamp to select another month. Assign the result to get a 6-by-7 double matrix instead of a display.",
        related: &["date", "datetime", "eomday", "weekday"],
        sections: &[
            BuiltinDocumentationSection {
                heading: "Choose a month",
                paragraphs: &[
                    "Call calendar with no inputs to use the current month in the session's local time zone. Pass a nonnegative integer year and a month from 1 to 12 to select a month directly.",
                    "You can also pass a scalar datetime, a timestamp as text, or a scalar serial date number. Include the year, month, and day in a text timestamp. Once RunMat resolves the date, the time of day does not affect the calendar.",
                    "A zoned datetime selects the month in its own time zone. With a finite host allocation budget, use a fixed-offset zone; resolving a named time zone requires an unbounded host allocation policy.",
                ],
            },
            BuiltinDocumentationSection {
                heading: "Display or return the calendar",
                paragraphs: &["A call without an output prints the month, year, weekday headings, and grid. Assign the output to get just the grid. Rows represent weeks, and columns run from Sunday to Saturday. A zero marks a day outside the selected month."],
            },
        ],
        examples: &[BuiltinExample {
            id: "calendar-leap-month",
            title: "Get February 2024 as a matrix",
            program: "c = calendar(2024, 2);",
            display_output: None,
            compatibility: BuiltinExampleCompatibility::Matlab,
            harness: BuiltinExampleHarness::Native,
            fixture: BuiltinExampleFixture::None,
            requirements: BuiltinExampleRequirements::NONE,
            verification: BuiltinExampleVerification::Assertions {
                source: "assert(isequal(size(c), [6 7]));\nassert(c(1,5) == 1 && c(5,5) == 29);",
            },
        }],
        evidence: BuiltinDocumentationEvidence {
            implementation: &[BuiltinDocumentationLink {
                label: "Calendar implementation",
                target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/datetime/calendar.rs"),
            }],
            verification: &[BuiltinEvidenceReference {
                kind: BuiltinEvidenceKind::UnitTest,
                label: "Month grid and display tests",
                location: "crates/runmat-runtime/src/builtins/datetime/calendar.rs",
            }],
            notes: &[],
        },
        ..DATE
    },
    contract: BuiltinContractDeclaration {
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
        effects: &[EffectKind::UserInterface, EffectKind::Clock, EffectKind::MayThrow],
        ..DATE_CATALOG_ENTRY.contract
    },
    suppress_auto_output: true,
    ..DATE_CATALOG_ENTRY
};

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    if request.arguments.len() > 2 {
        diagnostics.push(argument_error(
            "RM-CALENDAR-ARGUMENT",
            "calendar expects zero to two inputs",
            0,
        ));
    }
    let mut output = ValueFact::proven(
        ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Double,
            domain: NumericDomain::Real,
        }),
        ShapeFact::Shaped {
            dims: vec![DimensionFact::Known(6), DimensionFact::Known(7)],
        },
        StorageFact::Dense,
    );
    output.residency = ResidencyFact::Host;
    finish_fixed(entry, request, output, diagnostics)
}
