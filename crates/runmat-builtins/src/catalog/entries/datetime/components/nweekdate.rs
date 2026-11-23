use super::{calendar::CALENDAR_CATALOG_ENTRY, contracts::TodayOutputType};
use crate::catalog::inference::{argument_error, finish_fixed};
use crate::*;
use runmat_types::{
    CallInference, CallRequest, DimensionFact, DynamicReason, EffectKind, InferenceDiagnostic,
    NumericClass, NumericDomain, NumericFact, ObjectFact, ResidencyFact, ShapeFact, StorageFact,
    ValueFact, ValueKindFact,
};

const fn control(
    name: &'static str,
    description: &'static str,
    default: Option<&'static str>,
) -> BuiltinParamDescriptor {
    BuiltinParamDescriptor {
        name,
        ty: BuiltinParamType::NumericArray,
        arity: if default.is_some() {
            BuiltinParamArity::Optional
        } else {
            BuiltinParamArity::Required
        },
        default,
        description,
    }
}

const DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "d = nweekdate(n, weekday, year, month [, nextDay [, outputType]])",
        inputs: &[
            control("n", "Occurrence number from 1 to 5.", None),
            control("weekday", "Integer from 1 (Sunday) to 7 (Saturday).", None),
            control("year", "Calendar year from 0 to 9999.", None),
            control("month", "Month number from 1 to 12.", None),
            control("nextDay", "Required companion weekday in the same calendar week. Zero disables the requirement.", Some("0")),
            BuiltinParamDescriptor {
                name: "outputType",
                ty: BuiltinParamType::StringScalar,
                arity: BuiltinParamArity::Optional,
                default: Some("datenum"),
                description: "Use 'datenum' for double serial dates or 'datetime' for datetime values.",
            },
        ],
        outputs: &[BuiltinParamDescriptor {
            name: "d",
            ty: BuiltinParamType::Any,
            arity: BuiltinParamArity::Required,
            default: None,
            description: "Scalar or vector of serial dates or datetime values.",
        }],
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[BuiltinErrorDescriptor {
        code: "RM-NWEEKDATE-ARGUMENT",
        identifier: Some("RunMat:nweekdate:InvalidArgument"),
        when: "Date controls, output type, or output count are invalid.",
        message: "nweekdate: invalid input or output arguments",
    }],
};

const DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    title: Some("nweekdate"),
    slug: Some("nweekdate"),
    summary: "Find the nth occurrence of a weekday in a month.",
    description: "Use nweekdate(n, weekday, year, month) to find a date as a double serial number. Number the occurrences from 1 to 5 and the weekdays from Sunday (1) to Saturday (7).",
    keywords: &["weekday", "nweekdate", "datetime", "calendar"],
    related: &["calendar", "dateshift", "datetime", "weekday"],
    sections: &[
        BuiltinDocumentationSection {
            heading: "Choose the result type",
            paragraphs: &["To return a datetime, pass 0 as the fifth argument and 'datetime' as the sixth. An explicit 'datenum' returns the same double result as the four-argument form. For new code that works with datetime values, use dateshift."],
        },
        BuiltinDocumentationSection {
            heading: "Require another weekday in the same week",
            paragraphs: &["Pass a weekday number as the fifth argument. nweekdate counts a week only if both weekdays fall in the selected month. In June 2021 the first Friday was June 4, but the first Friday in a week with a Monday in June was June 11."],
        },
        BuiltinDocumentationSection {
            heading: "Find dates for several months or years",
            paragraphs: &["Use vectors of the same length for any of the first five arguments. Scalars apply to every element. The first vector sets the orientation of the result. For each missing occurrence, 'datenum' returns 0 and 'datetime' returns December 31, 1 BCE."],
        },
    ],
    examples: &[BuiltinExample {
        id: "nweekdate-first-friday",
        title: "Find the first Friday in June 2021",
        program: "d = nweekdate(1, 6, 2021, 6);\nwithMonday = nweekdate(1, 6, 2021, 6, 2, 'datetime');",
        display_output: None,
        compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::Portable,
        fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions {
            source: "assert(d == 738311);\nassert(isa(withMonday, 'datetime') && day(withMonday) == 11);",
        },
    }],
    evidence: BuiltinDocumentationEvidence {
        implementation: &[BuiltinDocumentationLink {
            label: "Weekday occurrence implementation",
            target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/datetime/nweekdate.rs"),
        }],
        verification: &[BuiltinEvidenceReference {
            kind: BuiltinEvidenceKind::UnitTest,
            label: "Scalar and vector weekday occurrences",
            location: "crates/runmat-runtime/src/builtins/datetime/nweekdate.rs",
        }],
        notes: &[],
    },
    status: Some(BuiltinDocumentationStatus::Partial),
    ..CALENDAR_CATALOG_ENTRY.documentation
};

pub(super) const ENTRIES: &[&BuiltinCatalogEntry] = &[&NWEEKDATE_CATALOG_ENTRY];

pub const NWEEKDATE_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "nweekdate" },
    descriptor: &DESCRIPTOR,
    documentation: DOCUMENTATION,
    contract: BuiltinContractDeclaration {
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
        async_behavior: BuiltinAsyncBehavior::MaySuspend,
        purity: BuiltinPurity::Pure,
        effects: &[EffectKind::MaySuspend, EffectKind::MayThrow],
        ..CALENDAR_CATALOG_ENTRY.contract
    },
    suppress_auto_output: false,
    ..CALENDAR_CATALOG_ENTRY
};

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    if !(4..=6).contains(&request.arguments.len()) {
        diagnostics.push(argument_error(
            "RM-NWEEKDATE-ARITY",
            "expected four to six inputs",
            0,
        ));
    }
    let shape = infer_vector_shape(&request.arguments, &mut diagnostics);
    let output_type = if request.arguments.len() < 6 {
        Some(TodayOutputType::Datenum)
    } else if let Some(text) = request.literals.literal_string_at(5) {
        let parsed = TodayOutputType::parse(&text);
        if parsed.is_none() {
            diagnostics.push(argument_error(
                "RM-NWEEKDATE-OUTPUT-TYPE",
                "expected 'datenum' or 'datetime'",
                5,
            ));
        }
        parsed
    } else {
        None
    };
    let mut output = match output_type {
        Some(TodayOutputType::Datetime) => ValueFact::proven(
            ValueKindFact::Object(ObjectFact {
                class: None,
                runtime_class: Some(runmat_types::standard::DATETIME.owned()),
                properties: Default::default(),
                properties_complete: false,
                handle_semantics: Some(false),
            }),
            if shape == ShapeFact::Scalar {
                ShapeFact::Shaped {
                    dims: vec![DimensionFact::Known(1), DimensionFact::Known(1)],
                }
            } else {
                shape
            },
            StorageFact::Opaque,
        ),
        Some(TodayOutputType::Datenum) => {
            let storage = match shape.element_count() {
                Some(1) => StorageFact::Scalar,
                Some(_) => StorageFact::Dense,
                None => StorageFact::Unknown,
            };
            ValueFact::proven(
                ValueKindFact::Numeric(NumericFact {
                    class: NumericClass::Double,
                    domain: NumericDomain::Real,
                }),
                shape,
                storage,
            )
        }
        None => {
            let mut unknown = ValueFact::unknown(DynamicReason::RuntimeValue);
            unknown.shape = shape;
            unknown
        }
    };
    output.residency = ResidencyFact::Host;
    finish_fixed(entry, request, output, diagnostics)
}

fn infer_vector_shape(
    arguments: &[ValueFact],
    diagnostics: &mut Vec<InferenceDiagnostic>,
) -> ShapeFact {
    let mut first_vector = None;
    let mut vector_len = None;
    for (index, argument) in arguments.iter().take(5).enumerate() {
        let shape = &argument.shape;
        if let ShapeFact::Shaped { dims } = shape {
            let nonvector = dims
                .iter()
                .take(2)
                .filter(|extent| matches!(extent, DimensionFact::Known(n) if *n > 1))
                .count()
                > 1
                || dims
                    .iter()
                    .skip(2)
                    .any(|extent| matches!(extent, DimensionFact::Known(n) if *n != 1));
            if nonvector {
                diagnostics.push(argument_error(
                    "RM-NWEEKDATE-VECTOR",
                    "date inputs must be scalars or vectors",
                    index,
                ));
            }
        }
        let len = shape.element_count();
        if let Some(len) = len.filter(|len| *len != 1) {
            let expected = *vector_len.get_or_insert(len);
            if len != expected {
                diagnostics.push(argument_error(
                    "RM-NWEEKDATE-VECTOR-LENGTH",
                    "non-scalar date inputs must have the same number of elements",
                    index,
                ));
            }
        }
        if len != Some(1) && first_vector.is_none() {
            first_vector = Some(match shape {
                ShapeFact::Shaped { dims } if shape.is_definitely_nonscalar() => {
                    let axis = |index| dims.get(index).cloned().unwrap_or(DimensionFact::Known(1));
                    ShapeFact::Shaped {
                        dims: vec![axis(0), axis(1)],
                    }
                }
                _ => ShapeFact::Ranked { rank: 2 },
            });
        }
    }
    first_vector.unwrap_or(ShapeFact::Scalar)
}
