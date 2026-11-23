use super::contains::CONTAINS_CATALOG_ENTRY;
use crate::catalog::inference::{argument_error, finish_fixed, numeric_kind};
use crate::*;
use runmat_types::{
    CallInference, CallRequest, NumericClass, NumericDomain, ResidencyFact, ShapeFact, StorageFact,
    ValueFact, ValueKindFact,
};

const TEXT: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "str",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "String array, character vector, or cell array of character vectors.",
};
const PATTERN: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "pat",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Text or a pattern array. Each element is an alternative to match.",
};
const OUTPUT: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    name: "n",
    ty: BuiltinParamType::NumericArray,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "One double count per element of str, with the same array dimensions.",
}];

const DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "n = count(str, pat)",
            inputs: &[TEXT, PATTERN],
            outputs: OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "n = count(str, pat, 'IgnoreCase', tf)",
            inputs: &[
                TEXT,
                PATTERN,
                BuiltinParamDescriptor {
                    name: "IgnoreCase",
                    ty: BuiltinParamType::PropertyName,
                    arity: BuiltinParamArity::Required,
                    default: None,
                    description: "Name of the case-sensitivity option.",
                },
                BuiltinParamDescriptor {
                    name: "tf",
                    ty: BuiltinParamType::LogicalArray,
                    arity: BuiltinParamArity::Required,
                    default: Some("false"),
                    description: "Use true to ignore case or false to match case.",
                },
            ],
            outputs: OUTPUT,
        },
    ],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[BuiltinErrorDescriptor {
        code: "RM-COUNT-ARGUMENT",
        identifier: Some("RunMat:count:InvalidArgument"),
        when: "A text, pattern, option, or output argument is invalid.",
        message: "count: invalid input or output arguments",
    }],
};

const DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    title: Some("count"),
    slug: Some("count"),
    summary: "Count non-overlapping matches in text.",
    description: "Pass text and a substring or pattern. count scans each element from left to right and returns a double count. A matched segment is counted once.",
    keywords: &["count", "pattern", "occurrences", "text"],
    related: &["contains", "extract", "pattern", "strlength"],
    sections: &[
        BuiltinDocumentationSection {
            heading: "Count any of several patterns",
            paragraphs: &["Pass a string array, a cell array of character vectors, or a pattern array as the second argument. The count combines the matching alternatives. The order of the alternatives determines which one to use when several begin at the same position."],
        },
        BuiltinDocumentationSection {
            heading: "Ignore case",
            paragraphs: &["Use 'IgnoreCase', true to match letters regardless of case. By default, matching is case-sensitive. An empty substring matches before, between, and after characters."],
        },
        BuiltinDocumentationSection {
            heading: "Memory-limited workspaces",
            paragraphs: &["Finite-memory sessions accept every pattern form. Literal text, arrays of literal alternatives and digit runs match without compiling a regular expression. Other patterns, such as regexpPattern(\"[a-z]\\d+\") or lettersPattern + digitsPattern, compile once per call; the compiled expression's memory is charged to the session until the call returns. A pattern whose automata exceed the session's remaining memory reports RunMat:count:AllocationFailed."],
        },
        BuiltinDocumentationSection {
            heading: "Execution scope",
            paragraphs: &["For a tall string array or tall cell array of character vectors, count returns a tall double array of the same size; gather it to read the counts. The pattern and IgnoreCase setting are kept with the tall value and applied when it is gathered. Tall arrays are unavailable in finite-memory sessions. Distributed text is not supported yet."],
        },
    ],
    examples: &[BuiltinExample {
        id: "count-several-patterns",
        title: "Count two color names in each string",
        program: "n = count([\"Blue red\"; \"blueblue\"; \"green\"], [\"blue\" \"red\"], 'IgnoreCase', true);",
        display_output: None,
        compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::Portable,
        fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions {
            source: "assert(isequal(n, [2; 2; 0]));",
        },
    }],
    links: &[BuiltinDocumentationLink {
        label: "MATLAB R2026a count",
        target: BuiltinDocumentationLinkTarget::External("https://jp.mathworks.com/help/matlab/ref/string.count.html"),
    }],
    evidence: BuiltinDocumentationEvidence {
        implementation: &[BuiltinDocumentationLink {
            label: "Text and pattern counting",
            target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/strings/search/count.rs"),
        }],
        verification: &[
            BuiltinEvidenceReference {
                kind: BuiltinEvidenceKind::UnitTest,
                label: "Non-overlap and subject array shape",
                location: "crates/runmat-runtime/src/builtins/strings/search/count.rs",
            },
            BuiltinEvidenceReference {
                kind: BuiltinEvidenceKind::UnitTest,
                label: "Managed ordered text and Pattern alternatives, exact output and claim retirement",
                location: "crates/runmat-runtime/src/context/host_allocation/tests.rs::finite_case_insensitive_count_uses_measured_literal_workspace",
            },
        ],
        notes: &["Reviewed against the MathWorks count reference (www.mathworks.com/help/matlab/ref/string.count.html): both syntaxes, text and pattern input forms, ordered non-overlapping alternatives and tall support are implemented. Distributed arrays, which the reference also lists, remain open. The reference does not define results for missing alternatives or empty patterns; RunMat returns NaN for a missing subject and counts an empty pattern at every boundary."],
    },
    status: Some(BuiltinDocumentationStatus::Partial),
    ..CONTAINS_CATALOG_ENTRY.documentation
};

pub(super) const ENTRIES: &[&BuiltinCatalogEntry] = &[&COUNT_CATALOG_ENTRY];

pub const COUNT_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "count" },
    descriptor: &DESCRIPTOR,
    documentation: DOCUMENTATION,
    contract: BuiltinContractDeclaration {
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
        ..CONTAINS_CATALOG_ENTRY.contract
    },
    extensions: &[],
    integer_capabilities: &[],
    integer_audit: Some(&BuiltinIntegerAuditDescriptor {
        kind: BuiltinIntegerAuditKind::NotApplicable,
        canonical_builtin: None,
        notes: "Text and pattern inputs yield double counts; the only option is logical.",
    }),
    ..CONTAINS_CATALOG_ENTRY
};

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    if !matches!(request.arguments.len(), 2 | 4) {
        diagnostics.push(argument_error(
            "RM-COUNT-ARITY",
            "expected text and pattern, optionally followed by IgnoreCase and a logical scalar",
            0,
        ));
    }
    if request
        .literals
        .literal_string_at(2)
        .is_some_and(|name| !name.eq_ignore_ascii_case("IgnoreCase"))
    {
        diagnostics.push(argument_error(
            "RM-COUNT-OPTION",
            "the only supported option is IgnoreCase",
            2,
        ));
    }
    let shape = request
        .arguments
        .first()
        .map_or(ShapeFact::Unknown, |text| match text.kind {
            ValueKindFact::Character => ShapeFact::Scalar,
            ValueKindFact::String | ValueKindFact::Cell(_) => text.shape.clone(),
            _ => ShapeFact::Unknown,
        });
    let storage = match shape.element_count() {
        Some(1) => StorageFact::Scalar,
        Some(_) => StorageFact::Dense,
        None => StorageFact::Unknown,
    };
    let mut output = ValueFact::proven(
        numeric_kind(NumericClass::Double, NumericDomain::Real),
        shape,
        storage,
    );
    output.residency = ResidencyFact::Host;
    finish_fixed(entry, request, output, diagnostics)
}
