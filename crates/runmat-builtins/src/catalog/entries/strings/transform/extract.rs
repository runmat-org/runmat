use super::extractafter::{EXTRACT_AFTER_CATALOG_ENTRY, EXTRACT_AFTER_INTEGER_CAPABILITIES};
use super::text_facts::host;
use crate::catalog::inference::{argument_error, finish_fixed};
use crate::*;
use runmat_types::{
    CallInference, CallRequest, CellFact, DynamicReason, ShapeFact, ValueFact, ValueKindFact,
};

const TEXT: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "str",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "String array, character vector, cell array of character vectors, or a supported tall text value.",
};
const OUTPUT: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    name: "newStr",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Selected text. A string input produces strings; character and cell inputs produce a cell array of character vectors. A tall input returns a deferred tall result.",
}];
const DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "newStr = extract(str, pat)",
            inputs: &[TEXT, BuiltinParamDescriptor {
                name: "pat",
                ty: BuiltinParamType::Any,
                arity: BuiltinParamArity::Required,
                default: None,
                description: "Text or pattern objects. Pass an array to search for alternatives.",
            }],
            outputs: OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "newStr = extract(str, pos)",
            inputs: &[TEXT, BuiltinParamDescriptor {
                name: "pos",
                ty: BuiltinParamType::NumericArray,
                arity: BuiltinParamArity::Required,
                default: None,
                description: "One-based integer position. For text arrays, use a scalar or an array matching str.",
            }],
            outputs: OUTPUT,
        },
    ],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[BuiltinErrorDescriptor {
        code: "RM-EXTRACT-ARGUMENT",
        identifier: Some("RunMat:extract:InvalidArgument"),
        when: "The number, type, shape, or value of the arguments is invalid.",
        message: "extract: invalid input or output arguments",
    }],
};

const DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    title: Some("extract"),
    slug: Some("extract"),
    summary: "Extract matching text or select characters by position.",
    description: "Pass a pattern to collect matching substrings, or pass a numeric position to select a character. Position 1 selects the first character.",
    keywords: &["extract", "substring", "position", "pattern"],
    related: &["extractAfter", "extractBefore", "extractBetween", "count", "pattern"],
    sections: &[
        BuiltinDocumentationSection {
            heading: "Select characters by position",
            paragraphs: &["Use one position for all text elements or supply one per element in a numeric array the same size as the text. For a single character vector, you can also pass an array of positions; the result is a cell array shaped like that array. Each position must be a positive integer within the corresponding text."],
        },
        BuiltinDocumentationSection {
            heading: "Extract pattern matches",
            paragraphs: &["Pass a substring, a pattern object, or an array of alternatives. For a column of strings that each contain two matches, the result has two columns: one for the first match and one for the second. A character vector or cell array of character vectors returns its matches as a cell array."],
        },
        BuiltinDocumentationSection {
            heading: "Extract text from tall values",
            paragraphs: &[
                "In an unrestricted session, pass retained host text or a row-wise arrayDatastore with OutputType='same' to tall, then call extract. Use gather to evaluate the result. The datastore's ReadSize sets the row batches; the extracted result keeps the same shape and order regardless of batch size.",
                "A selected pinned FileDatastore can also supply the input. With the default UniformRead=false, use a ReadFcn that returns one character vector per file, such as @fileread. Call extract directly on the tall datastore. Gather runs the captured reader for each file and returns a cell array in file order. Use a scalar position, a column of positions with one row per file, or a pattern.",
                "With UniformRead=true, use a ReadFcn that returns a text column, such as @readlines. The reads concatenate vertically into one text column in file order, and extract returns one result row per line, as it does for in-memory text.",
                "A Pattern array must have first dimension 1. Pass positions and patterns as ordinary arrays.",
            ],
        },
        BuiltinDocumentationSection {
            heading: "Current limits",
            paragraphs: &["Pattern extraction requires the same number of matches in each nonmissing element, including across tall batches. A missing string element returns `<missing>` in every match column of its row, and an input whose elements are all missing returns one missing column; this form requires an unrestricted host workspace. A memory-limited host workspace supports ordinary numeric positions, literal text and `digitsPattern`, including arrays of literal and digit patterns. General regular expressions and tall extraction require an unrestricted host workspace. FileDatastore extraction does not compose with other deferred transforms. UniformRead=true, Parquet columns, distributed inputs and tall selectors are unavailable."],
        },
    ],
    examples: &[BuiltinExample {
        id: "extract-first-character",
        title: "Select the first character",
        program: "initial = extract(\"RunMat\", 1);",
        display_output: None,
        compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::Portable,
        fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions {
            source: "assert(isequal(initial, \"R\"));",
        },
    }, BuiltinExample {
        id: "extract-character-matches",
        title: "Find matches in a character vector",
        program: "separators = extract('a:b:c', ':');",
        display_output: None,
        compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::Portable,
        fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions {
            source: "assert(iscell(separators) && numel(separators) == 2 && isequal(separators{1}, ':') && isequal(separators{2}, ':'));",
        },
    }],
    evidence: BuiltinDocumentationEvidence {
        implementation: &[BuiltinDocumentationLink {
            label: "Text extraction",
            target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/strings/transform/extract.rs"),
        }],
        verification: &[BuiltinEvidenceReference {
            kind: BuiltinEvidenceKind::UnitTest,
            label: "Position and match-array behavior",
            location: "crates/runmat-runtime/src/builtins/strings/transform/compat/tests.rs",
        }, BuiltinEvidenceReference {
            kind: BuiltinEvidenceKind::UnitTest,
            label: "Finite literal and numeric results, shape and exact claim retirement",
            location: "crates/runmat-runtime/src/builtins/strings/transform/compat/tests.rs::extract_literal_patterns_keep_exact_shared_text_shape_and_retirement",
        }, BuiltinEvidenceReference {
            kind: BuiltinEvidenceKind::IntegrationTest,
            label: "Deferred numeric and pattern extraction across retained row partitions",
            location: "crates/runmat-vm/tests/tables_timetables.rs::tall_extract_preserves_positions_and_global_match_lanes_across_row_chunks",
        }, BuiltinEvidenceReference {
            kind: BuiltinEvidenceKind::UnitTest,
            label: "Pinned file reads, text extraction, and stale input refusal",
            location: "crates/runmat-runtime/src/builtins/table/builtins/tall/file_datastore/tests.rs::pinned_file_datastore_tail_defers_reads_and_retains_only_trailing_cells",
        }],
        notes: &[],
    },
    status: Some(BuiltinDocumentationStatus::Partial),
    ..EXTRACT_AFTER_CATALOG_ENTRY.documentation
};

pub const EXTRACT_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "extract" },
    descriptor: &DESCRIPTOR,
    documentation: DOCUMENTATION,
    contract: BuiltinContractDeclaration {
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
        ..EXTRACT_AFTER_CATALOG_ENTRY.contract
    },
    extensions: &[],
    integer_capabilities: &[
        BuiltinIntegerCapabilityDescriptor {
            form: "newStr = extract(str, integer_pos)",
            backend: BuiltinIntegerBackendRule::HostOnly,
            notes: "Positions are exact one-based controls. String inputs return strings; character and cell inputs return cells of character vectors.",
            ..EXTRACT_AFTER_INTEGER_CAPABILITIES[0]
        },
        BuiltinIntegerCapabilityDescriptor {
            form: "newStr = extract(integer_str, selector)",
            ..EXTRACT_AFTER_INTEGER_CAPABILITIES[1]
        },
    ],
    integer_audit: None,
    ..EXTRACT_AFTER_CATALOG_ENTRY
};

pub(super) const ENTRIES: &[&BuiltinCatalogEntry] = &[&EXTRACT_CATALOG_ENTRY];

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    if request.arguments.len() != 2 {
        diagnostics.push(argument_error(
            "RM-EXTRACT-ARITY",
            "expected text and a pattern or position",
            0,
        ));
    }
    let output = match request.arguments.first().map(|value| &value.kind) {
        Some(ValueKindFact::String) => host(ValueKindFact::String, ShapeFact::Unknown),
        Some(ValueKindFact::Character | ValueKindFact::Cell(_)) => host(
            ValueKindFact::Cell(CellFact {
                element: Box::new(host(ValueKindFact::Character, ShapeFact::Unknown)),
                elements: Vec::new(),
                elements_complete: false,
            }),
            ShapeFact::Unknown,
        ),
        Some(ValueKindFact::Object(object))
            if object
                .runtime_class
                .as_ref()
                .is_some_and(|class| class.is(runmat_types::standard::TALL)) =>
        {
            ValueFact::proven(
                ValueKindFact::Object(object.clone()),
                ShapeFact::Unknown,
                runmat_types::StorageFact::Opaque,
            )
        }
        _ => ValueFact::unknown(DynamicReason::RuntimeValue),
    };
    finish_fixed(entry, request, output, diagnostics)
}
