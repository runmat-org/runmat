//! Legacy nominal constructor; methods register through their own contracts.
use super::{entry, facts};
use crate::{
    catalog::inference::{argument_error, finish_fixed},
    *,
};
use runmat_types::{standard, CallInference, CallRequest, ShapeFact};

const X: BuiltinParamDescriptor = parameter("X", "Source observations.");
const LABELS: BuiltinParamDescriptor = parameter("labels", "One text label per level or bin.");
const LEVELS: BuiltinParamDescriptor = parameter("levels", "Explicit levels in label order.");
const EMPTY: BuiltinParamDescriptor = parameter("levels", "Empty array for the edge form.");
const EDGES: BuiltinParamDescriptor = parameter("edges", "Strictly increasing numeric bin edges.");
const OUTPUT: BuiltinParamDescriptor = parameter("B", "A legacy nominal array.");

const fn parameter(name: &'static str, description: &'static str) -> BuiltinParamDescriptor {
    BuiltinParamDescriptor {
        name,
        description,
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
    }
}

pub const NOMINAL_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "B = nominal(X)",
            inputs: &[X],
            outputs: &[OUTPUT],
        },
        BuiltinSignatureDescriptor {
            label: "B = nominal(X, labels)",
            inputs: &[X, LABELS],
            outputs: &[OUTPUT],
        },
        BuiltinSignatureDescriptor {
            label: "B = nominal(X, labels, levels)",
            inputs: &[X, LABELS, LEVELS],
            outputs: &[OUTPUT],
        },
        BuiltinSignatureDescriptor {
            label: "B = nominal(X, labels, [], edges)",
            inputs: &[X, LABELS, EMPTY, EDGES],
            outputs: &[OUTPUT],
        },
    ],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[TABLE_ERROR_INVALID_ARGUMENT, TABLE_ERROR_INVALID_VARIABLE],
};

const REFERENCE: BuiltinDocumentationLink = BuiltinDocumentationLink {
    label: "MathWorks nominal reference",
    target: BuiltinDocumentationLinkTarget::External(
        "https://www.mathworks.com/help/stats/nominal.html",
    ),
};
const SOURCE: BuiltinDocumentationLink = BuiltinDocumentationLink {
    label: "Shared category storage and constructor",
    target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/table/containers/categorical.rs"),
};

const DEFINITION: entry::Definition = entry::Definition {
    name: "nominal",
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    descriptor: &NOMINAL_DESCRIPTOR,
    documentation: BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some("nominal"),
        slug: Some("nominal"),
        summary: "Create a legacy nominal array from unordered observations.",
        description: "Use `nominal(X)` to assign labels to the sorted levels in `X`. For new code, use `categorical`.",
        keywords: &["nominal", "unordered", "category", "levels", "labels", "bins"],
        related: &["categorical", "iscategorical", "ordinal", "nominal.getlevels", "nominal.levelcounts"],
        sections: &[
            BuiltinDocumentationSection { heading: "Label levels and bins", paragraphs: &[
                "Supply labels in inferred level order or pass the levels explicitly. Duplicate labels combine levels. An observation outside the explicit levels is undefined.",
                "For numeric bins, pass an empty third argument and one more edge than labels. Bins include their left edge. The last bin also includes its right edge.",
            ]},
            BuiltinDocumentationSection { heading: "Input and result", paragraphs: &[
                "Use real numeric, logical, string, character, cell arrays of character vectors, or categorical observations. A character matrix supplies one observation per row. An empty character vector in a cell, an empty or missing string, NaN, and an undefined categorical observation default to an undefined result. Include the corresponding value in `levels` and supply its label to make it a defined level. Numeric levels compare at their stored precision.",
                "The result has class nominal. The constructor requires host values and unrestricted workspace. The result retains its own class when indexed; it is not a categorical array.",
            ]},
            BuiltinDocumentationSection { heading: "Read labels and select observations", paragraphs: &[
                "Use `B.getlabels()` to read level labels as a row cell array of character vectors. The result includes declared levels that have no observations. Parenthesis selection uses ordinary array indices, including logical indices, colon and multidimensional selectors. Selected arrays retain the original level dictionary, including unused levels and undefined observations.",
                "Use `getlevels(B)` to get one nominal observation per declared level. Use `levelcounts(B)` to count those levels, or pass a dimension to count down columns, across rows or along an N-D axis.",
                "Use `reshape(B,newSize)` to change the dimensions without copying observations or changing their order. The result retains the nominal class and level dictionary.",
                "Use `isundefined(B)` to find undefined observations without changing the array. Its logical result keeps the observation shape.",
                "Direct label and level reads, counts, and single-step parenthesis selection support finite managed host allocation. Dotted and chained method resolution currently require unrestricted host workspace. Assignment, level mutation, legacy conversions and grouping methods remain unsupported. The ordinal constructor currently returns an ordinal categorical array; these nominal methods do not change that separate compatibility limit.",
            ]},
            BuiltinDocumentationSection { heading: "Save and load", paragraphs: &[
                "RunMat MAT files preserve the nominal class, observation shape, undefined entries, and unused levels. Loading requires unrestricted host workspace. MATLAB's legacy object serialization format is not covered by this path.",
            ]},
        ],
        examples: &[BuiltinExample {
            id: "nominal-class",
            title: "Retain the legacy class",
            program: "B = nominal([3 1 3]);",
            display_output: None,
            compatibility: BuiltinExampleCompatibility::Matlab,
            harness: BuiltinExampleHarness::Portable,
            fixture: BuiltinExampleFixture::None,
            requirements: BuiltinExampleRequirements::NONE,
            verification: BuiltinExampleVerification::Assertions {
                source: "assert(strcmp(class(B), 'nominal'));\nassert(~iscategorical(B));",
            },
        }],
        example_exemption: None,
        faqs: &[],
        links: &[REFERENCE, SOURCE],
        media: &[],
        evidence: BuiltinDocumentationEvidence {
            implementation: &[SOURCE],
            verification: &[
                BuiltinEvidenceReference {
                    kind: BuiltinEvidenceKind::UnitTest,
                    label: "Shared ordered and nominal constructor behavior",
                    location: "crates/runmat-runtime/src/builtins/table/tests.rs",
                },
                BuiltinEvidenceReference {
                    kind: BuiltinEvidenceKind::UnitTest,
                    label: "Nominal class and level dictionary round trip in a RunMat MAT file",
                    location: "crates/runmat-runtime/src/builtins/io/mat/load/tests.rs",
                },
            ],
            notes: &[],
        },
        introduced: None,
        status: Some(BuiltinDocumentationStatus::Partial),
    },
    inference: infer,
    extensions: &[],
    integer_capabilities: &[],
};

pub const NOMINAL_CATALOG_ENTRY: BuiltinCatalogEntry = {
    let mut entry = entry::entry(DEFINITION);
    entry.placement.residency = BuiltinResidencyPolicy::Host;
    entry
};

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    facts::arity(request, 1, Some(4), &mut diagnostics);
    if request.arguments.len() == 4
        && request.arguments[2]
            .shape
            .element_count()
            .is_some_and(|n| n != 0)
    {
        diagnostics.push(argument_error(
            TABLE_ERROR_INVALID_ARGUMENT.code,
            "nominal edges require an empty levels argument",
            2,
        ));
    }
    let shape = request
        .arguments
        .first()
        .map(facts::code_shape)
        .unwrap_or(ShapeFact::Unknown);
    finish_fixed(
        entry,
        request,
        facts::discrete_array(standard::NOMINAL, shape),
        diagnostics,
    )
}
