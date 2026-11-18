use crate::catalog::inference::{argument_error, finish_fixed};
use crate::*;
use runmat_types::*;

const fn parameter(name: &'static str, description: &'static str) -> BuiltinParamDescriptor {
    BuiltinParamDescriptor {
        name,
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description,
    }
}
const DATA: BuiltinParamDescriptor = parameter(
    "A",
    "Input array. This host slice accepts real dense numeric arrays.",
);
const DIM: BuiltinParamDescriptor = parameter("dim", "Positive dimension, distinct positive dimension vector, or 'all'. Defaults to the first nonsingleton dimension.");
const NAME: BuiltinParamDescriptor = parameter("Name", "Statistics for arrays; the complete MATLAB surface also has Detail and DataVariables for tables and timetables.");
const OPTION: BuiltinParamDescriptor = parameter(
    "Value",
    "Statistic name or a string/cell array of names. The default is 'default'.",
);
const OUTPUT: &[BuiltinParamDescriptor] = &[parameter("s", "Scalar structure containing Size, Type and selected statistic fields. Omit the output to display the summary instead.")];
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
pub const SUMMARY_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        signature("summary(A)", &[DATA]), signature("s = summary(A)", &[DATA]),
        signature("s = summary(A, dim)", &[DATA, DIM]),
        signature("s = summary(A, Name=Value)", &[DATA, NAME, OPTION]),
        signature("s = summary(A, dim, Name=Value)", &[DATA, DIM, NAME, OPTION]),
    ],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[
        BuiltinErrorDescriptor { code: "RM.SUMMARY.INVALID_ARGUMENT", identifier: Some("RunMat:summary:InvalidArgument"), when: "The input count, dimension, statistic name or output count is invalid.", message: "summary: invalid argument" },
        BuiltinErrorDescriptor { code: "RM.SUMMARY.UNSUPPORTED_FORM", identifier: Some("RunMat:summary:UnsupportedForm"), when: "The requested container, statistic or callback needs a summary owner not implemented in this host slice.", message: "summary: unsupported form" },
    ],
};
fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let diagnostics = if (1..=4).contains(&request.arguments.len()) {
        vec![]
    } else {
        vec![argument_error(
            "RM.CATALOG.SUMMARY.ARITY",
            "expected input data, optional dimensions and a Statistics name-value pair",
            0,
        )]
    };
    finish_fixed(
        entry,
        request,
        ValueFact::scalar(ValueKindFact::Struct(StructFact::scalar(
            Default::default(),
            false,
        ))),
        diagnostics,
    )
}
pub const SUMMARY_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "summary" },
    descriptor: &SUMMARY_DESCRIPTOR,
    documentation: BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some("summary"), slug: Some("summary"),
        summary: "Display descriptive statistics or return them in a structure.",
        description: "Call `summary(A)` to display the size, class and default statistics of a real dense numeric array. Assign `s = summary(A)` to return a scalar structure without printing. Each statistic uses the existing reduction for the selected dimensions.",
        keywords: &["summary", "statistics", "missing", "metadata"], related: &["mean", "median", "std", "ismissing", "head", "tail"],
        sections: &[
            BuiltinDocumentationSection { heading: "Choose dimensions", paragraphs: &[
                "The default is the first dimension whose size is not one, including an empty dimension. Use `summary(A,2)` for row statistics, a vector such as `[1 3]` for several axes, or `'all'` for the entire array. Size always describes the original array, not the reduction result.",
            ] },
            BuiltinDocumentationSection { heading: "Choose statistics", paragraphs: &[
                "Single and double defaults are NumMissing, Min, Median, Max, Mean and Std. Integer defaults omit Std at the R2026a target; MathWorks added integer default standard deviation in R2026b. Missing observations are omitted from named statistics. NumMissing counts them instead. Standard deviation and variance use sample normalization.",
                "Set Statistics to a text name, string array or cell array of names. Supported floating statistics are nummissing, min, median, max, mean, std, var, sum, q1, q3, range and mode. For example, `Statistics={'default','var','sum'}` extends the defaults. Duplicate names appear once, in first-request order. Mode currently requires a scalar operating dimension. Statistics='none' returns only Size and Type.",
                "Integer arrays support their defaults and explicit nummissing, min, median, max, mean and sum. Extrema and median retain the canonical integer storage rather than passing through a double data mirror. Other integer opt-in statistics require applicability and error-omission qualification.",
            ] },
            BuiltinDocumentationSection { heading: "Read or display the result", paragraphs: &[
                "With one output, s.Size is a double row vector and s.Type is a character row vector. Remaining fields have the existing reduction's shape and class. With no output, the summary uses RunMat's console and numeric display formatting, and returns no values. The display header shows size and class; source-variable labels and MATLAB's exact table layout remain unqualified.",
            ] },
            BuiltinDocumentationSection { heading: "Check supported data and execution paths", paragraphs: &[
                "This checkpoint implements ordinary host execution for real dense single, double and integer arrays on portable Runtime code. Finite-managed contexts refuse the operation before option planning because its option and formatting workspace has no complete bound. GPU, sparse, distributed and tall arrays have no qualified summary route here.",
                "The full MATLAB API also summarizes logical, categorical, character/string/cell text, temporal, enumeration, table, timetable and custom arrays. Those forms remain open here. Table options Detail and DataVariables, table metadata, timetable row-time summaries, custom statistic handles, counts, numunique, nnz and allstats need their existing domain/callback owners. They fail explicitly instead of producing placeholder fields. Combining none with other names is also unqualified.",
                "MATLAB omits statistics whose functions fail. This slice propagates unexpected reduction failures, including cancellation and resource errors; it does not yet implement complete semantic-error omission. Nested callback results and their field-name/shape rules need a separate callable publication path.",
            ] },
        ],
        examples: &[
            BuiltinExample { id: "missing-column-summary", title: "Summarize measurements by column", program: "A = [1 2; 3 4; NaN 6];\ns = summary(A);\ns.Mean\ns.NumMissing", display_output: None, compatibility: BuiltinExampleCompatibility::Matlab, harness: BuiltinExampleHarness::Portable, fixture: BuiltinExampleFixture::None, requirements: BuiltinExampleRequirements::NONE, verification: BuiltinExampleVerification::Assertions { source: "assert(isequal(s.Mean,[2 4])); assert(isequal(s.NumMissing,[1 0]));" } },
            BuiltinExample { id: "additional-statistics", title: "Add variance and sum", program: "A = [1 2; 3 4; 5 6];\ns = summary(A, Statistics={'default','var','sum'});\ns.Var\ns.Sum", display_output: None, compatibility: BuiltinExampleCompatibility::Matlab, harness: BuiltinExampleHarness::Portable, fixture: BuiltinExampleFixture::None, requirements: BuiltinExampleRequirements::NONE, verification: BuiltinExampleVerification::Assertions { source: "assert(isequal(s.Var,[4 4])); assert(isequal(s.Sum,[9 12]));" } },
        ],
        links: &[
            BuiltinDocumentationLink { label: "MathWorks R2024b summary reference", target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/releases/R2024b/matlab/ref/double.summary.html") },
            BuiltinDocumentationLink { label: "MathWorks summary release history", target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/matlab/ref/double.summary.html") },
        ],
        evidence: BuiltinDocumentationEvidence { verification: &[BuiltinEvidenceReference { kind: BuiltinEvidenceKind::UnitTest, label: "Composed numeric summaries, display and frontier", location: "builtins::stats::summary::data_summary::tests" }], ..BuiltinDocumentationEvidence::EMPTY },
        status: Some(BuiltinDocumentationStatus::Partial), ..BuiltinDocumentation::EMPTY
    },
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Incomplete,
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
        purity: BuiltinPurity::Impure,
        effects: &[EffectKind::FilesystemWrite, EffectKind::UserInterface, EffectKind::MaySuspend, EffectKind::MayThrow],
        ..super::mode::MODE_CATALOG_ENTRY.contract
    },
    placement: BuiltinPlacementContract {
        preparation: BuiltinOperandPreparation::RuntimeOwned,
        accelerator: BuiltinAcceleratorPolicy::Forbidden,
        residency: BuiltinResidencyPolicy::Host,
        distributed: BuiltinDistributedPolicy::Unsupported,
        ..super::mode::MODE_CATALOG_ENTRY.placement
    },
    integer_capabilities: &[], integer_audit: None,
    suppress_auto_output: true,
    ..super::mode::MODE_CATALOG_ENTRY
};
pub(super) const ENTRIES: &[&BuiltinCatalogEntry] = &[&SUMMARY_CATALOG_ENTRY];
