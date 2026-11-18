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
    "Input array, table or timetable. The host route supports real dense numeric arrays, strings, duration arrays, selected categorical/logical statistics, table variables and supported duration timetable axes.",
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
        signature("s = summary(T, Name1=Value1, Name2=Value2)", &[DATA, NAME, OPTION, NAME, OPTION]),
        signature("s = summary(T, Name1=Value1, Name2=Value2, Name3=Value3)", &[DATA, NAME, OPTION, NAME, OPTION, NAME, OPTION]),
    ],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[
        BuiltinErrorDescriptor { code: "RM.SUMMARY.INVALID_ARGUMENT", identifier: Some("RunMat:summary:InvalidArgument"), when: "The input count, dimension, statistic name or output count is invalid.", message: "summary: invalid argument" },
        BuiltinErrorDescriptor { code: "RM.SUMMARY.UNSUPPORTED_FORM", identifier: Some("RunMat:summary:UnsupportedForm"), when: "The requested container, statistic or callback needs a summary owner not implemented in this host slice.", message: "summary: unsupported form" },
    ],
};
fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let diagnostics = if matches!(request.arguments.len(), 1..=5 | 7) {
        vec![]
    } else {
        vec![argument_error(
            "RM.CATALOG.SUMMARY.ARITY",
            "expected input data, optional array dimensions, or supported summary name-value pairs",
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
        description: "Call `summary(A)` to display size, class and descriptive statistics. Assign `s = summary(A)` to return a scalar structure without printing. Real dense arrays use the selected reduction dimensions. Tables summarize observations in each selected variable; supported timetables include the row-time summary first.",
        keywords: &["summary", "statistics", "missing", "metadata"], related: &["mean", "median", "std", "ismissing", "head", "tail"],
        sections: &[
            BuiltinDocumentationSection { heading: "Choose dimensions", paragraphs: &[
                "The default is the first dimension whose size is not one, including an empty dimension. Use `summary(A,2)` for row statistics, a vector such as `[1 3]` for several axes, or `'all'` for the entire array. Size always describes the original array, not the reduction result.",
            ] },
            BuiltinDocumentationSection { heading: "Choose statistics", paragraphs: &[
                "Single and double defaults are NumMissing, Min, Median, Max, Mean and Std. Integer defaults omit Std at the R2026a target; MathWorks added integer default standard deviation in R2026b. Missing observations are omitted from named statistics. NumMissing counts them instead. Standard deviation and variance use sample normalization.",
                "Set Statistics to a text name, string array or cell array of names. Supported floating statistics are nummissing, min, median, max, mean, std, var, sum, q1, q3, range and mode. For example, `Statistics={'default','var','sum'}` extends the defaults. Duplicate names appear once, in first-request order. Mode uses the canonical scalar, vector or all-dimensions owner. For arrays, Statistics='none' returns only Size and Type.",
                "Integer arrays support their defaults and explicit nummissing, min, median, max, mean and sum. Extrema and median retain the canonical integer storage rather than passing through a double data mirror. Other integer opt-in statistics require applicability and error-omission qualification.",
            ] },
            BuiltinDocumentationSection { heading: "Display distinct and nonzero counts", paragraphs: &[
                "With no output, Statistics='numunique' displays the number of distinct nonmissing values in each operating slice. Statistics='nnz' displays the number of nonzero, nonmissing values. Real dense numeric and logical inputs support these counting selectors; string inputs support numunique. Numunique preserves exact integer identity and distinguishes an empty string from a missing string. Table and supported duration-timetable columns use the same producers and existing variable selectors.",
                "For real floating numeric arrays, Statistics='allstats' displays all applicable numeric selectors: nummissing, min, median, max, q1, q3, mean, std, var, mode, range, sum, numunique and nnz. Counts is the category/logical-count selector and has a separate output contract. Integer, string, logical and temporal allstats remain unsupported rather than return a truncated set. Select numeric table variables when requesting this display form.",
                "Logical inputs default to counts. The display reports true and false counts through the existing Boolean reductions; explicit nummissing, numunique and nnz are also supported. Requests for a structure that would contain numunique, nnz or category/logical counts fail explicitly until the exact R2026a field names, classes and order are verified. Display labels use selector spellings and literal Boolean values; MATLAB's exact console layout remains unqualified. These limits do not change existing known structured outputs.",
            ] },
            BuiltinDocumentationSection { heading: "Summarize categorical groups", paragraphs: &[
                "Nonordinal categorical arrays default to category counts and NumMissing. Display lists every declared category in dictionary order, including unused categories with zero counts. NumMissing counts undefined observations and is displayed even when zero; Statistics='counts' omits it. Category labels remain text values, so spaces or labels such as Size cannot replace summary metadata. The RunMat layout prints each category's actual reduced count array through the existing numeric formatter.",
                "Use a positive scalar operating dimension for categorical arrays. Each count retains the canonical reduction shape for the remaining dimensions, including multidimensional groups and dimensions beyond the stored rank. 'all' and dimension vectors are not supported for categorical input. These rules also apply to categorical table variables, which always reduce observations along dimension one.",
                "Statistics='nummissing' returns the known Size, Type and numeric NumMissing fields. Structured category Counts remains unsupported pending an exact field/shape oracle. Ordinal defaults display counts, NumMissing, Min, Median and Max. Explicit nummissing/min/median/max/none can return known fields without Counts. Ordinal median uses the canonical median and rounding owners, preserves the dictionary, and selects the higher category at a half-category midpoint. Summary omits undefined observations from these statistics. Other categorical statistics, including allstats and numunique, remain open.",
            ] },
            BuiltinDocumentationSection { heading: "Read or display the result", paragraphs: &[
                "With one output for an array, s.Size is a double row vector and s.Type is a character row vector. Remaining fields have the existing reduction's shape and class. With no output, the summary uses RunMat's console and numeric display formatting, and returns no values. The display header shows size and class; source-variable labels and MATLAB's exact table layout remain unqualified.",
            ] },
            BuiltinDocumentationSection { heading: "Summarize selected table variables", paragraphs: &[
                "For a table, each output field uses the original variable label and contains an ordered scalar structure: Size, Type, Description, Units, Continuity, then applicable statistics. Description and Units are character row vectors from the canonical table Properties. This slice supports empty Continuity; nonempty typed continuity and custom table/variable properties fail explicitly until their projection owners are available.",
                "DataVariables uses the table's existing names, indices, logical vectors, patterns, predicates and vartype selectors. Selected variables retain selector order and original metadata positions. Numeric columns share the array reducers, always along dimension one; a one-row multicolumn variable therefore retains one statistic per data column. Standalone strings and string variables default to NumMissing. Strings also support the display-only numunique selector. Other named numeric statistics are inapplicable to strings. Logical columns support default counts display and explicit nummissing, numunique and nnz. Categorical columns use the category rules above; Detail='high' displays their selected category counts, while low detail keeps NumMissing and other selected statistics. Structured Counts schemas remain open. Other column classes currently require Statistics='none' for metadata-only summaries.",
                "Detail='low' displays table description and each selected variable's label, type, units and description. Detail='high' also displays standard table properties, variable Size and Continuity. Detail does not change the returned structure. Do not supply an operating dimension for table or timetable input. Repeated DataVariables entries, nonempty continuity and custom properties remain explicit unsupported forms.",
            ] },
            BuiltinDocumentationSection { heading: "Summarize elapsed times", paragraphs: &[
                "Standalone host duration arrays default to NumMissing, Min, Median, Max, Mean and Std. Scalar, vector and all-dimensions requests use the same numeric reducers on the canonical linear day component. Selected elapsed-time statistics retain the duration class and original Format; NumMissing is numeric. Sum, quartiles, range and mode use the same projection. Variance and allstats remain unsupported. Empty arrays support only Statistics='none' or 'nummissing' pending empty temporal result qualification. Duration-valued table data variables still require Statistics='none'.",
            ] },
            BuiltinDocumentationSection { heading: "Summarize duration timetable axes", paragraphs: &[
                "Supported timetables publish the actual row-time dimension label before selected variables, even if DataVariables selects none. For finite ascending duration row times with at least two exactly affine values, the row structure contains Size, Type, SampleRate, StartTime, requested statistics and TimeStep. SampleRate is measured in samples per second. StartTime, TimeStep and supported duration statistics retain the real duration class and formatting; NumMissing is numeric. Duration variance remains unsupported pending unit/output-class qualification.",
                "Empty duration axes support Statistics='none' and 'nummissing', with numeric NaN SampleRate, StartTime and TimeStep. Default empty temporal statistics, singleton cadence, nonexact/irregular axes and datetime/calendar axes fail explicitly. The duration inspector shares padding's canonical exact-affine probe; it does not infer calendar or DST steps. Archived R2024b references establish the available metadata contract; exact R2026a release qualification remains open.",
            ] },
            BuiltinDocumentationSection { heading: "Check supported data and execution paths", paragraphs: &[
                "This checkpoint implements ordinary host execution for real dense single, double and integer arrays, strings, selected categorical/logical statistics, and tables and supported duration timetables with the column limits above, on portable Runtime code. Finite-managed contexts refuse the operation before option planning because its option and formatting workspace has no complete bound. GPU, sparse, distributed and tall statistic routes are unqualified.",
                "Character/cell text, standalone datetime/calendarDuration, enumeration and custom summaries remain open. Remaining timetable axes require canonical calendar/regularity evidence. Custom statistic handles, remaining categorical statistics and structured counting outputs need further owner work. Combining none with other names is unqualified.",
                "MATLAB omits statistics whose functions fail. This slice propagates unexpected reduction failures, including cancellation and resource errors; it does not yet implement complete semantic-error omission. Nested callback results and their field-name/shape rules need a separate callable publication path.",
            ] },
        ],
        examples: &[
            BuiltinExample { id: "missing-column-summary", title: "Summarize measurements by column", program: "A = [1 2; 3 4; NaN 6];\ns = summary(A);\ns.Mean\ns.NumMissing", display_output: None, compatibility: BuiltinExampleCompatibility::Matlab, harness: BuiltinExampleHarness::Portable, fixture: BuiltinExampleFixture::None, requirements: BuiltinExampleRequirements::NONE, verification: BuiltinExampleVerification::Assertions { source: "assert(isequal(s.Mean,[2 4])); assert(isequal(s.NumMissing,[1 0]));" } },
            BuiltinExample { id: "additional-statistics", title: "Add variance and sum", program: "A = [1 2; 3 4; 5 6];\ns = summary(A, Statistics={'default','var','sum'});\ns.Var\ns.Sum", display_output: None, compatibility: BuiltinExampleCompatibility::Matlab, harness: BuiltinExampleHarness::Portable, fixture: BuiltinExampleFixture::None, requirements: BuiltinExampleRequirements::NONE, verification: BuiltinExampleVerification::Assertions { source: "assert(isequal(s.Var,[4 4])); assert(isequal(s.Sum,[9 12]));" } },
            BuiltinExample { id: "selected-table-summary", title: "Summarize selected measurements", program: "BP = [120 80; 130 90];\nTemp = single([36; 38]);\nPatient = [\"Ada\"; \"Lin\"];\nT = table(BP, Temp, Patient, 'VariableNames', {'BP','Temp','Patient'});\ns = summary(T, DataVariables={'BP','Temp'});\ns.BP.Mean", display_output: None, compatibility: BuiltinExampleCompatibility::Matlab, harness: BuiltinExampleHarness::Portable, fixture: BuiltinExampleFixture::None, requirements: BuiltinExampleRequirements::NONE, verification: BuiltinExampleVerification::Assertions { source: "assert(isequal(s.BP.Mean,[125 85])); assert(strcmp(s.Temp.Type,'single'));" } },
            BuiltinExample { id: "categorical-groups", title: "Display categories in their declared order", program: "C = categorical([\"red\"; \"green\"; \"red\"], [\"green\" \"red\" \"unused\"]);\nsummary(C)\ns = summary(C, Statistics='nummissing');\ns.NumMissing", display_output: None, compatibility: BuiltinExampleCompatibility::Matlab, harness: BuiltinExampleHarness::Portable, fixture: BuiltinExampleFixture::None, requirements: BuiltinExampleRequirements::NONE, verification: BuiltinExampleVerification::Assertions { source: "assert(isequal(s.NumMissing,0));" } },
        ],
        links: &[
            BuiltinDocumentationLink { label: "MathWorks R2024b summary reference", target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/releases/R2024b/matlab/ref/double.summary.html") },
            BuiltinDocumentationLink { label: "MathWorks summary release history", target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/matlab/ref/double.summary.html") },
            BuiltinDocumentationLink { label: "MathWorks R2024b table variable metadata", target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/releases/R2024b/matlab/matlab_prog/rename-and-describe-table-variables.html") },
            BuiltinDocumentationLink { label: "MathWorks R2024b timetable properties", target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/releases/R2024b/matlab/ref/timetable.html") },
            BuiltinDocumentationLink { label: "MathWorks R2024b category count and summary groups", target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/releases/R2024b/matlab/ref/categorical.countcats.html") },
        ],
        evidence: BuiltinDocumentationEvidence { verification: &[BuiltinEvidenceReference { kind: BuiltinEvidenceKind::UnitTest, label: "Composed numeric summaries and display", location: "builtins::stats::summary::descriptive::data_summary::tests" }], ..BuiltinDocumentationEvidence::EMPTY },
        status: Some(BuiltinDocumentationStatus::Partial), ..BuiltinDocumentation::EMPTY
    },
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Incomplete,
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
        purity: BuiltinPurity::Impure,
        effects: &[EffectKind::FilesystemWrite, EffectKind::UserInterface, EffectKind::MaySuspend, EffectKind::MayThrow],
        ..super::super::mode::MODE_CATALOG_ENTRY.contract
    },
    placement: BuiltinPlacementContract {
        preparation: BuiltinOperandPreparation::RuntimeOwned,
        accelerator: BuiltinAcceleratorPolicy::Forbidden,
        residency: BuiltinResidencyPolicy::Host,
        distributed: BuiltinDistributedPolicy::Unsupported,
        ..super::super::mode::MODE_CATALOG_ENTRY.placement
    },
    integer_capabilities: &[], integer_audit: None,
    suppress_auto_output: true,
    ..super::super::mode::MODE_CATALOG_ENTRY
};
