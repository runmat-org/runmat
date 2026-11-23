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
    "Input array, table, timetable, or tall table or timetable: numeric, logical, character, string, cell array of character vectors, categorical, datetime, duration, calendarDuration or enumeration data.",
);
const DIM: BuiltinParamDescriptor = parameter("dim", "Positive dimension, distinct positive dimension vector, or 'all'. Defaults to the first nonsingleton dimension.");
const NAME: BuiltinParamDescriptor = parameter("Name", "Statistics for arrays; the complete MATLAB surface also has Detail and DataVariables for tables and timetables.");
const OPTION: BuiltinParamDescriptor = parameter(
    "Value",
    "Statistic name, function handle, or a string or cell array of names and function handles. The default is 'default'.",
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
                "The input type sets the default statistics. Single, double, datetime and duration arrays default to NumMissing, Min, Median, Max, Mean and Std. Integer arrays default to the same list without Std, as in R2026a (R2026b added integer standard deviation). Logical arrays default to counts. Nonordinal categorical arrays default to counts and NumMissing; ordinal arrays add Min, Median and Max. String, character, cell arrays of character vectors and calendarDuration arrays default to NumMissing. Enumeration arrays default to member counts.",
                "Set Statistics to a name, a string array, or a cell array of names and function handles. The names are default, nummissing, min, median, max, q1, q3, mean, std, var, mode, range, sum, numunique, nnz, counts, allstats and none. For example, `Statistics={'default','var','sum'}` extends the defaults. Duplicates appear once, in first-request order. Statistics='none' returns only the metadata fields and cannot be combined with other names.",
                "A statistic that does not apply to the input type is omitted from the result. Integer arrays have no Std, Var, Q1 or Q3. Datetime arrays have no Var, Sum or NNZ. Duration arrays have no Var. Logical arrays have counts, NumMissing, NumUnique and NNZ. Text arrays have NumMissing and NumUnique, and calendarDuration arrays have NumMissing. Statistics='allstats' selects every statistic that applies to the input type.",
                "Missing elements are omitted from the named statistics. NumMissing counts them. Standard deviation and variance use sample normalization. NumUnique counts distinct nonmissing elements and NNZ counts nonzero, nonmissing elements in each operating slice.",
            ] },
            BuiltinDocumentationSection { heading: "Add your own statistic", paragraphs: &[
                "A function handle in Statistics receives the whole input array, missing elements included, and must return a scalar or an array the size of the input with one row. For example, `summary(A, Statistics={'default', @sum})` adds a field named sum whose value includes NaN elements. A named function publishes a field with its own name. An anonymous function publishes Fun1, Fun2 and so on, numbered among the anonymous handles of the request. If the function throws an error, the summary omits that statistic; cancellation still stops the call.",
            ] },
            BuiltinDocumentationSection { heading: "Read counts", paragraphs: &[
                "A logical summary returns the True and False fields: the number of true and false elements along the operating dimension.",
                "A categorical summary returns Categories, a column cell array of every category name in dictionary order including unused categories, and Counts, the per-category counts concatenated along the operating dimension. For a column vector, Counts is a column with one row per category. NumMissing counts undefined elements and appears in the defaults even when zero; Statistics='counts' omits it. Use a positive scalar operating dimension for categorical arrays. Ordinal Min, Median and Max use the canonical median and rounding owners and select the higher category at a half-category midpoint.",
                "An enumeration summary returns Members, a column of the class's enumeration members in declaration order, and Counts, the number of elements equal to each member. The display lists each member with its count.",
            ] },
            BuiltinDocumentationSection { heading: "Summarize text and dates", paragraphs: &[
                "NumMissing for character arrays and cell arrays of character vectors counts the elements that ismissing reports. Any cell array other than a cell array of character vectors is rejected.",
                "A datetime summary adds a TimeZone field after Type; it is empty for an unzoned datetime. Min, Median, Max, Mean, Q1, Q3 and Mode are datetimes with the input's Format or time zone. Std and Range are durations in hh:mm:ss format.",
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
            BuiltinDocumentationSection { heading: "Summarize tall tables", paragraphs: &[
                "For a tall table or tall timetable, `summary(tt)` evaluates the tall data and summarizes it like the in-memory table, without the median and standard deviation. Detail, Statistics, DataVariables and a dimension are not supported for tall data. Tall arrays that are not tables are rejected.",
            ] },
            BuiltinDocumentationSection { heading: "Check supported data and execution paths", paragraphs: &[
                "Summary runs in sessions with an unrestricted workspace. A session with a finite memory limit refuses the call before option planning. Remaining timetable axes need canonical calendar and regularity evidence. Enumerations with a numeric superclass report member counts only.",
                "The field names NumUnique and NNZ, the logical True and False fields, the categorical Categories and Counts fields and the function-handle field names follow the documented display labels. The R2026a reference documents the enumeration Members and Counts fields; the other names have no executable reference result.",
            ] },
        ],
        examples: &[
            BuiltinExample { id: "missing-column-summary", title: "Summarize measurements by column", program: "A = [1 2; 3 4; NaN 6];\ns = summary(A);\ns.Mean\ns.NumMissing", display_output: None, compatibility: BuiltinExampleCompatibility::Matlab, harness: BuiltinExampleHarness::Portable, fixture: BuiltinExampleFixture::None, requirements: BuiltinExampleRequirements::NONE, verification: BuiltinExampleVerification::Assertions { source: "assert(isequal(s.Mean,[2 4])); assert(isequal(s.NumMissing,[1 0]));" } },
            BuiltinExample { id: "additional-statistics", title: "Add variance and sum", program: "A = [1 2; 3 4; 5 6];\ns = summary(A, Statistics={'default','var','sum'});\ns.Var\ns.Sum", display_output: None, compatibility: BuiltinExampleCompatibility::Matlab, harness: BuiltinExampleHarness::Portable, fixture: BuiltinExampleFixture::None, requirements: BuiltinExampleRequirements::NONE, verification: BuiltinExampleVerification::Assertions { source: "assert(isequal(s.Var,[4 4])); assert(isequal(s.Sum,[9 12]));" } },
            BuiltinExample { id: "selected-table-summary", title: "Summarize selected measurements", program: "BP = [120 80; 130 90];\nTemp = single([36; 38]);\nPatient = [\"Ada\"; \"Lin\"];\nT = table(BP, Temp, Patient, 'VariableNames', {'BP','Temp','Patient'});\ns = summary(T, DataVariables={'BP','Temp'});\ns.BP.Mean", display_output: None, compatibility: BuiltinExampleCompatibility::Matlab, harness: BuiltinExampleHarness::Portable, fixture: BuiltinExampleFixture::None, requirements: BuiltinExampleRequirements::NONE, verification: BuiltinExampleVerification::Assertions { source: "assert(isequal(s.BP.Mean,[125 85])); assert(strcmp(s.Temp.Type,'single'));" } },
            BuiltinExample { id: "categorical-groups", title: "Display categories in their declared order", program: "C = categorical([\"red\"; \"green\"; \"red\"], [\"green\" \"red\" \"unused\"]);\nsummary(C)\ns = summary(C, Statistics='nummissing');\ns.NumMissing", display_output: None, compatibility: BuiltinExampleCompatibility::Matlab, harness: BuiltinExampleHarness::Portable, fixture: BuiltinExampleFixture::None, requirements: BuiltinExampleRequirements::NONE, verification: BuiltinExampleVerification::Assertions { source: "assert(isequal(s.NumMissing,0));" } },
        ],
        links: &[
            BuiltinDocumentationLink { label: "MathWorks R2026a summary reference", target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/releases/R2026a/matlab/ref/double.summary.html") },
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
