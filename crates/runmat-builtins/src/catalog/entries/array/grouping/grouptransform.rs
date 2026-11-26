use crate::*;
use runmat_types::{
    CallInference, CallRequest, DynamicReason, ExecutionStackRequirement, ValueFact,
};

const DATA: BuiltinParamDescriptor =
    param("A", "Array, table, or timetable with rows to transform.");
const GROUPING: BuiltinParamDescriptor =
    param("groupvars", "Grouping vectors or table variable selector.");
const METHOD: BuiltinParamDescriptor = param("method", "Transformation name or function handle.");
const BINS: BuiltinParamDescriptor = param(
    "groupbins",
    "Binning scheme: none, calendar names and periods, numeric edges, a positive bin count, or a cell array of supported schemes.",
);
const OPTIONS: BuiltinParamDescriptor = BuiltinParamDescriptor {
    arity: BuiltinParamArity::Variadic,
    ..param("options", "Data-variable selector and name-value options.")
};
const RESULT: BuiltinParamDescriptor = param("B", "Transformed data in source row order.");
const LABELS: BuiltinParamDescriptor = param("BG", "Grouping values aligned to array output rows.");

const fn param(name: &'static str, description: &'static str) -> BuiltinParamDescriptor {
    BuiltinParamDescriptor {
        name,
        description,
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
    }
}

const ERROR: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.GROUPTRANSFORM.INVALID_INPUT",
    identifier: Some("RunMat:grouptransform:InvalidInput"),
    when: "Group controls or returned group dimensions are inconsistent.",
    message: "grouptransform: invalid input",
};

pub const GROUPTRANSFORM_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "B = grouptransform(A, groupvars, method)",
            inputs: &[DATA, GROUPING, METHOD, OPTIONS],
            outputs: &[RESULT],
        },
        BuiltinSignatureDescriptor {
            label: "[B, BG] = grouptransform(A, groupvars, method)",
            inputs: &[DATA, GROUPING, METHOD, OPTIONS],
            outputs: &[RESULT, LABELS],
        },
        BuiltinSignatureDescriptor {
            label: "[B, BG] = grouptransform(A, groupvars, groupbins, method)",
            inputs: &[DATA, GROUPING, BINS, METHOD, OPTIONS],
            outputs: &[RESULT, LABELS],
        },
        BuiltinSignatureDescriptor {
            label: "T2 = grouptransform(T, groupvars, method, datavars)",
            inputs: &[DATA, GROUPING, METHOD, OPTIONS],
            outputs: &[RESULT],
        },
        BuiltinSignatureDescriptor {
            label: "T2 = grouptransform(T, groupvars, groupbins, method)",
            inputs: &[DATA, GROUPING, BINS, METHOD, OPTIONS],
            outputs: &[RESULT],
        },
    ],
    output_mode: BuiltinOutputMode::ByRequestedOutputCount,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[ERROR],
};

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    crate::catalog::inference::finish_fixed_outputs(
        entry,
        request,
        vec![
            ValueFact::unknown(DynamicReason::RuntimeValue),
            ValueFact::unknown(DynamicReason::RuntimeValue),
        ],
        Vec::new(),
    )
}

pub const GROUPTRANSFORM_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity {
        name: "grouptransform",
    },
    descriptor: &GROUPTRANSFORM_DESCRIPTOR,
    documentation: DOCUMENTATION,
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Incomplete,
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(
            infer as fn(&CallRequest, &BuiltinCatalogEntry) -> CallInference,
        )),
        ..super::SPLITAPPLY_CATALOG_ENTRY.contract
    },
    link: BuiltinLinkContract {
        execution_stack: ExecutionStackRequirement::Any,
        ..super::SPLITAPPLY_CATALOG_ENTRY.link
    },
    extensions: &[],
    integer_capabilities: &[],
    ..super::SPLITAPPLY_CATALOG_ENTRY
};

const DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog, title: Some("grouptransform"), slug: Some("grouptransform"),
    summary: "Transform observations separately within each group.",
    description: "Use `grouptransform(A,groupvars,method)` to transform each group, then put the results back in source row order. For a table or timetable, pass its grouping variables and optionally select which other variables to transform.",
    keywords: &["grouptransform", "grouping", "table", "normalize", "fillmissing"],
    related: &["findgroups", "splitapply", "groupcounts", "normalize", "fillmissing"],
    sections: &[
        BuiltinDocumentationSection { heading: "Choose a transformation", paragraphs: &[
            "Use `zscore`, `norm`, `meancenter`, `rescale`, `meanfill`, or `linearfill`. A function handle receives one group of observations and returns one array. Return a single row to repeat it across the group, or return one row per observation.",
        ] },
        BuiltinDocumentationSection { heading: "Keep the original data", paragraphs: &[
            "Set `ReplaceValues=false` to append transformed columns or variables. For array input, request `[B,BG]` to get the grouping values in source row order. Supply one grouping value per data row in each grouping column. If you supply a matrix of several grouping columns, `BG` is a cell array with one column vector per cell, even when the input has only one row.",
        ] },
        BuiltinDocumentationSection { heading: "Bin grouping values", paragraphs: &[
            "Group datetime values by full day or month name with `dayname` or `monthname`. Zoned values use their local names. For a table variable named `Date`, `dayname` appends a categorical variable named `dayname_Date` and keeps `Date` unchanged.",
            "Use `day`, `week`, `month`, `quarter`, `year`, `decade`, or `century` to group datetimes by civil dates in their own time zone. If a clock skips midnight, the calendar day begins at the time change. A week starts on Sunday and its label shows the Sunday and Saturday dates. Decade and century labels show the interval, such as `[2010, 2020)`.",
            "Use `second`, `minute`, or `hour` to group datetimes by clock periods. For a named zone, the full range from the first bin's opening boundary to the last bin's closing boundary must have one offset, no time-zone transition, and two unambiguous outer boundaries. Pass explicit datetime edges to group across a change of offset or a repeated or skipped local time.",
            "For tables, grouping adds a column named for the scheme and the original variable, such as `quarter_Date`. Set `IncludedEdge='right'` to assign an observation on an interior boundary to the preceding period.",
            "Group elapsed duration values by `second`, `minute`, `hour`, `day`, or `year`. These bins have fixed widths: a duration day is 24 hours and a duration year is 365.2425 days. The labels show the elapsed interval in the chosen unit.",
            "Use `secondofminute`, `minuteofhour`, `hourofday`, `dayofweek`, `dayofmonth`, `dayofyear`, `weekofmonth`, `weekofyear`, `monthofyear`, or `quarterofyear` to group dates by a recurring calendar field. For example, `monthofyear` puts every January in bin 1, regardless of year. These fields use the time zone of the grouping values, so repeated clock hours share a `hourofday` bin. Sunday is day 1. The first week starts on the first day of the month or year, and subsequent weeks start on Sunday.",
            "Use one binning scheme for all grouping variables, give each variable its own scheme in a cell array, or use several schemes on one variable. Use `none` to keep a variable's original values as group keys. For numeric groups, pass strictly increasing bin edges or a positive bin count for equally wide bins. If you bin a numeric table variable named `Age`, the output keeps `Age` and adds an ordinal categorical variable named `disc_Age`. Set `IncludedEdge` to `left` (default) or `right` to choose which side of each interior edge owns values on that edge.",
            "Pass a scalar `duration` as a bin width for unzoned datetime or duration grouping values. A `calendarDuration` width, and a duration width on zoned datetimes, return an error; use explicit datetime edges for those. The first bin starts at the smallest grouping value, and bins of that width continue until one reaches the largest value. The output names the bin variable `disc_` followed by the grouping variable name. For duration grouping values, a vector of strictly increasing duration edges defines your own intervals.",
            "Pass a vector of strictly increasing datetime edges to define your own intervals. Use zoned values and zoned edges together, or leave both unzoned. Zoned binning compares points in time even when the values and edges use different display zones. Empty intervals remain in the ordinal category list, and both outer endpoints belong to a bin.",
        ] },
        BuiltinDocumentationSection { heading: "Execution limits", paragraphs: &[
            "Group planning requires an unrestricted host workspace. Rows whose grouping value is missing (NaN, NaT, <undefined> or <missing>) or lies outside every bin form one group and are transformed together, as `groupsummary` and `groupcounts` treat missing groups by default. The MathWorks page does not state this case.",
        ] },
    ],
    examples: &[BuiltinExample {
        id: "center-within-group", title: "Center two interleaved groups",
        program: "A = [3; 10; 7; 14];\ngroup = [1; 2; 1; 2];\nB = grouptransform(A, group, 'meancenter');",
        display_output: None, compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::Portable, fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions { source: "assert(isequal(B, [-2;-2;2;2]));" },
    }],
    example_exemption: None, faqs: &[], links: &[], media: &[],
    evidence: BuiltinDocumentationEvidence {
        implementation: &[BuiltinDocumentationLink { label: "Grouped transformation implementation", target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/array/grouping/grouptransform.rs") }],
        verification: &[BuiltinEvidenceReference { kind: BuiltinEvidenceKind::UnitTest, label: "Grouped row order, bins and callback broadcast", location: "crates/runmat-runtime/src/builtins/array/grouping/grouptransform/tests.rs" }],
        notes: &[],
    },
    introduced: None, status: Some(BuiltinDocumentationStatus::Partial),
};
