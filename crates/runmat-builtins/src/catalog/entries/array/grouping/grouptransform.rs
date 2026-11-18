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
    "Bin edges or number of numeric bins for array input.",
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
            label: "[B, BG] = grouptransform(A, groupvars, groupbins, method)",
            inputs: &[DATA, GROUPING, BINS, METHOD, OPTIONS],
            outputs: &[RESULT, LABELS],
        },
        BuiltinSignatureDescriptor {
            label: "T2 = grouptransform(T, groupvars, method, datavars)",
            inputs: &[DATA, GROUPING, METHOD, OPTIONS],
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
            "Set `ReplaceValues=false` to append the transformed columns or variables. A second output for array input gives the grouping values alongside the result. Array input can bin a single numeric grouping vector, with `IncludedEdge` choosing which edge is included.",
        ] },
        BuiltinDocumentationSection { heading: "Execution limits", paragraphs: &[
            "Group planning requires an unrestricted host workspace. Table bins and missing grouping keys are not supported yet. If an array bin specification leaves a row outside every bin, the call returns an error.",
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
