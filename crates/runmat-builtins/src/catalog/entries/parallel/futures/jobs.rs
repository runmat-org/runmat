//! Initial local batch lifecycle. Required MATLAB extensions remain incomplete.
use super::*;
use crate::*;
use runmat_types::{
    CallInference, CallRequest, DynamicReason, ExecutionFact, ValueFact, ValueKindFact,
    ValueSequenceFact,
};

fn infer_job(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    crate::catalog::inference::finish_fixed(
        entry,
        request,
        ValueFact::scalar(ValueKindFact::Execution(ExecutionFact::Job {
            output: ValueSequenceFact::dynamic(),
        })),
        vec![],
    )
}
fn infer_dynamic(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    crate::catalog::inference::finish_fixed(
        entry,
        request,
        ValueFact::unknown(DynamicReason::RuntimeValue),
        vec![],
    )
}
fn infer_wait(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    crate::catalog::inference::finish_fixed_outputs(entry, request, vec![], vec![])
}

const INPUTS: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    name: "arguments",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Variadic,
    default: None,
    description: "Arguments for the documented local-job calling form.",
}];
const OUTPUTS: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    name: "value",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Cluster selector or durable job handle.",
}];
const ERRORS: &[BuiltinErrorDescriptor] = &[
    BuiltinErrorDescriptor {
        code: "RM.CLUSTER.UNAVAILABLE",
        identifier: Some("RunMat:parallel:DurableJobsUnavailable"),
        when: "The current host has no durable local-job service.",
        message: "local durable-job supervisor unavailable",
    },
    BuiltinErrorDescriptor {
        code: "RM.BATCH.UNSUPPORTED_SIGNATURE",
        identifier: Some("RunMat:batch:UnsupportedSignature"),
        when: "A script, expression, or name-value batch form is requested.",
        message: "batch supports a function handle, output count and argument cell array",
    },
];
const BATCH_SIGNATURES: &[BuiltinSignatureDescriptor] = &[
    BuiltinSignatureDescriptor {
        label: "job = batch(function, N, {arguments...})",
        inputs: INPUTS,
        outputs: OUTPUTS,
    },
    BuiltinSignatureDescriptor {
        label: "job = batch(cluster, function, N, {arguments...})",
        inputs: INPUTS,
        outputs: OUTPUTS,
    },
];
const CLUSTER_SIGNATURES: &[BuiltinSignatureDescriptor] = &[BuiltinSignatureDescriptor {
    label: "cluster = parcluster(profile)",
    inputs: &[BuiltinParamDescriptor {
        name: "profile",
        ty: BuiltinParamType::StringScalar,
        arity: BuiltinParamArity::Optional,
        default: Some("'Processes'"),
        description: "Processes or local; omission selects Processes.",
    }],
    outputs: OUTPUTS,
}];
const WAIT_SIGNATURES: &[BuiltinSignatureDescriptor] = &[BuiltinSignatureDescriptor {
    label: "wait(job)",
    inputs: &[BuiltinParamDescriptor {
        name: "job",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "Scalar durable batch job to wait for.",
    }],
    outputs: &[],
}];
macro_rules! job_descriptor {
    ($name:ident, $signatures:ident) => {
        const $name: BuiltinDescriptor = BuiltinDescriptor {
            signatures: $signatures,
            output_mode: BuiltinOutputMode::Fixed,
            completion_policy: BuiltinCompletionPolicy::Public,
            errors: ERRORS,
        };
    };
}
job_descriptor!(BATCH_DESCRIPTOR, BATCH_SIGNATURES);
job_descriptor!(CLUSTER_DESCRIPTOR, CLUSTER_SIGNATURES);
job_descriptor!(WAIT_DESCRIPTOR, WAIT_SIGNATURES);

const SECTIONS: &[BuiltinDocumentationSection] = &[
    BuiltinDocumentationSection { heading: "Run a function in a local job", paragraphs: &[
        "Create a selector with `c = parcluster()` or `parcluster('Processes')`, submit `j = batch(c,@myFunction,N,{arguments})`, call `wait(j)`, then retrieve `data = fetchOutputs(j)`. The result is a 1-by-N cell array. `cancel(j)` requests cancellation through the existing supervisor. `j.State` queries that supervisor. Completed tasks, including tasks with runtime errors and cancelled tasks, expose the job state `finished`; scheduler failures expose `failed`. Fetching outputs preserves the original worker error or cancellation.",
        "Submission captures the selected executable, callable, arguments, environment and source authority through the same admission path as parfeval. Jobs run through the native local-process supervisor independently of the interactive pool. parcluster does not create a pool or start a job. The selector belongs to its issuing execution session.",
    ] },
    BuiltinDocumentationSection { heading: "Current limits", paragraphs: &[
        "This initial adapter supports scalar function-handle jobs with positional inputs supplied in a cell array. Script and expression jobs, name-value options, batch pools, attachment staging, scheduler callbacks, job discovery/deletion and saved MATLAB profiles remain unsupported. Unknown options and profiles raise errors before submission. wait currently supports only one scalar job without state or timeout options.",
        "The adapter uses the local supervisor. It does not submit remote runs through `runmat ... --cluster` or provision workers through `runmat cluster join`. Remote authentication, placement, source capture and result integration remain required work. Browser and other hosts without durable-job service report a capability error.",
        "Jobs request the native configuration's worker CPU, memory, scratch and message limits, a 24-hour wall-time limit and 24-hour result retention. The supervisor owns admission. A job handle retains issuing-session result authority; reconnecting by job ID from another session and loading MATLAB job storage are not supported.",
    ] },
];
const EXAMPLES: &[BuiltinExample] = &[BuiltinExample {
    id: "local-function-job",
    title: "Submit a function to the local supervisor",
    program: "c = parcluster();\nj = batch(c,@plus,1,{2,3});\nwait(j);\ndata = fetchOutputs(j);",
    display_output: None,
    compatibility: BuiltinExampleCompatibility::Matlab,
    harness: BuiltinExampleHarness::Native,
    fixture: BuiltinExampleFixture::None,
    requirements: BuiltinExampleRequirements::NONE,
    verification: BuiltinExampleVerification::Assertions {
        source: "assert(iscell(data)); assert(isequal(size(data),[1 1])); assert(data{1} == 5);",
    },
}];
macro_rules! job_documentation {
    ($name:literal, $summary:literal) => { BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog, title: Some($name), slug: Some($name),
        summary: $summary, description: $summary, keywords: &["parallel", "cluster", "batch", "job"],
        related: &["batch", "parcluster", "wait", "fetchOutputs", "cancel"], sections: SECTIONS,
        examples: EXAMPLES, example_exemption: None, faqs: &[], links: &[], media: &[],
        evidence: BuiltinDocumentationEvidence {
            implementation: &[BuiltinDocumentationLink { label: "Local batch adapter", target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/parallel/cluster.rs") }],
            verification: &[BuiltinEvidenceReference { kind: BuiltinEvidenceKind::IntegrationTest, label: "Batch job lifecycle regressions", location: "crates/runmat-cli/tests/parallel_execution.rs" }],
            notes: &["Initial local-only implementation; qualification pending."],
        }, introduced: Some("0.7.3"), status: Some(BuiltinDocumentationStatus::Partial),
    } };
}
parallel_entry!(
    BATCH_CATALOG_ENTRY,
    "batch",
    BuiltinInferenceRule::Identity(crate::IdentityInferenceRule::new(infer_job)),
    job_documentation!("batch", "Submit a function as a durable local-process job."),
    BATCH_DESCRIPTOR,
    BuiltinContractMaturity::Incomplete,
    BuiltinAsyncBehavior::MaySuspend,
    BuiltinPurity::Impure,
    &SCHEDULE_EFFECTS,
    BuiltinSemanticKind::ExecutorIntrinsic(crate::BuiltinExecutorIntrinsic::Parallel(
        crate::ParallelExecutorIntrinsic::SubmitBatch
    ))
);
parallel_entry!(
    PARCLUSTER_CATALOG_ENTRY,
    "parcluster",
    BuiltinInferenceRule::Identity(crate::IdentityInferenceRule::new(infer_dynamic)),
    job_documentation!(
        "parcluster",
        "Select the current session's local-process job supervisor."
    ),
    CLUSTER_DESCRIPTOR,
    BuiltinContractMaturity::Incomplete,
    BuiltinAsyncBehavior::MaySuspend,
    BuiltinPurity::Impure,
    &CURRENT_EFFECTS
);
parallel_entry!(
    WAIT_CATALOG_ENTRY,
    "wait",
    BuiltinInferenceRule::Identity(crate::IdentityInferenceRule::new(infer_wait)),
    job_documentation!(
        "wait",
        "Wait for a scalar batch job to reach a terminal state."
    ),
    WAIT_DESCRIPTOR,
    BuiltinContractMaturity::Incomplete,
    BuiltinAsyncBehavior::MaySuspend,
    BuiltinPurity::Impure,
    &FETCH_EFFECTS
);
