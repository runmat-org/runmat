//! Local and authenticated remote batch lifecycle. Required MATLAB forms remain incomplete.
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
        description: "Processes or local, or an explicit remote cluster name in the authenticated project; omission selects Processes.",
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
        "Submission captures the selected executable, callable, arguments, environment and source authority through the same admission path as parfeval. Local jobs use the native process supervisor independently of the interactive pool. parcluster does not create a pool or start a job. Each selector and result handle belongs to its issuing execution session.",
    ] },
    BuiltinDocumentationSection { heading: "Submit to a remote cluster", paragraphs: &[
        "In the native CLI, run from a resolved frozen project, sign in and select the remote project using the ordinary CLI configuration, then use `c = parcluster('engineering')` with the cluster's name. Submit `j = batch(c,@myFunction,N,{arguments})`, call `wait(j)` and read `data = fetchOutputs(j)`. `j.RunID` is the Server run ID. This explicit remote form currently supports CPU-only selected callable graphs on the default queue with one driver allocation and no additional pool workers.",
        "Remote selection retains the authenticated Server, project and resolved cluster identity. Submission shares the CLI's signed endpoint admission, optional RUNMAT_TRUST_IDENTITY pin, encryption, run-key storage, cancellation and validated result download. It does not create another scheduler. The selected callable's exact executable/capture graph is transferred; typed results and failures are reconstructed only under its issuing source receipt.",
        "The host captures project-only runtime policy from the explicit frozen manifest document at project installation and binds its canonical digest to that program revision. A missing policy, changed policy for the same revision, language-policy mismatch or incompatible foreign authority is rejected. Merged user settings and worker filesystem configuration do not substitute for that policy. Saved-run result access retains the ordinary CLI checks against the active Server and project. If you change either, restore the issuing selection before fetching.",
        "Remote State reads await the actual scheduler. wait blocks without blocking the async executor; cancel sends the normal authenticated run cancellation. Interrupting a remote wait stops that client wait and leaves the run's scheduler disposition unchanged. A later wait/fetch in the issuing session can retry a transport read. Results and console output are validated before publication, and repeated fetches reuse the retained completion.",
    ] },
    BuiltinDocumentationSection { heading: "Current limits", paragraphs: &[
        "The adapter supports scalar function-handle jobs with positional inputs supplied in a cell array. Script and expression jobs, function-name text, name-value options, batch pools, attachment staging, scheduler callbacks, job discovery/deletion, saved MATLAB profiles, cluster class hierarchy/methods and property mutation remain unsupported. Unknown options are rejected before submission. wait supports only one scalar job without state, timeout or output options.",
        "The native CLI supplies the current remote transport. Browser and other embeddings must explicitly install their own equivalent host transport and project policy; an absent service reports a capability error. Accelerator graphs, externalized result objects and nested remote batch submission from a remote driver remain unsupported. This API does not enroll nodes: existing nodes join through `runmat cluster join`, and the same Server scheduler selects their allocations for both batch and `runmat ... --cluster`.",
        "Local jobs request native worker CPU, memory, scratch and message limits, a 24-hour wall-time limit and 24-hour result retention. Remote jobs use the ordinary CLI admission budgets and artifact retention, including its one-hour maximum run duration. The selected scheduler owns admission. Handles retain issuing-session result authority; reconnecting a MATLAB job object by run ID from another session and loading MATLAB job storage remain unsupported.",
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
    job_documentation!(
        "batch",
        "Submit a function as a durable local or selected remote job."
    ),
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
        "Select the current session's local supervisor or an authenticated remote cluster."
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
