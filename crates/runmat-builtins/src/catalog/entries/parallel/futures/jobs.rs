//! Local and authenticated remote batch lifecycle. Required MATLAB forms remain incomplete.
use super::*;
use crate::*;
use runmat_types::{
    CallInference, CallRequest, DynamicReason, EffectKind, ExecutionFact, ValueFact, ValueKindFact,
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
    let diagnostics = if !(1..=3).contains(&request.arguments.len()) {
        vec![crate::catalog::inference::argument_error(
            "RM.WAIT.ARITY",
            "wait accepts job, optional state and optional timeout",
            0,
        )]
    } else {
        vec![]
    };
    let outputs = if request.arguments.len() == 3 {
        vec![ValueFact::scalar(ValueKindFact::Logical)]
    } else {
        vec![]
    };
    crate::catalog::inference::finish_fixed_outputs(entry, request, outputs, diagnostics)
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
        when: "A script, expression, unsupported option, repeated Profile, or explicit cluster combined with Profile is requested.",
        message: "batch supports function jobs and one Profile option without an explicit cluster",
    },
    BuiltinErrorDescriptor {
        code: "RM.BATCH.PROFILE",
        identifier: Some("RunMat:batch:InvalidProfile"),
        when: "Profile is empty, missing, non-scalar, non-text, contains NUL or malformed UTF-16.",
        message: "batch Profile must be nonempty scalar text",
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
    BuiltinSignatureDescriptor {
        label: "job = batch(function, N, {arguments...}, 'Profile', profile)",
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
const WAIT_JOB: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "job",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Scalar durable batch job to wait for.",
};
const WAIT_STATE: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "state", ty: BuiltinParamType::StringScalar, arity: BuiltinParamArity::Required, default: None,
    description: "queued, running or finished. Historical queued/running states require the issuing scheduler's exact retained journal.",
};
const WAIT_TIMEOUT: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "timeout", ty: BuiltinParamType::NumericScalar, arity: BuiltinParamArity::Required, default: None,
    description: "Nonnegative finite scalar integer seconds within the host clock range. Zero checks without waiting.",
};
const WAIT_RESULT: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    name: "tf", ty: BuiltinParamType::LogicalArray, arity: BuiltinParamArity::Optional, default: None,
    description: "Logical scalar: true when finished is observed, false when the client wait expires. A scheduler failure raises an error.",
}];
const WAIT_SIGNATURES: &[BuiltinSignatureDescriptor] = &[
    BuiltinSignatureDescriptor {
        label: "wait(job)",
        inputs: &[WAIT_JOB],
        outputs: &[],
    },
    BuiltinSignatureDescriptor {
        label: "wait(job,state)",
        inputs: &[WAIT_JOB, WAIT_STATE],
        outputs: &[],
    },
    BuiltinSignatureDescriptor {
        label: "tf = wait(job,state,timeout)",
        inputs: &[WAIT_JOB, WAIT_STATE, WAIT_TIMEOUT],
        outputs: WAIT_RESULT,
    },
];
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
const WAIT_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: WAIT_SIGNATURES,
    output_mode: BuiltinOutputMode::ByRequestedOutputCount,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[
        BuiltinErrorDescriptor { code: "RM.WAIT.INPUT", identifier: Some("RunMat:wait:InvalidJob"), when: "The job is not a scalar durable job handle.", message: "wait accepts one scalar batch job" },
        BuiltinErrorDescriptor { code: "RM.WAIT.STATE", identifier: Some("RunMat:wait:InvalidState"), when: "State is not scalar text naming queued, running or finished.", message: "invalid job wait state" },
        BuiltinErrorDescriptor { code: "RM.WAIT.HISTORY", identifier: Some("RunMat:wait:UnsupportedState"), when: "A queued/running wait requires state history not carried by current snapshots.", message: "exact historical job state is unavailable" },
        BuiltinErrorDescriptor { code: "RM.WAIT.NOT_REACHED", identifier: Some("RunMat:wait:StateNotReached"), when: "An untimed or positive-timeout historical wait observes a terminal journal with no transition to the requested state.", message: "job became terminal without the requested state" },
        BuiltinErrorDescriptor { code: "RM.WAIT.TIMEOUT", identifier: Some("RunMat:wait:InvalidTimeout"), when: "Timeout is not nonnegative finite scalar integer seconds or exceeds the host clock range.", message: "invalid job wait timeout" },
        BuiltinErrorDescriptor { code: "RM.WAIT.FAILED", identifier: Some("RunMat:wait:JobFailed"), when: "An explicit finished-state wait observes a scheduler failure rather than completed tasks.", message: "scheduler reported a failed job" },
        BuiltinErrorDescriptor { code: "RM.WAIT.OUTPUT", identifier: Some("RunMat:wait:TooManyOutputs"), when: "Output is requested without a timeout, or more than one output is requested.", message: "only the timed wait form returns one logical output" },
        BuiltinErrorDescriptor { code: "RM.WAIT.OPTIONS", identifier: Some("RunMat:wait:UnsupportedOptions"), when: "More than a state and timeout are supplied.", message: "wait accepts a job, optional state and optional timeout" },
    ],
};

const SECTIONS: &[BuiltinDocumentationSection] = &[
    BuiltinDocumentationSection { heading: "Wait for a function job", paragraphs: &[
        "`wait(j)` returns after the scalar job is terminal, including scheduler failure. `wait(j,'finished')` waits for completed tasks; `tf = wait(j,'finished',timeout)` additionally returns false if the client wait expires. Timeout is nonnegative finite scalar integer seconds; zero checks the current state without waiting for completion. A finished task with a runtime error or a cancelled task still has job State finished. fetchOutputs retains the original error or cancellation. An explicit finished-state wait raises RunMat:wait:JobFailed for a scheduler-failed snapshot. If the issuing progress operation already returned a specific error before that failed snapshot, the wait preserves its identifier, message and source instead of replacing it with the generic status error.",
        "A zero timeout polls one admitted job inspection, returns its finished-state result if ready or false if that inspection remains pending, and releases the inspection future. It never starts a progress waiter and needs no clock or timer. Plain waits and explicit finished-state waits without a timeout use the existing inspection/progress owner, with admitted empty-result storage. These forms support managed finite callers when their issuing host provides the required admitted job services. State names are compared against existing scalar text backing without a temporary allocation.",
        "The current native local-job adapter still requires unrestricted workspace for inspection and progress: its bridge channels, command storage and supervisor protocol buffers are not covered by the waiter-future quote. It rejects a managed finite caller before entering that bridge. This adapter admission gap remains even for zero-timeout or untimed waits; an admitted in-process host can use the finite runtime control path without a platform timer.",
        "A positive timeout uses the session's selected monotonic timing service and the job's existing async inspection/progress owner. Its platform timer registration and control storage do not yet have a complete finite allocation owner, so positive timeouts require unrestricted host allocation. Timeout abandons only this client wait. It does not cancel the job, consume its outputs, manufacture a state transition or discard the issuing result authority. You can wait again or cancel explicitly. Transport, resource-admission and cancellation errors are propagated instead of being converted to false.",
        "Native local scheduler-backed jobs support queued and running states using the issuing durable scheduler's retained events. A prior queued or running transition returns immediately, even after completion or supervisor reopen. A terminal snapshot or an assigned attempt alone does not establish historical running. A zero timeout performs one admitted historical observation and returns whether the state was reached. Untimed and positive-timeout historical waits observe the original journal at the existing local bridge cadence; they do not wait for terminal output delivery or consume outputs. The original request, complete handle and issuing session are validated before exposing history.",
        "Providers without exact retained history, including current remote transports, reject queued/running waits with RunMat:wait:UnsupportedState. A nonzero/untimed observer of a terminal journal that never reached the requested state reports RunMat:wait:StateNotReached; pinned MATLAB failure-case comparison remains required. Old supervisors reject the additive historical-observation command without fabricating an answer; existing protocol operations and persisted journal formats are unchanged. Job arrays, Future/GPUDevice wait dispatch, positive finite-control timeouts, timeout fractions/infinity and full pinned failure/history behavior remain unqualified. The implementation remains incomplete.",
    ] },
    BuiltinDocumentationSection { heading: "Run a function in a local job", paragraphs: &[
        "Create a selector with `c = parcluster()` or `parcluster('Processes')`, submit `j = batch(c,@myFunction,N,{arguments})`, call `wait(j)`, then retrieve `data = fetchOutputs(j)`. The result is a 1-by-N cell array. `cancel(j)` requests cancellation through the existing supervisor. `j.State` queries that supervisor. Completed tasks, including tasks with runtime errors and cancelled tasks, expose the job state `finished`; scheduler failures expose `failed`. Fetching outputs preserves the original worker error or cancellation.",
        "Function arguments expand in MATLAB linear order, like C{:}. For example, `batch(@f,1,{1 2;3 4})` calls `f(1,3,2,4)`. Nested cells remain individual arguments; `batch(@f,1,{{7,9}})` passes one cell array to f.",
        "The function argument also accepts a character vector or nonmissing string scalar, for example `j = batch('plus',1,{2,3})` or `j = batch(c,\"size\",2,{[1 2 3]})`. Supply the function name without a file extension or @ prefix. The current caller resolves it to an existing exact selected function body or catalog builtin before submission; workers execute the captured target and do not look up that text on an ambient path. Unresolved names, expressions and malformed text are rejected before submitting work. Loading a previously unselected function from a path remains unsupported.",
        "Without an explicit cluster, a function job accepts one Profile name-value option, for example `batch(@plus,1,{2,3},'Profile','Processes')` or `batch(@plus,1,{2,3},Profile=\"local\")`. Selection uses the same session-owned authority as parcluster: local aliases use the durable local owner; a remote name uses the selected authenticated project transport. Validation and callable capture precede profile resolution and submission. The invocation remains rooted during suspended selection. Combining an explicit cluster with Profile, repeated Profile options and other name-value options are refused until their full precedence/lifecycle contracts are supported.",
        "Submission captures the selected executable, callable, arguments, environment and source authority through the same admission path as parfeval. Local jobs use the native process supervisor independently of the interactive pool. parcluster does not create a pool or start a job. Each selector and result handle belongs to its issuing execution session.",
    ] },
    BuiltinDocumentationSection { heading: "Submit to a remote cluster", paragraphs: &[
        "In the native CLI, run from a resolved frozen project, sign in and select the remote project using the ordinary CLI configuration, then use `c = parcluster('engineering')` with the cluster's name. Submit `j = batch(c,@myFunction,N,{arguments})`, call `wait(j)` and read `data = fetchOutputs(j)`. `j.RunID` is the Server run ID. This explicit remote form currently supports CPU-only selected callable graphs on the default queue with one driver allocation and no additional pool workers.",
        "Remote selection retains the authenticated Server, project and resolved cluster identity. Submission shares the CLI's signed endpoint admission, optional RUNMAT_TRUST_IDENTITY pin, encryption, run-key storage, cancellation and validated result download. It does not create another scheduler. The selected callable's exact executable/capture graph is transferred; typed results and failures are reconstructed only under its issuing source receipt.",
        "The host captures project-only runtime policy from the explicit frozen manifest document at project installation and binds its canonical digest to that program revision. A missing policy, changed policy for the same revision, language-policy mismatch or incompatible foreign authority is rejected. Merged user settings and worker filesystem configuration do not substitute for that policy. Saved-run result access retains the ordinary CLI checks against the active Server and project. If you change either, restore the issuing selection before fetching.",
        "Remote State reads await the actual scheduler. wait blocks without blocking the async executor; cancel sends the normal authenticated run cancellation. Interrupting a remote wait stops that client wait and leaves the run's scheduler disposition unchanged. A later wait/fetch in the issuing session can retry a transport read. Results and console output are validated before publication, and repeated fetches reuse the retained completion.",
    ] },
    BuiltinDocumentationSection { heading: "Current limits", paragraphs: &[
        "Scalar function jobs retain their argument-cell and Profile forms. An explicitly selected native V15/process service also admits batch(script), batch(localCluster,script), and a local/Processes Profile option without an explicit cluster. Default inputs require a publishing caller. Workspace accepts a scalar Struct whose fields replace caller variables, with one optional Profile in either order; repeated options reject. An isolated caller can submit explicit inputs only with its actual live workspace and current selected source generation. Core roots and traverses the input graph before asynchronous file selection; graph fields and compiler names share one ordered projection. A worker never reopens the caller or argument. Top-level typed Job and Task variables are omitted in both input forms. Nested handles and unrelated serialization errors are not suppressed. Named results use load(job) or S = load(job) after wait(job), with optional exact names and original session authority. Default services, expressions and wildcard/regular-expression job load remain unsupported. Other batch options, pools, attachment staging, scheduler callbacks, job discovery/deletion, saved MATLAB profiles and cluster property mutation remain pending. Unknown options reject before submission. Historical waits require the local retained scheduler journal. The language Script path requires native qualification.",
        "The native CLI supplies the current remote transport. Browser and other embeddings must explicitly install their own equivalent host transport and project policy; an absent service reports a capability error. Accelerator graphs, externalized result objects and nested remote batch submission from a remote driver remain unsupported. This API does not enroll nodes: existing nodes join through `runmat cluster join`, and the same Server scheduler selects their allocations for both batch and `runmat ... --cluster`.",
        "Local jobs request native worker CPU, memory, scratch and message limits, a 24-hour wall-time limit and 24-hour result retention. Remote jobs use the ordinary CLI admission budgets and artifact retention, including its one-hour maximum run duration. The selected scheduler owns admission. Handles retain issuing-session result authority; reconnecting a MATLAB job object by run ID from another session and loading MATLAB job storage remain unsupported.",
    ] },
];
const EXAMPLES: &[BuiltinExample] = &[BuiltinExample {
    id: "local-function-job",
    title: "Submit a function to the local supervisor",
    program: "c = parcluster();\nj = batch(c,'plus',1,{2,3});\nwait(j);\nfinished = wait(j,'finished',0);\ndata = fetchOutputs(j);",
    display_output: None,
    compatibility: BuiltinExampleCompatibility::Matlab,
    harness: BuiltinExampleHarness::Native,
    fixture: BuiltinExampleFixture::None,
    requirements: BuiltinExampleRequirements::NONE,
    verification: BuiltinExampleVerification::Assertions {
        source: "assert(islogical(finished) && finished); assert(iscell(data)); assert(isequal(size(data),[1 1])); assert(data{1} == 5);",
    },
}];
macro_rules! job_documentation {
    ($name:literal, $summary:literal) => { BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog, title: Some($name), slug: Some($name),
        summary: $summary, description: $summary, keywords: &["parallel", "cluster", "batch", "job"],
        related: &["batch", "parcluster", "wait", "fetchOutputs", "cancel"], sections: SECTIONS,
        examples: EXAMPLES, example_exemption: None, faqs: &[], links: &[BuiltinDocumentationLink { label: "MATLAB R2026a job wait", target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/releases/R2026a/parallel-computing/parallel.job.wait.html") }], media: &[],
        evidence: BuiltinDocumentationEvidence {
            implementation: &[BuiltinDocumentationLink { label: "Local batch adapter", target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/parallel/cluster.rs") }],
            verification: &[BuiltinEvidenceReference { kind: BuiltinEvidenceKind::IntegrationTest, label: "Batch job lifecycle regressions", location: "crates/runmat-cli/tests/parallel_execution.rs" }],
            notes: &["Selected job checkpoint; the full batch API and qualification remain incomplete."],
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
    &[
        EffectKind::EnvironmentRead,
        EffectKind::Network,
        EffectKind::MaySuspend,
        EffectKind::MayThrow,
    ]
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
    &[
        EffectKind::Clock,
        EffectKind::MaySuspend,
        EffectKind::MayThrow
    ]
);

#[cfg(test)]
mod tests {
    use super::*;
    use runmat_types::{LiteralContext, OutputSelection, RequestedOutputCount};
    fn request(inputs: usize, outputs: usize) -> CallRequest {
        CallRequest {
            arguments: vec![ValueFact::unknown(DynamicReason::RuntimeValue); inputs],
            literals: LiteralContext::default(),
            outputs: OutputSelection::new(RequestedOutputCount::Exactly(outputs)),
        }
    }
    #[test]
    fn job_wait_output_depends_on_timeout_form_and_declares_clock_effect() {
        for inputs in [1, 2] {
            assert!(infer_wait(&request(inputs, 0), &WAIT_CATALOG_ENTRY)
                .diagnostics
                .is_empty());
            assert!(!infer_wait(&request(inputs, 1), &WAIT_CATALOG_ENTRY)
                .diagnostics
                .is_empty());
        }
        let timed = infer_wait(&request(3, 1), &WAIT_CATALOG_ENTRY);
        assert!(timed.diagnostics.is_empty());
        assert_eq!(timed.outputs[0].kind, ValueKindFact::Logical);
        assert!(timed.effects.0.contains(&EffectKind::Clock));
        assert!(!infer_wait(&request(3, 2), &WAIT_CATALOG_ENTRY)
            .diagnostics
            .is_empty());
        assert!(!infer_wait(&request(4, 0), &WAIT_CATALOG_ENTRY)
            .diagnostics
            .is_empty());
        assert_eq!(
            WAIT_CATALOG_ENTRY.contract.maturity,
            BuiltinContractMaturity::Incomplete
        );
    }
}
