//! Independent jobs: `createJob`, `createTask`, `submit` and the `State`
//! member of `parallel.job.CJSIndependentJob` (MATLAB R2026a).
use super::*;
use crate::*;
use runmat_types::{CallInference, CallRequest, DynamicReason, EffectKind, ValueFact};

fn infer_dynamic(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    crate::catalog::inference::finish_positional(
        entry,
        request,
        ValueFact::unknown(DynamicReason::RuntimeValue),
    )
}

const fn param(name: &'static str, description: &'static str) -> BuiltinParamDescriptor {
    BuiltinParamDescriptor {
        name,
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description,
    }
}

const CLUSTER_INPUT: BuiltinParamDescriptor = param(
    "cluster",
    "A local cluster object that parcluster returned in this session.",
);
const JOB_INPUT: BuiltinParamDescriptor = param(
    "job",
    "An independent job that createJob returned in this session.",
);
const JOB_OUTPUT: &[BuiltinParamDescriptor] = &[param("job", "Pending independent job.")];
const TASK_OUTPUT: &[BuiltinParamDescriptor] = &[param(
    "task",
    "Task object with ID, Function, NumOutputArguments and InputArguments.",
)];
const ERRORS: &[BuiltinErrorDescriptor] = &[
    BuiltinErrorDescriptor {
        code: "RM.JOB.INVALID_CLUSTER",
        identifier: Some("RunMat:createJob:InvalidCluster"),
        when: "createJob receives anything other than a local cluster object that parcluster returned in this session.",
        message: "a local cluster object is required",
    },
    BuiltinErrorDescriptor {
        code: "RM.JOB.INVALID_JOB",
        identifier: Some("RunMat:createTask:InvalidJob"),
        when: "createTask, submit, wait or fetchOutputs receives a value that is not a job createJob returned in this session (the identifier names the calling function).",
        message: "a job that createJob returned is required",
    },
    BuiltinErrorDescriptor {
        code: "RM.JOB.NOT_PENDING",
        identifier: Some("RunMat:createTask:JobNotPending"),
        when: "createTask or submit is called on a job that was already submitted (submit reports RunMat:submit:JobNotPending).",
        message: "the job is not pending",
    },
    BuiltinErrorDescriptor {
        code: "RM.JOB.NO_TASKS",
        identifier: Some("RunMat:submit:NoTasks"),
        when: "submit is called on a job without tasks.",
        message: "the job has no tasks",
    },
    BuiltinErrorDescriptor {
        code: "RM.JOB.NOT_SUBMITTED",
        identifier: Some("RunMat:wait:JobNotSubmitted"),
        when: "wait or fetchOutputs is called on a job before submit (fetchOutputs reports RunMat:fetchOutputs:JobNotSubmitted).",
        message: "the job was not submitted",
    },
    BuiltinErrorDescriptor {
        code: "RM.JOB.TASK_INPUT",
        identifier: Some("RunMat:createTask:InvalidFunction"),
        when: "The task function is not a function handle or function name; RunMat:createTask:InvalidOutputCount and RunMat:createTask:InvalidArguments report an output count that is not a nonnegative integer and arguments that are not a cell array.",
        message: "invalid task definition",
    },
    BuiltinErrorDescriptor {
        code: "RM.JOB.OUTPUTS",
        identifier: Some("RunMat:submit:TooManyOutputs"),
        when: "submit is called with an output argument; submit returns none.",
        message: "submit does not return an output",
    },
];
const CREATE_JOB_SIGNATURES: &[BuiltinSignatureDescriptor] = &[BuiltinSignatureDescriptor {
    label: "job = createJob(cluster)",
    inputs: &[CLUSTER_INPUT],
    outputs: JOB_OUTPUT,
}];
const CREATE_TASK_SIGNATURES: &[BuiltinSignatureDescriptor] = &[BuiltinSignatureDescriptor {
    label: "task = createTask(job, fcn, N, {x1,...,xn})",
    inputs: &[
        JOB_INPUT,
        param(
            "fcn",
            "Function handle or function name the task evaluates.",
        ),
        param(
            "N",
            "Number of outputs the task returns (nonnegative integer).",
        ),
        param("args", "Cell array of input arguments for fcn."),
    ],
    outputs: TASK_OUTPUT,
}];
const SUBMIT_SIGNATURES: &[BuiltinSignatureDescriptor] = &[BuiltinSignatureDescriptor {
    label: "submit(job)",
    inputs: &[JOB_INPUT],
    outputs: &[],
}];
const STATE_SIGNATURES: &[BuiltinSignatureDescriptor] = &[BuiltinSignatureDescriptor {
    label: "state = member(job)",
    inputs: &[JOB_INPUT],
    outputs: &[param("state", "pending, queued, running or finished.")],
}];
const TASK_ERROR_SIGNATURES: &[BuiltinSignatureDescriptor] = &[BuiltinSignatureDescriptor {
    label: "exception = member(task)",
    inputs: &[param("task", "An independent task returned by createTask.")],
    outputs: &[param("exception", "The task exception or an empty array.")],
}];
macro_rules! job_descriptor {
    ($name:ident, $signatures:ident, $policy:expr) => {
        const $name: BuiltinDescriptor = BuiltinDescriptor {
            signatures: $signatures,
            output_mode: BuiltinOutputMode::Fixed,
            completion_policy: $policy,
            errors: ERRORS,
        };
    };
}
job_descriptor!(
    CREATE_JOB_DESCRIPTOR,
    CREATE_JOB_SIGNATURES,
    BuiltinCompletionPolicy::Public
);
job_descriptor!(
    CREATE_TASK_DESCRIPTOR,
    CREATE_TASK_SIGNATURES,
    BuiltinCompletionPolicy::Public
);
job_descriptor!(
    SUBMIT_DESCRIPTOR,
    SUBMIT_SIGNATURES,
    BuiltinCompletionPolicy::Public
);
job_descriptor!(
    TASK_ERROR_DESCRIPTOR,
    TASK_ERROR_SIGNATURES,
    BuiltinCompletionPolicy::MethodOnly
);
job_descriptor!(
    STATE_DESCRIPTOR,
    STATE_SIGNATURES,
    BuiltinCompletionPolicy::MethodOnly
);

const SECTIONS: &[BuiltinDocumentationSection] = &[
    BuiltinDocumentationSection {
        heading: "Create, submit and collect an independent job",
        paragraphs: &[
            "`job = createJob(c)` creates a pending independent job on a local cluster `c` that `parcluster` returned. `createTask(job, fcn, N, {x1,...,xn})` adds a task that evaluates `fcn` with the given inputs and returns `N` outputs; it returns the task object, whose `ID`, `Function`, `NumOutputArguments` and `InputArguments` describe it. If every element of a nonempty argument cell is itself a cell, each inner cell supplies the arguments for one task. The call returns a row of task objects. `job.Tasks` lists all tasks in creation order.",
            "`submit(job)` captures each task's function and inputs and runs every task as a durable job on the local Processes supervisor, the same supervisor `batch` uses. Tasks run independently of each other and of the client session.",
            "`job.State` is `'pending'` before submit, then `'queued'`, `'running'` or `'finished'`. A job whose tasks raised errors is still `'finished'`. `wait(job)` blocks until every task finishes; `tf = wait(job, 'finished', timeout)` returns false when the timeout passes first.",
            "`out = fetchOutputs(job)` returns an M-by-N cell array: one row per task and N the largest task output count. A task with fewer outputs leaves `[]` in the remaining cells. A task that raised an error makes fetchOutputs raise that error.",
        ],
    },
];
const EXAMPLES: &[BuiltinExample] = &[BuiltinExample {
    id: "run-an-independent-job",
    title: "Run two tasks as an independent job",
    program: "c = parcluster;\njob = createJob(c);\ncreateTask(job, @plus, 1, {1, 2});\ncreateTask(job, @plus, 1, {3, 4});\nsubmit(job);\nwait(job);\nout = fetchOutputs(job);",
    display_output: None,
    compatibility: BuiltinExampleCompatibility::Matlab,
    harness: BuiltinExampleHarness::Native,
    fixture: BuiltinExampleFixture::None,
    requirements: BuiltinExampleRequirements::NONE,
    verification: BuiltinExampleVerification::Assertions {
        source: "assert(isequal(out, {3; 7})); assert(strcmp(job.State, 'finished')); assert(numel(job.Tasks) == 2);",
    },
}];

const fn link(label: &'static str, url: &'static str) -> BuiltinDocumentationLink {
    BuiltinDocumentationLink {
        label,
        target: BuiltinDocumentationLinkTarget::External(url),
    }
}

const LINKS: &[BuiltinDocumentationLink] = &[
    link(
        "MATLAB R2026a createJob",
        "https://www.mathworks.com/help/releases/R2026a/parallel-computing/createjob.html",
    ),
    link(
        "MATLAB R2026a createTask",
        "https://www.mathworks.com/help/releases/R2026a/parallel-computing/createtask.html",
    ),
    link(
        "MATLAB R2026a submit",
        "https://www.mathworks.com/help/releases/R2026a/parallel-computing/submit.html",
    ),
];

const fn documentation(name: &'static str, summary: &'static str) -> BuiltinDocumentation {
    BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some(name),
        slug: Some(name),
        summary,
        description: summary,
        keywords: &["parallel", "cluster", "job", "task", "parcluster"],
        related: &["createJob", "createTask", "submit", "parcluster", "batch", "wait", "fetchOutputs"],
        sections: SECTIONS,
        examples: EXAMPLES,
        example_exemption: None,
        faqs: &[],
        links: LINKS,
        media: &[],
        evidence: BuiltinDocumentationEvidence {
            implementation: &[BuiltinDocumentationLink {
                label: "Independent jobs",
                target: BuiltinDocumentationLinkTarget::Source(
                    "https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/parallel/cluster/job_group.rs",
                ),
            }],
            verification: &[BuiltinEvidenceReference {
                kind: BuiltinEvidenceKind::IntegrationTest,
                label: "Independent job regressions",
                location: "crates/runmat-cli/tests/parallel_execution.rs",
            }],
            notes: &[],
        },
        introduced: Some("0.7.3"),
        status: Some(BuiltinDocumentationStatus::Partial),
    }
}

const fn member_documentation(name: &'static str) -> BuiltinDocumentation {
    BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some(name),
        slug: Some(name),
        summary: "Executable State member of parallel.job.CJSIndependentJob.",
        description: "MethodOnly target of the parallel.job.CJSIndependentJob class: reports pending before submit, then queued, running or finished from the task jobs.",
        keywords: &["createJob", "State"],
        related: &["createJob", "submit"],
        example_exemption: Some("MethodOnly job member; exercised through the public createJob example."),
        ..BuiltinDocumentation::EMPTY
    }
}

const JOB_EFFECTS: [EffectKind; 3] = [
    EffectKind::EnvironmentRead,
    EffectKind::EnvironmentWrite,
    EffectKind::MayThrow,
];
const SUBMIT_EFFECTS: [EffectKind; 3] = [
    EffectKind::EnvironmentWrite,
    EffectKind::MaySuspend,
    EffectKind::MayThrow,
];

parallel_entry!(
    CREATE_JOB_CATALOG_ENTRY,
    "createJob",
    BuiltinInferenceRule::Identity(crate::IdentityInferenceRule::new(infer_dynamic)),
    documentation(
        "createJob",
        "Create a pending independent job on a local cluster."
    ),
    CREATE_JOB_DESCRIPTOR,
    BuiltinContractMaturity::Complete,
    BuiltinAsyncBehavior::NeverSuspends,
    BuiltinPurity::Impure,
    &JOB_EFFECTS
);
parallel_entry!(
    CREATE_TASK_CATALOG_ENTRY,
    "createTask",
    BuiltinInferenceRule::Identity(crate::IdentityInferenceRule::new(infer_dynamic)),
    documentation("createTask", "Add a task to a pending independent job."),
    CREATE_TASK_DESCRIPTOR,
    BuiltinContractMaturity::Complete,
    BuiltinAsyncBehavior::NeverSuspends,
    BuiltinPurity::Impure,
    &JOB_EFFECTS
);
parallel_entry!(
    SUBMIT_BASE_ENTRY,
    "submit",
    BuiltinInferenceRule::Identity(crate::IdentityInferenceRule::new(infer_dynamic)),
    documentation(
        "submit",
        "Run every task of an independent job as a durable local job."
    ),
    SUBMIT_DESCRIPTOR,
    BuiltinContractMaturity::Complete,
    BuiltinAsyncBehavior::MaySuspend,
    BuiltinPurity::Impure,
    &SUBMIT_EFFECTS,
    BuiltinSemanticKind::ExecutorIntrinsic(crate::BuiltinExecutorIntrinsic::Parallel(
        crate::ParallelExecutorIntrinsic::SubmitJob
    ))
);
// submit has no output, so a statement never sets ans.
pub const SUBMIT_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    suppress_auto_output: true,
    ..SUBMIT_BASE_ENTRY
};
parallel_entry!(
    JOB_GET_STATE_CATALOG_ENTRY,
    "__runmat_job_get_state",
    BuiltinInferenceRule::Identity(crate::IdentityInferenceRule::new(infer_dynamic)),
    member_documentation("__runmat_job_get_state"),
    STATE_DESCRIPTOR,
    BuiltinContractMaturity::Complete,
    BuiltinAsyncBehavior::MaySuspend,
    BuiltinPurity::Impure,
    &[
        EffectKind::EnvironmentRead,
        EffectKind::MaySuspend,
        EffectKind::MayThrow
    ]
);
parallel_entry!(
    TASK_GET_ERROR_CATALOG_ENTRY,
    "__runmat_task_get_error",
    BuiltinInferenceRule::Identity(crate::IdentityInferenceRule::new(infer_dynamic)),
    member_documentation("__runmat_task_get_error"),
    TASK_ERROR_DESCRIPTOR,
    BuiltinContractMaturity::Complete,
    BuiltinAsyncBehavior::MaySuspend,
    BuiltinPurity::Impure,
    &[
        EffectKind::EnvironmentRead,
        EffectKind::MaySuspend,
        EffectKind::MayThrow
    ]
);
