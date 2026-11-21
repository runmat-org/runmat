use crate::{
    BuiltinDocumentation, BuiltinDocumentationAuthority, BuiltinDocumentationEvidence,
    BuiltinDocumentationFaq, BuiltinDocumentationLink, BuiltinDocumentationLinkTarget,
    BuiltinDocumentationSection, BuiltinDocumentationStatus, BuiltinEvidenceKind,
    BuiltinEvidenceReference, BuiltinExample, BuiltinExampleCompatibility, BuiltinExampleHarness,
    BuiltinExampleVerification,
};

const EVIDENCE: BuiltinDocumentationEvidence = BuiltinDocumentationEvidence {
    implementation: &[
        BuiltinDocumentationLink {
            label: "Execution-context projection",
            target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/parallel/current.rs"),
        },
        BuiltinDocumentationLink {
            label: "Builtin entry points",
            target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/parallel/current.rs"),
        },
    ],
    verification: &[
        BuiltinEvidenceReference {
            kind: BuiltinEvidenceKind::UnitTest,
            label: "Scoped assignment and driver-context tests",
            location: "crates/runmat-runtime/src/parallel/current.rs tests",
        },
        BuiltinEvidenceReference {
            kind: BuiltinEvidenceKind::IntegrationTest,
            label: "Native process-worker context test",
            location: "crates/runmat-cli/tests/parallel_execution.rs::parfor_executes_in_process_workers_and_assembles_results",
        },
    ],
    notes: &[],
};

const SECTIONS: &[BuiltinDocumentationSection] = &[
    BuiltinDocumentationSection {
        heading: "Behavior",
        paragraphs: &[
            "Current-execution functions project typed scheduler identity into read-only objects. Task objects expose `ID`, `AttemptID`, `PoolID`, `WorkerID`, and `State`; worker objects expose `ID`, `PoolID`, and `Backend`; job objects expose `ID`.",
            "An ordinary driver call has no task, worker, or durable-job assignment and returns `[]`. A worker task has task and worker assignments. A job object is present only when the execution belongs to a submitted durable job.",
            "Execution identity is dynamically scoped. Nested work sees its own assignment, and leaving that scope restores the previous one without leaking worker identity into the driver.",
        ],
    },
    BuiltinDocumentationSection {
        heading: "Execution placement",
        paragraphs: &[
            "These functions read the active runtime context. They do not schedule work or contact the pool; the returned IDs and backend name describe the assignment already admitted by the execution service.",
        ],
    },
];

const TASK_EXAMPLES: &[BuiltinExample] = &[
    BuiltinExample {
        id: "driver-is-empty",
        title: "Detect ordinary driver execution",
        program: "task = getCurrentTask()",
        display_output: Some("task = []"),
        compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::Native,
        fixture: crate::BuiltinExampleFixture::None,
        requirements: crate::BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions {
            source: "assert(isempty(task));",
        },
    },
    BuiltinExample {
        id: "parfor-task",
        title: "Inspect task identity inside parfor",
        program: "pool = parpool(2);\nseen = false(1, 4);\nparfor (index = 1:4, 2)\n  task = getCurrentTask();\n  seen(index) = ~isempty(task) && task.ID == task.ID;\nend",
        display_output: Some("seen = [true true true true]"),
        compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::Native,
        fixture: crate::BuiltinExampleFixture::None,
        requirements: crate::BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions {
            source: "assert(all(seen));\ndelete(pool);",
        },
    },
];
const WORKER_EXAMPLES: &[BuiltinExample] = &[
    BuiltinExample {
        id: "driver-is-empty",
        title: "Detect ordinary driver execution",
        program: "worker = getCurrentWorker()",
        display_output: Some("worker = []"),
        compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::Native,
        fixture: crate::BuiltinExampleFixture::None,
        requirements: crate::BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions {
            source: "assert(isempty(worker));",
        },
    },
    BuiltinExample {
        id: "parfor-worker",
        title: "Inspect worker identity inside parfor",
        program: "pool = parpool(2);\nseen = false(1, 4);\nparfor (index = 1:4, 2)\n  worker = getCurrentWorker();\n  seen(index) = ~isempty(worker) && worker.ID == worker.ID;\nend",
        display_output: Some("seen = [true true true true]"),
        compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::Native,
        fixture: crate::BuiltinExampleFixture::None,
        requirements: crate::BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions {
            source: "assert(all(seen));\ndelete(pool);",
        },
    },
];
const JOB_EXAMPLES: &[BuiltinExample] = &[BuiltinExample {
    id: "driver-is-empty",
    title: "Check for a durable job assignment",
    program: "job = getCurrentJob()",
    display_output: Some("job = [] in ordinary driver execution"),
    compatibility: BuiltinExampleCompatibility::Matlab,
    harness: BuiltinExampleHarness::Native,
    fixture: crate::BuiltinExampleFixture::None,
    requirements: crate::BuiltinExampleRequirements::NONE,
    verification: BuiltinExampleVerification::Assertions {
        source: "assert(isempty(job));",
    },
}];

const FAQS: &[BuiltinDocumentationFaq] = &[
    BuiltinDocumentationFaq {
        question: "Why does the function return an empty matrix?",
        answer: "The current invocation has no assignment of that kind, as in ordinary driver execution.",
    },
    BuiltinDocumentationFaq {
        question: "Are the returned objects mutable scheduler records?",
        answer: "No. They are read-only projections of the active typed execution assignment.",
    },
    BuiltinDocumentationFaq {
        question: "Does reading the context contact a worker or cluster?",
        answer: "No. It reads identity already installed in the current runtime scope.",
    },
    BuiltinDocumentationFaq {
        question: "Can nested execution leak its identity?",
        answer: "No. Assignment scopes restore the prior identity when they exit.",
    },
];
const LINKS: &[BuiltinDocumentationLink] = &[
    BuiltinDocumentationLink {
        label: "Parallel execution",
        target: BuiltinDocumentationLinkTarget::Documentation("/docs/runtime/execution/parallel"),
    },
    BuiltinDocumentationLink {
        label: "parpool",
        target: BuiltinDocumentationLinkTarget::Builtin("parpool"),
    },
];

macro_rules! current_documentation {
    ($constant:ident, $title:literal, $summary:literal, $description:literal, $keywords:expr, $related:expr, $examples:expr) => {
        pub(in super::super) const $constant: BuiltinDocumentation = BuiltinDocumentation {
            authority: BuiltinDocumentationAuthority::Catalog,
            title: Some($title),
            slug: Some($title),
            summary: $summary,
            description: $description,
            keywords: $keywords,
            related: $related,
            sections: SECTIONS,
            examples: $examples,
            example_exemption: None,
            faqs: FAQS,
            links: LINKS,
            media: &[],
            evidence: EVIDENCE,
            introduced: None,
            status: Some(BuiltinDocumentationStatus::Stable),
        };
    };
}

current_documentation!(GET_CURRENT_TASK_DOCUMENTATION, "getCurrentTask", "Return the task assigned to the current invocation.", "`getCurrentTask` returns a read-only task identity inside scheduled work and `[]` when no task is active.", &["parallel", "current", "task", "assignment", "attempt"], &["getCurrentJob", "getCurrentWorker", "parfeval", "parpool"], TASK_EXAMPLES);
current_documentation!(GET_CURRENT_WORKER_DOCUMENTATION, "getCurrentWorker", "Return the worker assigned to the current invocation.", "`getCurrentWorker` returns a read-only worker identity inside scheduled work and `[]` when no worker is active.", &["parallel", "current", "worker", "pool", "backend"], &["getCurrentJob", "getCurrentTask", "parpool"], WORKER_EXAMPLES);
current_documentation!(GET_CURRENT_JOB_DOCUMENTATION, "getCurrentJob", "Return the durable job assigned to the current invocation.", "`getCurrentJob` returns a read-only durable-job identity when one is active and `[]` otherwise. Native retained Graph batch workers carry the parent identity from the verified durable request and attempt lease in the digest-authenticated Graph artifact, alongside their scheduler task assignment.", &["parallel", "current", "job", "assignment", "durable"], &["getCurrentTask", "getCurrentWorker", "parpool"], JOB_EXAMPLES);

pub(in super::super) const GET_CURRENT_CLUSTER_DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    title: Some("getCurrentCluster"),
    slug: Some("getCurrentCluster"),
    summary: "Return the cluster associated with the current worker invocation.",
    description: "Use `c = getCurrentCluster()` inside scheduled local work to inspect its cluster association. An ordinary client call returns a 0-by-0 double matrix.",
    keywords: &["parallel", "cluster", "current", "worker", "scope"],
    related: &["getCurrentTask", "getCurrentWorker", "getCurrentJob", "parcluster", "batch"],
    sections: &[
        BuiltinDocumentationSection {
            heading: "Inspect the worker's cluster",
            paragraphs: &[
                "The function takes no inputs and returns one cluster object on a supported worker. Native local-process and serial scheduled invocations return the existing parallel.cluster.Local adapter with Profile set to Processes. The adapter retains the exact scheduler execution scope installed for that invocation. Leaving the invocation restores the previous association; the client does not inherit the worker's cluster.",
                "Reading the association does not contact a scheduler, select a remote endpoint, load credentials or create a pool. A cluster object does not grant submission privileges. Passing it to batch still requires the invoking execution service to support durable jobs and to own the cluster's scope. Portable workers currently have no nested-job submission service, so batch from those workers raises the existing capability error.",
            ],
        },
        BuiltinDocumentationSection {
            heading: "Current compatibility limits",
            paragraphs: &[
                "The complete MATLAB interface returns the associated parallel.Cluster object on workers and allows supported job submission through it. This checkpoint provides a local object-value projection with Profile and scheduler scope, plus client-empty behavior. The parallel.Cluster base-class/handle identity contract, other cluster properties such as Host and JobStorageLocation, applicable credential-related properties, nested submission and the full parallel.Cluster method interface remain unfinished. Unreported properties raise ordinary member errors rather than invented metadata. This local projection is not source completion of getCurrentCluster.",
                "Native retained Graph batch workers have a local-process scheduler assignment and return its local cluster adapter. They also retain their authenticated durable-job identity. A historical unassigned Graph batch driver can carry only a job identity without a task or cluster association; that path still raises RunMat:getCurrentCluster:ClusterAuthorityUnavailable. Remote and browser-worker assignments likewise lack authenticated parent-cluster selection and raise that error. RunMat does not treat job-only drivers as clients or turn remote backend names into cluster authority. These paths remain incomplete until the execution host carries the selected cluster authority through its existing typed invocation transport.",
            ],
        },
    ],
    examples: &[
        BuiltinExample {
            id: "driver-is-empty",
            title: "Check whether the client is a cluster worker",
            program: "cluster = getCurrentCluster();",
            display_output: None,
            compatibility: BuiltinExampleCompatibility::Matlab,
            harness: BuiltinExampleHarness::Native,
            fixture: crate::BuiltinExampleFixture::None,
            requirements: crate::BuiltinExampleRequirements::NONE,
            verification: BuiltinExampleVerification::Assertions { source: "assert(isequal(size(cluster),[0 0])); assert(isa(cluster,'double'));" },
        },
        BuiltinExample {
            id: "local-worker-cluster",
            title: "Inspect a cluster association inside local work",
            program: "pool = parpool(2);\nseen = false(1,4);\nparfor (index = 1:4,2)\n  cluster = getCurrentCluster();\n  seen(index) = ~isempty(cluster);\nend",
            display_output: None,
            compatibility: BuiltinExampleCompatibility::Matlab,
            harness: BuiltinExampleHarness::Native,
            fixture: crate::BuiltinExampleFixture::None,
            requirements: crate::BuiltinExampleRequirements::NONE,
            verification: BuiltinExampleVerification::Assertions { source: "assert(all(seen)); delete(pool); assert(isempty(getCurrentCluster()));" },
        },
    ],
    faqs: &[],
    links: &[BuiltinDocumentationLink {
        label: "MATLAB R2026a getCurrentCluster",
        target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/releases/R2026a/parallel-computing/getcurrentcluster.html"),
    }],
    introduced: Some("0.7.3"),
    status: Some(BuiltinDocumentationStatus::Partial),
    ..GET_CURRENT_TASK_DOCUMENTATION
};

pub(in super::super) const GET_ATTACHED_FILES_DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    title: Some("getAttachedFilesFolder"),
    slug: Some("getAttachedFilesFolder"),
    summary: "Locate explicitly captured attachments on the current worker.",
    description: "Use `folder = getAttachedFilesFolder()` to read the worker-local attachment root. Use `folder = getAttachedFilesFolder(filename)` to find explicitly attached files or folders whose captured names end with filename. Client calls return an empty character vector.",
    keywords: &["parallel", "worker", "attachments", "files", "folder"],
    related: &["getCurrentTask", "getCurrentJob", "getCurrentCluster", "batch"],
    sections: &[
        BuiltinDocumentationSection {
            heading: "Find a captured file or folder",
            paragraphs: &[
                "The optional filename is a nonmissing scalar string or character vector. With no filename, the result is the retained attachment root as a character vector. With a filename, one match returns a character-vector path, multiple matches return a cell array of character-vector paths, and no matches return an empty cell array. An ordinary client invocation returns an empty character vector for either form.",
                "Matching examines the explicitly captured attachment names. Find an attached directory first, then use fullfile to refer to a child. Matching uses literal suffixes; it does not expand wildcards or walk the filesystem. The native Graph host returns multiple matches in a row cell array ordered by captured logical name. The exact MATLAB multi-match cell geometry still requires pinned qualification.",
                "Returned paths belong to this worker's captured attachment root. Reading them does not copy files, change the current directory, enumerate ambient storage or expose the client's source path. A host-issued receipt retains the materialized root and binds it to the exact task assignment and durable-job identity. Nested attempts cannot borrow another invocation's root, and leaving a nested extent restores the prior view.",
            ],
        },
        BuiltinDocumentationSection {
            heading: "Attachment capture and current limits",
            paragraphs: &[
                "Native retained function jobs, explicitly selected native script jobs, and local process pools can stage pinned project files and folders. Function jobs can also stage separately selected taskStartup.m and taskFinish.m sources. Each pool worker receives an attempt-scoped receipt without a durable job identity.",
                "A worker without an attachment receipt raises RunMat:getAttachedFilesFolder:AttachmentRootUnavailable, even if it has a job identity. Lookup never substitutes a project root, a foreign-library directory, or process scratch.",
                "Managed invocations reserve the returned UTF-16 path, shape, and cell storage before creating the result. A path that cannot be represented as MATLAB text raises RunMat:getAttachedFilesFolder:UnrepresentablePath. Queries accept at most 4096 UTF-8 bytes and no NUL. The host receipt permits at most 4096 explicit entries, 32 KiB per local path and 16 MiB total path/name bytes.",
            ],
        },
    ],
    examples: &[BuiltinExample {
        id: "client-empty-character-vector",
        title: "Check an ordinary client invocation",
        program: "folder = getAttachedFilesFolder();\nmatch = getAttachedFilesFolder('data.csv');",
        display_output: None,
        compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::Native,
        fixture: crate::BuiltinExampleFixture::None,
        requirements: crate::BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions { source: "assert(ischar(folder) && isempty(folder)); assert(ischar(match) && isempty(match));" },
    }],
    faqs: &[],
    links: &[BuiltinDocumentationLink {
        label: "MATLAB R2026a getAttachedFilesFolder",
        target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/releases/R2026a/parallel-computing/getattachedfilesfolder.html"),
    }],
    introduced: Some("0.7.3"),
    status: Some(BuiltinDocumentationStatus::Partial),
    evidence: BuiltinDocumentationEvidence {
        implementation: &[
            BuiltinDocumentationLink { label: "Invocation-bound host attachment receipts", target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/context/worker_attachments.rs") },
            BuiltinDocumentationLink { label: "Admitted attachment path projection", target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/parallel/current/attachments.rs") },
        ],
        verification: &[
            BuiltinEvidenceReference { kind: BuiltinEvidenceKind::UnitTest, label: "Top-level suffix lookup, retained root, exact invocation and managed output ownership", location: "crates/runmat-runtime/src/parallel/current.rs::tests::attachment_lookup_uses_only_top_level_host_receipts_and_exact_invocation" },
            BuiltinEvidenceReference { kind: BuiltinEvidenceKind::IntegrationTest, label: "Client empty char and detached worker capability error", location: "crates/runmat-cli/tests/parallel_execution.rs::batch_local_supervisor_preserves_callable_outputs_and_failures" },
            BuiltinEvidenceReference { kind: BuiltinEvidenceKind::IntegrationTest, label: "Native explicit task-hook attachment lookup", location: "crates/runmat-execution-runner-native/tests/output_process_conformance.rs::verify_explicit_hook_attachment" },
            BuiltinEvidenceReference { kind: BuiltinEvidenceKind::IntegrationTest, label: "Native pinned ordinary files, folders and task hooks through public batch", location: "crates/runmat-execution-runner-native/tests/output_process_conformance.rs::verify_language_attachments" },
            BuiltinEvidenceReference { kind: BuiltinEvidenceKind::IntegrationTest, label: "Selected native Script reads pinned data from its original worker", location: "crates/runmat-execution-runner-native/tests/supervisor_process_conformance/selected_script.rs::execute_pinned_attachments" },
            BuiltinEvidenceReference { kind: BuiltinEvidenceKind::IntegrationTest, label: "Native Graph and SPMD pool attempts read exact data after resize", location: "crates/runmat-execution-runner-native/tests/output_process_conformance.rs::verify_pool_attachments" },
        ],
        notes: &["Native process pools stream pinned files. Durable job attachments still use the bounded inline envelope. Remote staging, live updates, and the R2026a multi-match result shape remain open."],
    },
    ..GET_CURRENT_TASK_DOCUMENTATION
};
