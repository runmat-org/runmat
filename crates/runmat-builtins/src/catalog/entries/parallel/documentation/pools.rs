use crate::{
    BuiltinDocumentation, BuiltinDocumentationAuthority, BuiltinDocumentationEvidence,
    BuiltinDocumentationFaq, BuiltinDocumentationLink, BuiltinDocumentationLinkTarget,
    BuiltinDocumentationSection, BuiltinDocumentationStatus, BuiltinEvidenceKind,
    BuiltinEvidenceReference, BuiltinExample, BuiltinExampleCompatibility, BuiltinExampleHarness,
    BuiltinExampleVerification,
};

const IMPLEMENTATION: &[BuiltinDocumentationLink] = &[BuiltinDocumentationLink {
    label: "Session pool implementation",
    target: BuiltinDocumentationLinkTarget::Source(
        "https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/parallel/pool.rs",
    ),
}];
const VERIFICATION: &[BuiltinEvidenceReference] = &[
    BuiltinEvidenceReference {
        kind: BuiltinEvidenceKind::IntegrationTest,
        label: "Native process-pool execution tests",
        location: "crates/runmat-cli/tests/parallel_execution.rs",
    },
    BuiltinEvidenceReference {
        kind: BuiltinEvidenceKind::IntegrationTest,
        label: "Session pool and future lifecycle tests",
        location: "crates/runmat-core/src/tests.rs::parallel_pool_and_future_surface_uses_the_session_execution_service",
    },
];
const EVIDENCE: BuiltinDocumentationEvidence = BuiltinDocumentationEvidence {
    implementation: IMPLEMENTATION,
    verification: VERIFICATION,
    notes: &[],
};

const PARPOOL_SECTIONS: &[BuiltinDocumentationSection] = &[
    BuiltinDocumentationSection { heading: "Behavior", paragraphs: &[
        "`parpool()` returns the compatible execution pool owned by the current session or creates one using the host's automatic worker count. A numeric argument requests a worker count; a pool-kind string can select a supported host backend.",
        "Native CLI and Desktop hosts use isolated worker processes. Browser hosts use browser workers when available, and remote execution can install a cluster-backed pool. A host rejects pool kinds or worker counts it cannot provide.",
        "`parpool([minimum maximum])` and `parpool(kind,[minimum maximum])` request an inclusive range of positive integer worker counts. The native process adapter selects the largest count within its configured capacity; the serial adapter selects one worker when the range includes one. Unsupported adapters reject ranges before changing the pool. A range above the host's capacity leaves the current pool unchanged.",
        "Use `parpool('Processes',2,'AttachedFiles',paths)` to create a native process pool with ordinary files or folders from selected pinned project inputs. The option also works with the count, range and automatic local forms. Pass scalar text, a string vector or a cell vector. Use `getAttachedFilesFolder` inside a worker to find the materialized files. An explicit worker-count change keeps the same verified files for the successor generation. Deleting the pool closes its attachment selection.",
        "The native pool accepts up to 64 paths and 256 files and folders including descendants. It reads exact pinned file versions in bounded parts; the configured object size and worker scratch determine how much data can be staged. It does not load attached functions onto a worker search path. Cluster-object resources, arbitrary profile names, thread pools, remote or Browser attachments, other name-value options and attachment updates on a running pool remain unsupported.",
        "Calling `delete(pool)` closes that pool generation and cancels unfinished child work. A later pool has a new generation; futures, distributed values, and other execution handles from the retired generation cannot be reused.",
    ] },
    BuiltinDocumentationSection { heading: "Execution placement", paragraphs: &[
        "The pool owns worker admission and transport, not language semantics. Workers consume versioned executable regions and typed values produced by the compiler; they do not reparse source or resolve functions from an ambient path.",
    ] },
];
const PARPOOL_EXAMPLES: &[BuiltinExample] = &[
    BuiltinExample {
        id: "explicit-workers",
        title: "Create a two-worker process pool",
        program: "pool = parpool(2);\nworkers = pool.NumWorkers",
        display_output: Some("workers = 2"),
        compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::Native,
        fixture: crate::BuiltinExampleFixture::None,
        requirements: crate::BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions {
            source: "assert(workers == 2);\ndelete(pool);",
        },
    },
    BuiltinExample {
        id: "reuse-compatible-pool",
        title: "Reuse the session's compatible pool",
        program: "first = parpool(2);\nsecond = parpool(2)",
        display_output: Some("first and second identify the same pool generation"),
        compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::Native,
        fixture: crate::BuiltinExampleFixture::None,
        requirements: crate::BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions {
            source:
                "assert(first.ID == second.ID);\nassert(second.NumWorkers == 2);\ndelete(first);",
        },
    },
];
const PARPOOL_FAQS: &[BuiltinDocumentationFaq] = &[
    BuiltinDocumentationFaq { question: "What worker count does `parpool()` use?", answer: "It asks the active host for its automatic worker count and admission policy." },
    BuiltinDocumentationFaq { question: "Does a repeated call create another pool?", answer: "A compatible request returns the session's existing pool. An incompatible size request replaces it with a new generation." },
    BuiltinDocumentationFaq { question: "What happens when a pool is deleted?", answer: "The generation closes, unfinished work is cancelled, and handles owned by that generation become stale." },
    BuiltinDocumentationFaq { question: "Does the web runtime support pools?", answer: "Yes when the browser host provides worker support. The same typed execution contracts are used across native and browser hosts." },
];

const GCP_SECTIONS: &[BuiltinDocumentationSection] = &[
    BuiltinDocumentationSection { heading: "Behavior", paragraphs: &[
        "`gcp()` returns the session's current execution pool and creates an automatic pool when none exists. `gcp(\"nocreate\")` performs inspection only and returns an empty matrix when the session has no active pool.",
        "The returned handle identifies one pool generation. Closing or resizing the pool retires that handle together with futures and distributed values owned by it.",
    ] },
    BuiltinDocumentationSection { heading: "Execution placement", paragraphs: &[
        "`gcp` reads session execution state. It does not itself schedule work, launch provider kernels, or move numeric data.",
    ] },
];
const GCP_EXAMPLES: &[BuiltinExample] = &[
    BuiltinExample { id: "nocreate-empty", title: "Inspect without creating a pool", program: "pool = gcp(\"nocreate\")", display_output: Some("pool = [] when the session has no active pool"), compatibility: BuiltinExampleCompatibility::Matlab, harness: BuiltinExampleHarness::Native, fixture: crate::BuiltinExampleFixture::None, requirements: crate::BuiltinExampleRequirements::NONE, verification: BuiltinExampleVerification::Assertions { source: "assert(isempty(pool));" } },
    BuiltinExample { id: "inspect-current", title: "Read the current pool generation", program: "created = parpool(2);\ncurrent = gcp(\"nocreate\")", display_output: Some("current identifies created"), compatibility: BuiltinExampleCompatibility::Matlab, harness: BuiltinExampleHarness::Native, fixture: crate::BuiltinExampleFixture::None, requirements: crate::BuiltinExampleRequirements::NONE, verification: BuiltinExampleVerification::Assertions { source: "assert(current.ID == created.ID);\nassert(current.NumWorkers == 2);\ndelete(created);" } },
];
const GCP_FAQS: &[BuiltinDocumentationFaq] = &[
    BuiltinDocumentationFaq {
        question: "Does `gcp()` create a pool?",
        answer: "Yes when no pool exists. Use `gcp(\"nocreate\")` for inspection without creation.",
    },
    BuiltinDocumentationFaq {
        question: "What does `nocreate` return without a pool?",
        answer: "It returns an empty matrix.",
    },
    BuiltinDocumentationFaq {
        question: "Is the pool global to every RunMat process?",
        answer: "No. It is owned by the current RunMat session and its execution service.",
    },
    BuiltinDocumentationFaq {
        question: "Can a stale pool handle become current again?",
        answer:
            "No. Closing or resizing creates a generation boundary; retired handles remain invalid.",
    },
];

const LINKS: &[BuiltinDocumentationLink] = &[
    BuiltinDocumentationLink {
        label: "Parallel execution",
        target: BuiltinDocumentationLinkTarget::Documentation("/docs/runtime/execution/parallel"),
    },
    BuiltinDocumentationLink {
        label: "parfeval",
        target: BuiltinDocumentationLinkTarget::Builtin("parfeval"),
    },
    BuiltinDocumentationLink {
        label: "fetchOutputs",
        target: BuiltinDocumentationLinkTarget::Builtin("fetchOutputs"),
    },
];

pub(in super::super) const PARPOOL_DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("parpool"), slug: Some("parpool"), summary: "Create or return the execution pool for the current session.",
    description: "`parpool` admits a host-supported worker pool and returns its generation-fenced session handle.",
    keywords: &["parallel", "pool", "workers", "parpool", "processes", "browser workers"],
    related: &["fetchOutputs", "gcp", "parfeval"], sections: PARPOOL_SECTIONS,
    examples: PARPOOL_EXAMPLES, example_exemption: None, faqs: PARPOOL_FAQS, links: LINKS,
    media: &[], evidence: EVIDENCE, introduced: None, status: Some(BuiltinDocumentationStatus::Stable),
};

pub(in super::super) const GCP_DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("gcp"), slug: Some("gcp"), summary: "Return or inspect the current session execution pool.",
    description: "`gcp` reads the pool owned by the current RunMat session; the `nocreate` option avoids creating one.",
    keywords: &["parallel", "pool", "current", "gcp", "nocreate", "session"],
    related: &["fetchOutputs", "parfeval", "parpool"], sections: GCP_SECTIONS,
    examples: GCP_EXAMPLES, example_exemption: None, faqs: GCP_FAQS, links: LINKS,
    media: &[], evidence: EVIDENCE, introduced: None, status: Some(BuiltinDocumentationStatus::Stable),
};

pub(in super::super) const COMPOSITE_DOCUMENTATION:BuiltinDocumentation=BuiltinDocumentation{
 title:Some("Composite"),slug:Some("Composite"),summary:"Reserve one value per worker in the current pool.",
 description:"Create a Composite on the caller. Assign entries with braces before reading them or passing them into an spmd block.",
 keywords:&["parallel","Composite","workers"],related:&["parpool","gcp"],
 sections:&[BuiltinDocumentationSection{heading:"Worker selection",paragraphs:&["Use a positive integer for an exact worker count or a two-element vector for an inclusive range. Inf selects the available workers. Closing the pool invalidates its entries."]}],
 examples:&[BuiltinExample{id:"assign-workers",title:"Set two worker values",program:"c = Composite(2); c{1} = 3; c{2} = 7;",display_output:None,compatibility:BuiltinExampleCompatibility::Matlab,harness:BuiltinExampleHarness::Native,fixture:crate::BuiltinExampleFixture::None,requirements:crate::BuiltinExampleRequirements::NONE,verification:BuiltinExampleVerification::Assertions{source:"assert(c{1} == 3 && c{2} == 7);"}}],
 faqs:&[],links:&[],..GCP_DOCUMENTATION
};

pub(in super::super) const POOL_CONSTANT_DOCUMENTATION:BuiltinDocumentation=BuiltinDocumentation{
 title:Some("parallel.pool.Constant"),slug:Some("parallel.pool.Constant"),
 summary:"Read the same data on each worker.",
 description:"Wrap data in a constant before entering an spmd block. Read the Value property on the caller or a worker.",
 keywords:&["parallel","pool","Constant"],related:&["parpool"],
 sections:&[BuiltinDocumentationSection{heading:"Worker data",paragraphs:&["Each worker receives a snapshot of the data. The data constructor accepts values that can travel to a worker. Pass a zero-argument function handle to build a value on first access. The client and each thread worker keep their own result. Composite inputs and cleanup functions remain unsupported."]}],
 examples:&[BuiltinExample{id:"share-array",title:"Read a constant array",program:"c = parallel.pool.Constant([2 3]); x = c.Value;",display_output:None,compatibility:BuiltinExampleCompatibility::Matlab,harness:BuiltinExampleHarness::Native,fixture:crate::BuiltinExampleFixture::None,requirements:crate::BuiltinExampleRequirements::NONE,verification:BuiltinExampleVerification::Assertions{source:"assert(isequal(x,[2 3]));"}}],
 faqs:&[],links:&[],..GCP_DOCUMENTATION
};

pub(in super::super) const BACKGROUND_POOL_DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    title: Some("backgroundPool"), slug: Some("backgroundPool"),
    summary: "Run functions in the background on local threads.",
    description: "Pass the session background pool to parfeval and retrieve the result with fetchOutputs.",
    keywords: &["parallel", "threads"], related: &["parfeval", "parpool", "fetchOutputs"],
    sections: &[BuiltinDocumentationSection {
        heading: "Pool lifetime",
        paragraphs: &["The background pool shares worker capacity with the foreground pool. It stays available when you close the foreground pool. Looking up backgroundPool leaves the current pool unchanged."],
    }],
    examples: &[BuiltinExample {
        id: "background-add", title: "Fetch a sum",
        program: "p = backgroundPool; f = parfeval(p,@plus,1,1,2); result = fetchOutputs(f);",
        display_output: None, compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::Native, fixture: crate::BuiltinExampleFixture::None,
        requirements: crate::BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions { source: "assert(result == 3);" },
    }],
    faqs: &[], links: &[], ..GCP_DOCUMENTATION
};

pub(in super::super) const DATA_QUEUE_DOCUMENTATION:BuiltinDocumentation=BuiltinDocumentation{
        title:Some("parallel.pool.DataQueue"),slug:Some("parallel.pool.DataQueue"),summary:"Create a queue for callbacks on the client.",description:"Create a queue for callbacks on the client.",
        keywords:&["parallel","queues"],related:&["parfeval","backgroundPool"],
        sections:&[BuiltinDocumentationSection{heading:"Local workers",paragraphs:&["Create the queue on the client. Local thread and process workers can send messages to it."]}],
        examples:&[BuiltinExample{id:"data-queue-example",title:"parallel.pool.DataQueue",program:"q=parallel.pool.DataQueue(); n=q.QueueLength;",display_output:None,
        compatibility:BuiltinExampleCompatibility::Matlab,harness:BuiltinExampleHarness::Native,
        fixture:crate::BuiltinExampleFixture::None,requirements:crate::BuiltinExampleRequirements::NONE,
        verification:BuiltinExampleVerification::Assertions{source:"assert(n==0);"}}],
        faqs:&[],links:&[],..GCP_DOCUMENTATION
    };
pub(in super::super) const POLLABLE_QUEUE_DOCUMENTATION:BuiltinDocumentation=BuiltinDocumentation{
        title:Some("parallel.pool.PollableDataQueue"),slug:Some("parallel.pool.PollableDataQueue"),summary:"Create a FIFO queue. Set Destination to \"any\" to allow workers to poll it.",description:"Create a FIFO queue. Set Destination to \"any\" to allow workers to poll it.",
        keywords:&["parallel","queues"],related:&["parfeval","backgroundPool"],
        sections:&[BuiltinDocumentationSection{heading:"Local workers",paragraphs:&["Create the queue on the client. Local thread and process workers can send messages to it."]}],
        examples:&[BuiltinExample{id:"pollable-queue-example",title:"parallel.pool.PollableDataQueue",program:"q=parallel.pool.PollableDataQueue(); send(q,7); x=poll(q);",display_output:None,
        compatibility:BuiltinExampleCompatibility::Matlab,harness:BuiltinExampleHarness::Native,
        fixture:crate::BuiltinExampleFixture::None,requirements:crate::BuiltinExampleRequirements::NONE,
        verification:BuiltinExampleVerification::Assertions{source:"assert(x==7);"}}],
        faqs:&[],links:&[],..GCP_DOCUMENTATION
    };
pub(in super::super) const QUEUE_SEND_DOCUMENTATION:BuiltinDocumentation=BuiltinDocumentation{
        title:Some("send"),slug:Some("send"),summary:"Send one value to a data queue.",description:"Send one value to a data queue.",
        keywords:&["parallel","queues"],related:&["parfeval","backgroundPool"],
        sections:&[BuiltinDocumentationSection{heading:"Local workers",paragraphs:&["Create the queue on the client. Local thread and process workers can send messages to it."]}],
        examples:&[BuiltinExample{id:"queue-send-example",title:"send",program:"q=parallel.pool.PollableDataQueue(); send(q,42);",display_output:None,
        compatibility:BuiltinExampleCompatibility::Matlab,harness:BuiltinExampleHarness::Native,
        fixture:crate::BuiltinExampleFixture::None,requirements:crate::BuiltinExampleRequirements::NONE,
        verification:BuiltinExampleVerification::Assertions{source:"assert(poll(q)==42);"}}],
        faqs:&[],links:&[],..GCP_DOCUMENTATION
    };
pub(in super::super) const QUEUE_POLL_DOCUMENTATION:BuiltinDocumentation=BuiltinDocumentation{
        title:Some("poll"),slug:Some("poll"),summary:"Read the oldest message. The second output distinguishes an empty message from a timeout.",description:"Read the oldest message. The second output distinguishes an empty message from a timeout.",
        keywords:&["parallel","queues"],related:&["parfeval","backgroundPool"],
        sections:&[BuiltinDocumentationSection{heading:"Local workers",paragraphs:&["Create the queue on the client. Local thread and process workers can send messages to it."]}],
        examples:&[BuiltinExample{id:"queue-poll-example",title:"poll",program:"q=parallel.pool.PollableDataQueue(); send(q,[]); [x,received]=poll(q,1);",display_output:None,
        compatibility:BuiltinExampleCompatibility::Matlab,harness:BuiltinExampleHarness::Native,
        fixture:crate::BuiltinExampleFixture::None,requirements:crate::BuiltinExampleRequirements::NONE,
        verification:BuiltinExampleVerification::Assertions{source:"assert(isempty(x) && received);"}}],
        faqs:&[],links:&[],..GCP_DOCUMENTATION
    };
pub(in super::super) const QUEUE_AFTER_EACH_DOCUMENTATION:BuiltinDocumentation=BuiltinDocumentation{
        title:Some("afterEach"),slug:Some("afterEach"),summary:"Call a function for each message delivered on the creator. Delete the listener to stop delivery.",description:"Call a function for each message delivered on the creator. Delete the listener to stop delivery.",
        keywords:&["parallel","queues"],related:&["parfeval","backgroundPool"],
        sections:&[BuiltinDocumentationSection{heading:"Local workers",paragraphs:&["Create the queue on the client. Local thread and process workers can send messages to it."]}],
        examples:&[BuiltinExample{id:"queue-after-each-example",title:"afterEach",program:"q=parallel.pool.DataQueue(); listener=afterEach(q,@disp); send(q,1); delete(listener);",display_output:None,
        compatibility:BuiltinExampleCompatibility::Matlab,harness:BuiltinExampleHarness::Native,
        fixture:crate::BuiltinExampleFixture::None,requirements:crate::BuiltinExampleRequirements::NONE,
        verification:BuiltinExampleVerification::Assertions{source:"assert(q.QueueLength==0);"}}],
        faqs:&[],links:&[],..GCP_DOCUMENTATION
    };

pub(in super::super) const fn store_documentation(
    examples: &'static [BuiltinExample],
    name: &'static str,
    summary: &'static str,
) -> BuiltinDocumentation {
    BuiltinDocumentation{
        title:Some(name),slug:Some(name),summary,
        description:"Local workers share named values with the client for the lifetime of their pool. The client uses the pool’s ValueStore property.",
        keywords:&["parallel","storage"],related:&["parpool","getCurrentWorker"],
        sections:&[BuiltinDocumentationSection{heading:"Pool lifetime",paragraphs:&["On a worker, use getCurrentValueStore(). On the client that call returns an empty double array. Closing the pool removes its entries."]}],
        examples,faqs:&[],links:&[],..GCP_DOCUMENTATION
    }
}
