//! Shared documentation for the durable job catalog entries.
use crate::*;

const SECTIONS: &[BuiltinDocumentationSection] = &[
    BuiltinDocumentationSection { heading: "Wait for a function job", paragraphs: &[
        "`wait(F)` takes a `parallel.Future` scalar or array, such as the result of `parfeval`. It returns after every future in `F` has finished. `wait(F,state)` waits until every future reaches `state`, either `\"finished\"` (the default) or `\"running\"`; a future that has already finished has passed `\"running\"`. `tf = wait(F,state,timeout)` waits at most `timeout` seconds, a real nonnegative scalar that may have a fraction, and returns true if every future reached the state and false otherwise. A future that failed or was cancelled counts as finished: `wait` does not raise its error, and `fetchOutputs` does. For example, `f = parfeval(@pause,0,5); wait(f); f.State` shows `finished`. Neither `wait(j)` nor `wait(F)` sets `ans`.",
        "`wait(j)` returns after the scalar job is terminal, including scheduler failure. `wait(j,'finished')` waits for completed tasks; `tf = wait(j,'finished',timeout)` additionally returns false if the client wait expires. Timeout is nonnegative finite scalar integer seconds; zero checks the current state without waiting for completion. A finished task with a runtime error or a cancelled task still has job State finished. fetchOutputs retains the original error or cancellation. An explicit finished-state wait raises RunMat:wait:JobFailed for a scheduler-failed snapshot. If the issuing progress operation already returned a specific error before that failed snapshot, the wait preserves its identifier, message and source instead of replacing it with the generic status error.",
        "A zero timeout polls one admitted job inspection, returns its finished-state result if ready or false if that inspection remains pending, and releases the inspection future. It never starts a progress waiter and needs no clock or timer. Plain waits and explicit finished-state waits without a timeout use the existing inspection/progress owner, with admitted empty-result storage. These forms support managed finite callers when their issuing host provides the required admitted job services. State names are compared against existing scalar text backing without a temporary allocation.",
        "The current native local-job adapter still requires unrestricted workspace for inspection and progress: its bridge channels, command storage and supervisor protocol buffers are not covered by the waiter-future quote. It rejects a managed finite caller before entering that bridge. This adapter admission gap remains even for zero-timeout or untimed waits; an admitted in-process host can use the finite runtime control path without a platform timer.",
        "A positive timeout uses the session's selected monotonic timing service and the job's existing async inspection/progress owner. Its platform timer registration and control storage do not yet have a complete finite allocation owner, so positive timeouts require unrestricted host allocation. Timeout abandons only this client wait. It does not cancel the job, consume its outputs, manufacture a state transition or discard the issuing result authority. You can wait again or cancel explicitly. Transport, resource-admission and cancellation errors are propagated instead of being converted to false.",
        "Native local scheduler-backed jobs support queued and running states using the issuing durable scheduler's retained events. A prior queued or running transition returns immediately, even after completion or supervisor reopen. A terminal snapshot or an assigned attempt alone does not establish historical running. A zero timeout performs one admitted historical observation and returns whether the state was reached. Untimed and positive-timeout historical waits observe the original journal at the existing local bridge cadence; they do not wait for terminal output delivery or consume outputs. The original request, complete handle and issuing session are validated before exposing history.",
        "Providers without exact retained history, including current remote transports, reject queued/running waits with RunMat:wait:UnsupportedState. A nonzero/untimed observer of a terminal journal that never reached the requested state reports RunMat:wait:StateNotReached; pinned MATLAB failure-case comparison remains required. Old supervisors reject the additive historical-observation command without fabricating an answer; existing protocol operations and persisted journal formats are unchanged. Job arrays, GPUDevice wait dispatch, positive finite-control timeouts, timeout fractions/infinity and full pinned failure/history behavior remain unqualified. The implementation remains incomplete.",
    ] },
    BuiltinDocumentationSection { heading: "Run a function in a local job", paragraphs: &[
        "Create a selector with `c = parcluster()` or `parcluster('Processes')`, submit `j = batch(c,@myFunction,N,{arguments})`, call `wait(j)`, then retrieve `data = fetchOutputs(j)`. The result is a 1-by-N cell array. `cancel(j)` requests cancellation through the existing supervisor. `j.State` queries that supervisor. Completed tasks, including tasks with runtime errors and cancelled tasks, expose the job state `finished`; scheduler failures expose `failed`. Fetching outputs preserves the original worker error or cancellation.",
        "Function arguments expand in MATLAB linear order, like C{:}. For example, `batch(@f,1,{1 2;3 4})` calls `f(1,3,2,4)`. Nested cells remain individual arguments; `batch(@f,1,{{7,9}})` passes one cell array to f.",
        "The function argument also accepts a character vector or nonmissing string scalar, for example `j = batch('plus',1,{2,3})` or `j = batch(c,\"size\",2,{[1 2 3]})`. Supply the function name without a file extension or @ prefix. The current caller resolves it to an existing exact selected function body or catalog builtin before submission; workers execute the captured target and do not look up that text on an ambient path. Unresolved names, expressions and malformed text are rejected before submitting work. Loading a previously unselected function from a path remains unsupported.",
        "Supply one `Profile` option or an explicit cluster. For example, `batch(@plus,1,{2,3},Profile=\"local\")` uses the local supervisor. A remote name uses the authenticated project transport selected by `parcluster`. RunMat validates the arguments and retains the callable and its inputs before resolving a profile.",
        "Submission captures the selected executable, callable, arguments, environment and source authority through the same admission path as parfeval. Local jobs use the native process supervisor independently of the interactive pool. parcluster does not create a pool or start a job. Each selector and result handle belongs to its issuing execution session. `c.Jobs` lists the jobs in the local supervisor's job store, oldest first, as an N-by-1 cell of job objects, including jobs that earlier sessions submitted; a job that ran another session's program reports its State and errors, and its outputs are fetched in the session that submitted it. In the browser, function jobs run on the session's browser worker and `c.Jobs` lists the jobs this session submitted; Script and expression jobs, CurrentFolder, EnvironmentVariables, AdditionalPaths, AutoAddClientPath and Pool need a native local worker.",
    ] },
    BuiltinDocumentationSection { heading: "Configure a local cluster", paragraphs: &[
        "Set `NumWorkers`, `NumThreads`, `PreferredPoolNumWorkers` and `JobStorageLocation` on a local cluster object, then save them with `saveProfile(c)` or `saveAsProfile(c,name)`. Each set marks the cluster `Modified` until it is saved. `parcluster(name)` applies a saved profile's values.",
        "`NumThreads` is a positive integer no larger than the threads one worker of the host can use. Every job the cluster submits through `batch` or `submit`, and every worker of a pool that `parpool(c)` opens, starts with that many computational threads, so `maxNumCompThreads` on the worker returns it. In the browser one worker has one thread, so `NumThreads` accepts only 1.",
        "`PreferredPoolNumWorkers` is a positive integer. `parpool(c)` starts `min(c.PreferredPoolNumWorkers, c.NumWorkers)` workers and `parpool(c,n)` starts `n`, which cannot exceed `NumWorkers`. Until you set it, `PreferredPoolNumWorkers` follows `NumWorkers`.",
        "`JobStorageLocation` is an absolute folder. Jobs that the cluster submits go to the job store in that folder, `c.Jobs` lists that store's jobs, and the store and its supervisor start on first use. Each folder is a separate store, so jobs submitted with one location do not appear in another location's `Jobs`. The browser keeps jobs in the session and has no storage folder, so setting `JobStorageLocation` there raises `RunMat:parcluster:JobStorageUnavailable`.",
    ] },
    BuiltinDocumentationSection { heading: "Attach files to a local native job", paragraphs: &[
        "Use `AttachedFiles` to select files or folders from your pinned project inputs for a retained native function job or an explicitly selected native Script job. Pass a scalar text path, string vector, or cell vector, and use `/` in portable project paths. Combine the option with a local `Profile` or an explicit local cluster. The worker receives a private copy of the selected versions. Use `getAttachedFilesFolder` inside the job to locate those copies.",
        "An isolated Script can open its staged attachments for reading and inspect their folders. This grant lasts only for that job attempt. It does not permit writes, access to other worker files, or direct access by native libraries.",
        "The current inline transport accepts up to 64 selected paths, 256 file and folder entries including descendants, and 4 MiB of attachment contents. This payload limit is separate from Script source and workspace limits. RunMat rejects overlapping destinations, missing pinned inputs and names it cannot stage portably. Remote jobs and streamed attachments require separate support.",
        "For a retained function job or a native Script job, attach `taskStartup.m` or `taskFinish.m` explicitly, with at most one file per hook and 1 MiB of combined hook source. RunMat rejects attached folders that contain a task hook.",
        "Each task hook takes one task argument. Startup runs before the function or script. Finish runs after the function or script succeeds and its results pass validation. The hooks and the job code see the same task in `getCurrentTask()`. Finish is skipped after a failure or cancellation. A Script job's hooks run in their own function workspace; they share global variables with the script, not its workspace variables.",
        "A local job looks for each hook in `AttachedFiles` first, then in the `AdditionalPaths` folders in the order given, then in the installation's `toolbox/parallel/user` folder (under `matlabroot`). The first folder that holds `taskStartup.m` supplies startup, and the first that holds `taskFinish.m` supplies finish, so the two hooks can come from different folders. A relative `AdditionalPaths` folder is resolved against the job's `CurrentFolder`. The client reads these hooks when it submits the job, from the file system the local worker shares, and the worker runs exactly that code; editing a hook file after submission does not change a submitted job. Function jobs, Script and expression jobs, and the tasks of a `createJob` job all use this search; a `createJob` job has no `AttachedFiles` or `AdditionalPaths`, so its tasks use the installation folder. The combined source of the hooks found this way is limited to 1 MiB.",
    ] },
    BuiltinDocumentationSection { heading: "Submit to a remote cluster", paragraphs: &[
        "In the native CLI, run from a resolved frozen project, sign in and select the remote project using the ordinary CLI configuration, then use `c = parcluster('engineering')` with the cluster's name. Submit `j = batch(c,@myFunction,N,{arguments})`, call `wait(j)` and read `data = fetchOutputs(j)`. `j.RunID` is the Server run ID. This explicit remote form currently supports CPU-only selected callable graphs on the default queue with one driver allocation and no additional pool workers.",
        "Remote selection retains the authenticated Server, project and resolved cluster identity. Submission shares the CLI's signed endpoint admission, optional RUNMAT_TRUST_IDENTITY pin, encryption, run-key storage, cancellation and validated result download. It does not create another scheduler. The selected callable's exact executable/capture graph is transferred; typed results and failures are reconstructed only under its issuing source receipt.",
        "The host captures project-only runtime policy from the explicit frozen manifest document at project installation and binds its canonical digest to that program revision. A missing policy, changed policy for the same revision, language-policy mismatch or incompatible foreign authority is rejected. Merged user settings and worker filesystem configuration do not substitute for that policy. Saved-run result access retains the ordinary CLI checks against the active Server and project. If you change either, restore the issuing selection before fetching.",
        "Remote State reads await the actual scheduler. wait blocks without blocking the async executor; cancel sends the normal authenticated run cancellation. Interrupting a remote wait stops that client wait and leaves the run's scheduler disposition unchanged. A later wait/fetch in the issuing session can retry a transport read. Results and console output are validated before publication, and repeated fetches reuse the retained completion.",
    ] },
    BuiltinDocumentationSection { heading: "Job folder, environment and path", paragraphs: &[
        "A local job (Script, expression or Function) runs on a worker with the same file, environment and random-number access as the client. It starts in the client's current folder. `CurrentFolder=F` starts it in folder `F` instead; a relative `F` is resolved against the client's current folder, and `'.'` keeps the folder local workers start in. `cd` inside the job changes only the job's folder. A folder that does not exist fails the job.",
        "The job receives a copy of the client's environment variables. `EnvironmentVariables` names variables to copy as a character vector, string array or cell array of character vectors; names that are not set on the client are not copied. `setenv` inside the job does not change the client.",
        "The job's path is the client's path, including folders added with `addpath`. `AdditionalPaths` adds folders ahead of it. `AutoAddClientPath=false` leaves the client's path out, so only `AdditionalPaths` and the built-in functions are visible. These four options apply to local jobs; a remote Function job rejects them.",
        "A Script or expression job can call the user functions it names. At submission the client finds each function on the job's path (the job's folder, `AdditionalPaths`, then the client's path) and sends its code with the job, together with the functions that function calls, the way a Function job sends its function. A function the client has already called does not take the place of the job's copy: if the job's folder holds another file with the same name, the job uses that file. A name the job's path does not reach fails on the worker with an undefined-function error.",
        "`CaptureDiary` (default true) keeps the job's Command Window output in the supervisor's console journal; `diary(job)` displays it and `diary(job, filename)` appends it to a file. With `CaptureDiary=false` the job keeps no journal. `AutoAttachFiles` and `SpmdEnabled` accept logical scalars; local workers read the client's files directly.",
        "`Pool` is the number of workers in a parallel pool for the job's `parfor` and `spmd`: a nonnegative integer, or a `[min max]` range, up to 2000. The pool needs `N` workers in addition to the worker that runs the job, so the cluster needs at least `N+1` workers; otherwise `batch` fails with `RunMat:batch:InsufficientWorkers`. With the default `0` the job runs on one worker. With `Pool` greater than 0 the job's worker opens a pool before the job starts, as large as possible in the range, and the job's `parfor`, `spmd` and `parfeval` run on that pool, including `parfor` bodies that call functions on the job's path. A `[0 max]` range on a cluster with no spare worker runs the job without a pool. `Pool` needs a native local cluster; in the browser `batch` refuses it with `RunMat:batch:UnsupportedSignature`. `Workspace` applies to Script and expression jobs only.",
    ] },
    BuiltinDocumentationSection { heading: "Current limits", paragraphs: &[
        concat!(
            "Run a script with `j = batch('myScript')` or `j = batch(c,'myScript')`, and run code text with `j = batch('y = x + 1;')`. Text that names a script on the search path runs that script; any other text runs as an expression. Both forms run on the local Processes cluster through the same durable supervisor as function jobs, in the CLI and in RunMat Desktop. By default the job receives a copy of the caller's workspace. `Workspace=S` replaces it with the fields of the scalar structure `S`. `Profile` may name `local` or `Processes`. `AttachedFiles` works as for function jobs. Job and Task variables are not copied.",
            "After `wait(j)`, `load(j)` copies the job's workspace variables into the current workspace, `S = load(j)` returns them as a structure, and `load(j,'a','b')` selects names. An error in the script makes `wait` and `load` report the original worker error. Script and expression jobs run on local clusters only; remote clusters accept function jobs. In the browser, Script and expression jobs are not yet available in this release: `batch` with Script or expression text reports `RunMat:batch:UnsupportedSignature`, and function jobs run as usual.",
        ),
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

pub(super) const fn for_entry(name: &'static str, summary: &'static str) -> BuiltinDocumentation {
    BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some(name),
        slug: Some(name),
        summary,
        description: summary,
        keywords: &["parallel", "cluster", "batch", "job"],
        related: &["batch", "parcluster", "wait", "fetchOutputs", "cancel"],
        sections: SECTIONS,
        examples: EXAMPLES,
        example_exemption: None,
        faqs: &[],
        links: &[BuiltinDocumentationLink {
            label: "MATLAB R2026a job wait",
            target: BuiltinDocumentationLinkTarget::External(
                "https://www.mathworks.com/help/releases/R2026a/parallel-computing/parallel.job.wait.html",
            ),
        }, BuiltinDocumentationLink {
            label: "MATLAB future wait",
            target: BuiltinDocumentationLinkTarget::External(
                "https://www.mathworks.com/help/matlab/ref/parallel.future.wait.html",
            ),
        }],
        media: &[],
        evidence: BuiltinDocumentationEvidence {
            implementation: &[BuiltinDocumentationLink {
                label: "Local batch adapter",
                target: BuiltinDocumentationLinkTarget::Source(
                    "https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/parallel/cluster.rs",
                ),
            }],
            verification: &[BuiltinEvidenceReference {
                kind: BuiltinEvidenceKind::IntegrationTest,
                label: "Batch job lifecycle regressions",
                location: "crates/runmat-cli/tests/parallel_execution.rs",
            }],
            notes: &["Selected job checkpoint; the full batch API and qualification remain incomplete."],
        },
        introduced: Some("0.7.3"),
        status: Some(BuiltinDocumentationStatus::Partial),
    }
}
