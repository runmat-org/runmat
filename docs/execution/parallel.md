# Parallel Execution

RunMat supports `parfor`, process and browser worker pools, and asynchronous function execution through the Parallel Computing Toolbox-compatible APIs. The compiler analyzes each `parfor` before execution, assigns every referenced value a parallel role, and records the resulting contract in the executable artifact.

## Create and Inspect a Pool

`parpool` creates a pool or returns the compatible pool already owned by the current session:

```matlab
pool = parpool();             % use the host's automatic worker count
pool = parpool(4);            % request four workers
pool = parpool("processes", 4);
pool = parpool("processes", [2 8]); % largest supported size in this range
```

The available backend depends on the host. Native CLI and Desktop sessions use isolated local processes. The web runtime uses browser workers when the browser host provides them. Cluster execution installs a remote pool for work admitted to customer-managed or hosted nodes. A host rejects a pool kind or worker count that it cannot provide.

Worker ranges contain two ordered positive integers. The native adapter chooses the smaller of the requested maximum and its configured process-pool capacity. If that count is below the requested minimum, the call fails without resizing the pool. The serial adapter can satisfy a range containing one worker. Other adapters must implement capacity selection to accept a multi-size range; a singleton range uses their existing exact-count operation. Selection reuses the existing pool lifecycle, including generation retirement on resize.

The [R2026a reference](https://www.mathworks.com/help/releases/R2026a/parallel-computing/parpool.html) also documents cluster-object resources, arbitrary profile names, thread pools, and name-value options. Those forms remain unsupported in this interface and report errors. Pool ranges do not add those capabilities.

### Read the Startup Mode

Use `batchStartupOptionUsed` to detect a session started with `runmat -batch`:

```sh
runmat -batch "if batchStartupOptionUsed, disp('Running without prompts'); end"
```

The option runs a statement once and returns a nonzero exit status on failure. Terminal input and input dialogs are unavailable in this mode. A regular file run, piped script, or scheduled `batch` job does not set this flag. See the [R2026a reference](https://www.mathworks.com/help/releases/R2026a/matlab/ref/batchstartupoptionused.html).

### Show Scheduler Diagnostics

Install a handler when you want to read diagnostics from client-side scheduler hooks:

```matlab
setSchedulerMessageHandler(@disp);
dctSchedulerMessage(4, 'Prepared job %d.', 17);
```

The handler receives the formatted message as a character row. It stays with the current session. RunMat delivers every accepted level when a handler is installed and leaves the console unchanged when there is no handler.

### Session Network Settings

[`pctconfig`](https://www.mathworks.com/help/releases/R2026a/parallel-computing/pctconfig.html) sets the host name that peers use to reach this session and the port range for the session's listening ports. `config = pctconfig()` returns a structure with fields `portrange` and `hostname`. A new session starts with `portrange` 0 (ephemeral ports) and `hostname` set to this machine's host name.

```matlab
pctconfig('hostname', 'fdm4', 'portrange', [21000 22000]);
config = pctconfig();
```

Properties can be given as name-value pairs, `Name=Value` syntax, a scalar structure, or a cell array of names followed by a cell array of values. `portrange` is `[minport maxport]` with `1 <= minport <= maxport <= 65535`, or 0. `hostname` is a short host name, a fully qualified domain name, or an IP address. RunMat validates every supplied value before changing either setting.

The settings belong to the session and do not persist. Each worker has its own; call `pctconfig` in a worker's `taskStartup` file to set the worker's range. A native host that opens a listening port for the session binds a port in `portrange` and advertises `hostname` with that port. Local process pools talk to their workers over process pipes, and remote workers that join through the relay connect outward, so these paths open no listening port and run the same under any settings. In the browser, `pctconfig()` reports `portrange` 0 and an empty `hostname`, and changing a setting raises `RunMat:pctconfig:UnavailableInBrowser`.

Use `gcp` to inspect the session pool:

```matlab
pool = gcp();                 % create an automatic pool when needed
pool = gcp("nocreate");      % return [] when no pool exists
```

Calling `delete(pool)` closes the pool and cancels unfinished child work. A later `parpool` call creates a new pool generation; handles from the closed generation are invalid.

## Run a `parfor` Loop

```matlab
pool = parpool(4);
values = zeros(1, 100);
total = 0;

parfor index = 1:100
  values(index) = expensiveCalculation(index);
  total = total + values(index);
end
```

The compiler classifies the loop variable and each value used by the body as loop, broadcast, sliced, reduction, temporary, or private state. Sliced assignments must use one consistent loop-indexed dimension. RunMat also recognizes constant affine offsets such as `values(index + offset)` when `offset` is a transferable broadcast scalar. Supported reductions use a single consistent reduction operator.

The compiled region contains its exact bytecode boundaries, frame slots, variable roles, effects, capabilities, and transfer requirements. Workers receive that region identity and its captured values; they do not reparse source or resolve functions against an ambient path.

RunMat divides the iteration space into deterministic bounded chunks and schedules those chunks across the admitted workers. Results are assembled by logical iteration order, so completion order does not change sliced outputs or reduction order. Deterministic random loops receive one reserved random stream per logical iteration and produce the same result when the worker count or completion order changes.

An optional worker limit applies to one loop:

```matlab
parfor (index = 1:100, 2)
  values(index) = expensiveCalculation(index);
end
```

Use a limit of zero to run the same analyzed loop serially in the coordinating process:

```matlab
parfor (index = 1:100, 0)
  values(index) = expensiveCalculation(index);
end
```

The serial path uses the same region contract and result semantics. It is useful when debugging or when a host cannot admit parallel workers.

Nested parallel regions, suspension, loop-control escape, ambiguous sliced writes, iteration-variable escape, and inconsistent reductions are rejected during analysis. A structurally valid loop can still be ineligible for worker placement when a captured value cannot cross the selected worker boundary or the body requires an effect that cannot run safely on a worker. In that case, RunMat executes the analyzed region through its serial correctness path instead of weakening its transfer or effect contract.

Cancellation, failed input transfers, and errors preparing reduction values are reported with their original runtime cause. These failures do not trigger serial execution of the loop. Already submitted tasks are canceled if a later submission fails or the coordinating execution is dropped.

## Schedule Functions

Function jobs can select a profile through the same session owner as
`parcluster`:

```matlab
job = batch(@plus,1,{2,3},'Profile','Processes');
job = batch('plus',1,{2,3},Profile="local");
wait(job);
outputs = fetchOutputs(job);
```

A remote profile requires an authenticated project transport. Supply one
`Profile` option or an explicit cluster. Omitting both uses the selected
session's local job service.

### Run startup and finish hooks

For a local function job in a project with pinned inputs, pass the hook
files in `AttachedFiles`:

```matlab
job = batch(@analyze, 1, {sample}, ...
    'AttachedFiles', {'workers/taskStartup.m', 'workers/taskFinish.m'});
wait(job);
results = fetchOutputs(job);
```

Define `function taskStartup(task)` or `function taskFinish(task)` in the
matching file. RunMat captures one or both files from the selected project
before submission. Startup runs before the function. Finish runs after the
function succeeds and its outputs pass validation. Both receive the same
task that the function sees through `getCurrentTask()`.

Pass a text scalar, string vector, or cell vector of text paths. Use project
paths with `/` separators. Attach a hook file directly or attach the folder
that contains it. Only immediate children of a listed folder are hook
candidates; deeper descendants are copied as data. RunMat rejects multiple
candidates for the same hook. A same-named file elsewhere in the project
snapshot does not become a hook. RunMat does not run task hooks for remote
jobs, and it skips finish when the function or script fails or is cancelled.

[MATLAB R2026a](https://www.mathworks.com/help/releases/R2026a/parallel-computing/share-code-with-the-workers.html)
looks for each task hook in `AttachedFiles`, then `AdditionalPaths`, then
the worker installation. A local job follows the same order:

1. `AttachedFiles`, as described above.
2. The `AdditionalPaths` folders, in the order given. A relative folder is
   resolved against the job's `CurrentFolder`.
3. The installation's `toolbox/parallel/user` folder under `matlabroot`.

The first folder that holds `taskStartup.m` supplies startup, and the
first that holds `taskFinish.m` supplies finish, so the two hooks can come
from different tiers:

```matlab
job = batch(@analyze, 1, {sample}, ...
    'AdditionalPaths', {'/shared/hooks', '/shared/lib'});
```

Function jobs, Script and expression jobs, and the tasks of a `createJob`
job use this search. A `createJob` job has no `AttachedFiles` or
`AdditionalPaths`, so its tasks use the installation folder. A local
worker shares the client's file system, so the client reads the hooks from
`AdditionalPaths` and the installation folder when it submits the job, and
the worker runs exactly that code. Editing a hook file after submission does
not change a submitted job. The hooks found this way are limited to 1 MiB of
combined source. The browser has no worker file system or installation
folder; browser jobs run no hooks from these tiers.

The native retained Graph worker checks the complete attached manifest at
each hook phase. A missing hook in that validated manifest ends the current
attached-only search. A missing, partial, or wrong-attempt receipt cannot
establish absence. The worker passes the selected hook's original source to
the compiler; it does not reopen its staged destination.
For a retained local Graph job without attachments, the worker verifies the
original durable job and exact staged attempt before recording the first
tier as empty. This decision has no filesystem root and does not grant
`getAttachedFilesFolder` access.

An embedding host that keeps worker files apart from the client can supply
its own `AdditionalPaths` tier instead. A trusted Linux embedding host can
capture pre-opened directories under
the live local supervisor profile. The durable Graph request can record
the selected grant IDs in order without storing their filesystem paths.
Adoption checks the same live issuer, request, job and immutable attempt.
Restarting the host does not reconstruct grants from the record.
Kernel-confined reads on a `nodev` mount reject symlinks and nested mounts;
the provider never reopens a root by name. Only a certified miss advances
the search. This descriptor backend is Linux-only; stock local jobs on
Linux, macOS and Windows use the submission-time search described above.

On Linux, the selected supervisor delivers the original descriptors to
the assigned detached Graph driver with a private, one-shot startup
exchange. The driver verifies the retained job and attempt before it
accepts release, then relays the same ticket and descriptors to its exact
worker without renewing the deadline. Both hops check the original
process peers and ordered directory identities. Received descriptors
are close-on-exec. A lost release acknowledgement stays uncertain until
the existing attempt lease and completion records resolve it.

The selected hook loader can capture `taskStartup.m` or `taskFinish.m`
directly from an approved directory after a certified `AttachedFiles`
miss. The detached Linux Graph worker binds the received handles to the
original job, assignment, and cancellation scope and retains them until
the hook phases end. With the existing unrestricted compiler policy,
it compiles and runs the captured bytes without looking up the file again.
It does not install the directories on the task's search path or give the
shared-directory hook ordinary filesystem access. The source loader can
charge the opened handle and the exact UTF-8 source buffer under a managed
Runtime, but finite worker hook compilation remains unsupported.

For these descriptor grants, general relative `.m` calls and data lookup
still need to use the selected worker provider, and retaining `fopen`
handles requires per-session accounting. A directory name in task input
does not grant access.

Selected file Script jobs use the explicit native host described below.
Expression jobs remain pending. A reopened worker receives frozen inputs and
an independent workspace; it cannot use the original caller's live frame.

The Graph V15 protocol prerequisite assigns separate named-workspace input and
result roles to an admitted primary Script product. It reuses the existing
value graph and does not transfer caller mutation authority. This protocol is
not an advertised default execution capability: ordinary producers and
default worker dispatch refuse script-workspace execution. The opt-in host
boundary below is separate from public batch admission. V10–V14 callable and
region contracts keep their existing
wire meanings. Core has a data-only selected-file freeze prerequisite: the
shared `run` chooser issues the original immutable file text, content digest
and session source lease. Core compiles that text and snapshots a retained
named read view without publishing caller definitions or installing a foreign
host. This synchronous callback requires unbounded control storage and creates
no callable result receipt or submit-ready job. Protocol names are lossless
bounded text; the worker independently applies the pinned source language's
identifier and keyword rules before binding them.

The selected script capture has a separate named-result receipt. It checks the
original caller before decoding, validates field names with the selected
language's lexer/parser and identifier limits, and refuses positional output
fetch. Decoded named fields retain their existing rooted Struct owner and can
feed the normal whole-workspace completion transaction only with a separately
issued current target. The named decoder does not expose a language `load`
operation. Existing callable worker entrypoints refuse V15 without the
explicit selected-host admission below.

An opt-in VM preparation boundary accepts a nonserialized selected-host Script
admission, fenced to the original host Runtime and exact primary bytes. The
default entrypoints still refuse Script roots. The opt-in path creates a fresh
worker Runtime, Base projection and lifecycle scope. Inputs come from the
immutable graph; the interpreter publishes its actual staged effects through
the existing terminal owner, and the worker snapshots and validates one named
V15 result before draining and closing its workspace. Native child scopes use
the selected host's existing task driver with a distinct task owner.

Worker forks retain cancellation, numerical restrictions and compute/resource
owners. They do not inherit caller globals, classes, source/program services,
preferences, presenters, network handles or mutable working-directory owners.
Explicit selected local permissions retain their original verified issuers and
provider; the worker owns a separate directory snapshot. Missing selected local
permission refuses ambient filesystem/environment fallback. Selected-foreign
Script lifecycles remain unsupported at this boundary. A selected host can
explicitly attach its existing `PortableConsoleHost` to Script admission. The
subgrant checks original Runtime/program, captured limits, live retention and
owner identity. The worker uses that same capture and sink; the host still
seals it once after execution and cleanup. Generic caller presenters are never
inherited. Assigned Script requests additionally require the existing durable
attempt owner's grant and verified private staged launch. Wire job IDs and
placement fields alone do not issue that authority. Public submission,
ordinary scheduler selection and default worker capability advertising remain
closed. The explicitly selected path requires matching native qualification.

Archive admission can issue a `ValidatedV15ScriptTarget` for host-local
validation. Its opaque `GraphTarget` label hashes the exact primary unit and
artifact under a Script-role domain. It selects no semantic function or
ordinal. Existing callable labels, serialization and identity domains remain
unchanged; the full request digest still binds named inputs, controls and
result role. This helper does not enable public scheduler selection or direct
program execution.

The local supervisor has a private selected-host Script admission path. It
requires an original scheduler task and an actual `NativeExecutionConfig`
with both V15 Script and process-isolation capabilities. It reuses Graph
preparation, the existing durable request envelope, content identity and
scheduler admission. Ordinary Graph ingress refuses Script roots, including
the historical task-free route, which could persist a Script but could not
execute it. Stored Script validation checks the complete V15 product and exact
original task; it does not issue execution authority. A nonserialized grant
borrows the physical attempt lease and checks the persisted full batch digest,
immutable assignment, exact selected configuration and pending revocation.
Staging checks this seal and the optional pinned-data manifest before adding the
lease-owned job ID. The child verifies the existing private launch's stored
digest, length, assignment and resource linkage, and checks the manifest again
before materializing files. The durable batch and staged Graph digests cover
different envelopes; both bind the attachments when present. The worker passes
the verified Script receipt, original console host and optional data receipt
into the opted-in VM preparation. Only the isolated Script workspace gets the
attachment view for that exact job and assignment. Plain Script submissions
leave the optional attachment field absent.

The caller-side durable receipt has a separate private Script result role and
rooted named cache. Its poll reuses the existing output cursor and adopted
terminal response. Every read checks the original issuing context, including
cache hits; positional fetch refuses this role without changing either cache.
Caller-local decode refusal leaves the durable result available for retry.
Named data carries no caller-frame mutation authority: a later load must supply
its own current completion target. Retention and alias inspection use the
existing durable receipt owner. The local bridge still refuses finite transport
storage and cancellation before exchange. The invocation's existing selected
admission port can request a real Core freeze from an issued file witness and
retained caller read view. Hosts without that callback refuse it. The returned
opaque capture pairs the immutable snapshot with its original named receipt;
only the issuing Runtime can release that pair. The consuming `materialize`
method reuses Graph's canonical builder with zero positional outputs. Environment
and console controls are frozen through the existing invocation projections
after the Core issuer check; later caller changes cannot rewrite them. V15 stays
selected when controls require V14. The selected host attaches its project-only
policy through the existing digest-bound policy owner before assignment.
Materialization supplies no worker or submission permission and adds no
serializer.

A host-only native constructor can select an exact frozen supervisor profile
that grants both Script V15 and process isolation. Its bridge reuses that client
for submission, output, cancellation and results. Default and ambient clients do
not opt in; generic Graph submission still refuses Script even on a selected
client. The existing private IPC checks the profile identity, token and local
peer before the server's config-issued admission dispatches Script through the
existing durable owner. The incoming role selects a handler and grants no
permission. The server authorizes the opted-in profile, not an in-memory client
marker or a serialized claim of Core source authority.

The private caller entry consumes the opaque producer, applies an explicitly
supplied project-only policy when present, and keeps the original result receipt
on the caller thread. Once a job is accepted, that receipt remains retained even
if the caller fence or cancellation changes before the reply is consumed.
Idempotency cannot substitute a fresh selected issuance. Ordinary batch admission
and default advertisements remain closed. The native profile fixture exercises
real private IPC duplicate acceptance without launching another worker; the
named-cache fixture uses a synthetic receipt.

Native embedders can explicitly construct `SelectedNativeScriptController`
with their `RunMatSession`, an opted-in `LocalSupervisorConfig`, and the selected
project's frozen policy when applicable. Its `submit` method uses Core's existing
file chooser, original file provenance, current function generation and retained
base-workspace read view. Its `load` method waits through the existing job output
cursor and applies the original named receipt to a fresh caller completion
target. The next compilation reconciles binding metadata from that canonical
workspace. Replacing the session's execution service revokes controller access.
The controller adds no worker launcher, future lifecycle or transport.

The controller now submits through a default-refusing Runtime service boundary.
It transfers a consuming `SelectedScriptSubmission`, implemented by the existing
VM opaque capture. The selected native service chooses its real target and
materializes the paired request and original receipt together. It rechecks the
issuer, V15 Script role, zero positional output contract and selected project
policy before durable admission. The frozen project policy belongs to that
explicitly selected service. Ordinary services do not acquire Script support
from a serialized role or caller-provided graph. Named polling uses the same
service and original durable receipt.

The existing `supervisor_process_conformance` fixture now includes a fresh Core
file capture, selected authenticated submission, an actual stdio worker process,
durable terminal adoption and original-caller load. It checks snapshot inputs
after caller and source changes, new names in subsequent statements, positional
fetch refusal and foreign-caller refusal. These source assertions require native
process qualification; the earlier in-process and synthetic fixtures alone do
not prove this route.

Normal CLI and GUI sessions still install the unselected native service. The
explicit controller's service also admits `batch(script)` and
`batch(localCluster,script)` from a publishing caller, with a local/Processes
`Profile` option when no cluster argument is supplied. Core uses the same
selected-file freeze helper for host and language calls. Its source service
retains the actual caller's generation and epoch before source selection and
checks both afterward. The original workspace service must remain active and
effect-authorized across that await.

On this selected native path, `batch(script,'AttachedFiles',paths)` captures
ordinary files or directory trees from the same pinned project. You can
combine it with the explicit local-cluster form or with a local `Profile`,
and with `Workspace`. The worker stages the exact captured bytes in attempt
scratch. Call `getAttachedFilesFolder()` for its root or pass a suffix to
look up an explicitly attached file or folder. To read a child of an
attached directory, join its relative path to the returned directory.

The existing inline retained payload admits up to 64 selected paths, 256
entries including folder descendants, and 4 MiB of attachment bytes. These
bounds apply to the attachment manifest and are independent of Script source
and named workspace admission. Larger payloads require an artifact-backed
transport. The selected pinned provider already exposes exact file sizes,
paginated inventory, and immutable version range reads; a future transport
can use those to publish verified content to the existing attempt artifact
owner without embedding file contents in the job request. Script jobs do
not admit executable task hooks.

Publishing VM frames return a retained read-only view through their exact
delegate, after their existing context, lifecycle and detach checks. The view
does not retain a lower Base mutation issuer. Isolated frames return no view;
the implementation never substitutes the session Base for their locals.
Script inputs omit top-level typed Job and Task variables, as the pinned
[`batch` reference](https://www.mathworks.com/help/releases/R2026a/parallel-computing/batch.html)
requires. Nested handles and unrelated unsupported values retain their normal
serialization errors. The general named codec and worker-result codec do not
apply this input-only exclusion.

The ordinary `load` owner dispatches Job arguments to the issuing service and
keeps its filename path unchanged. An unfinished job raises
`RunMat:load:JobNotFinished`; failed jobs preserve their original error.
`S = load(job)` returns the rooted named Struct without caller writes.
`load(job)` merges through the current caller's guarded whole-workspace
completion port. Exact names in `load(job,'name1','name2',...)` restrict either
form to those fields. Missing names reject before any caller write, and repeated
names select one field. Statement selection borrows the original rooted values
through one completion transaction; it does not create a second value store.
Terminal console draining uses the existing output waiter;
the operation does not wait for an unfinished job. The native process fixture
includes these language calls and a subsequent job that observes prior Job
variables were excluded, plus failed-job load without partial publication.
These assertions still require native qualification.

The full MATLAB forms remain incomplete. Default isolated caller capture and
isolated caller completion,
expressions, job wildcard/regular-expression selection, other batch
options, saved profiles, global and task-hook compatibility, streamed attachments,
and remote Script execution remain pending. Default worker V15 advertisement
is unchanged. The host controller's separate explicit wait-and-load method
does not replace the terminal-only language `load` contract.

The selected service accepts `batch(script,'Workspace',S)` with a scalar struct.
Its fields replace the default client inputs; they are not merged with caller
variables. One local `Profile` option and one `AttachedFiles` option can
accompany it in any order.
Repeated options remain explicitly unsupported. The original argument is rooted
and its container, activation, binding and data-leaf snapshot completes before
the file chooser awaits. Immutable exception metadata alone retains its existing
deferred encoding against final selected source ordinals. The prepared owner
supplies both graph fields and dense compiler input
names from one canonical projection. Top-level Job/Task exclusion applies to the
supplied fields too. No temporary Base or copied Value map is created.

An isolated function can submit explicit inputs only under its actual live
dispatch workspace service, current selected source generation/epoch and an
already admitted host. This path never requests a caller read view or falls back
to Base. A missing, retired or mismatched authority refuses before submission.
Without an explicit Workspace, isolated caller capture remains unsupported.
Script capture honors the selected Runtime's dynamic-source execution flag,
using the same check and disabled-policy reason as `run`. It checks before
capturing values or choosing source, then again after source selection awaits.
The process fixture includes override, exclusion of unrelated nonportable caller
values, mutation after submission and an admitted function caller; these source
assertions require native qualification.

`parfeval` schedules one function invocation and returns a future:

```matlab
future = parfeval(pool, @calculate, 1, input);
result = fetchOutputs(future);
```

### Attach pinned files to a native process pool

Open a new local process pool with
`pool = parpool('Processes',2,'AttachedFiles',{'data.bin','tables'})` while
running with pinned project inputs. Inside a pool task, call
`getAttachedFilesFolder('data.bin')` for the staged file. When attaching a
directory, look up the directory name and join the relative path of its child.
The compiler still selects executable code through the program's normal source
and dependency rules.

The process pool registers scheduler slots and launches a fresh worker for each
attempt. Pool creation and explicit resizing verify the immutable attachment
manifest for the selected pool generation before returning the handle. Each
assigned process verifies the same manifest through its private launch grant,
stages a fresh copy in attempt scratch, and exposes the receipt only in that
assignment. Closing the pool retires its selection. Running attempts keep their
own scratch until their process trees retire. This route does not grant a pool
task a durable job identity.

The native pool accepts up to 64 paths and 256 entries including descendants.
It copies each file from the selected pinned version in parts of at most
256 KiB and records the exact snapshot, source path, version, length and
content digest in the manifest. The configured object size and worker scratch
limit the bytes staged. Worker copies use the existing session object store
and a bounded buffer. Native durable batch attachments still use their inline
payload limits. The pool does not add attached directories to the worker
search path. Remote and Browser pools and live `addAttachedFiles` or
`updateAttachedFiles` remain unsupported.

Omit the pool to use the current or automatic pool:

```matlab
future = parfeval(@calculate, 1, input);
```

The numeric argument after the function handle is its requested output count. Multiple outputs remain distinct through scheduling and transfer:

```matlab
future = parfeval(pool, @minAndMax, 2, values);
[minimumValue, maximumValue] = fetchOutputs(future);
```

`parfevalOnAll` schedules the invocation once per worker and returns one aggregate future. `fetchNext` selects the next completed unread future and returns its one-based index followed by the function outputs:

```matlab
futures(1) = parfeval(pool, @calculate, 1, firstInput);
futures(2) = parfeval(pool, @calculate, 1, secondInput);

[index, result] = fetchNext(futures);
```

For an array of futures, `fetchOutputs(futures, "UniformOutput", false)` returns cell arrays instead of concatenating compatible outputs. `cancel(future)` requests cooperative cancellation. Work already completed remains completed; active worker work is cancelled at the next supported cancellation boundary.

In a browser, waiting for a scheduled future suspends the caller until the task reports completion. Interpreted loops yield at the browser adapter's work checkpoints so cancellation messages can reach an active worker. Cancelling the coordinating execution also requests cancellation of its child tasks; the worker's resources remain retained until its invocation reports retirement.

## Inspect Worker Context

Code running on a scheduled worker can inspect its execution assignment:

```matlab
task = getCurrentTask();
worker = getCurrentWorker();
job = getCurrentJob();
```

`getCurrentTask` and `getCurrentWorker` return objects derived from the scheduler's typed assignment. `getCurrentJob` returns the durable job identity when the invocation belongs to a submitted job. Each function returns `[]` when its corresponding context is not active, including ordinary driver code.

## Run SPMD Code

An `spmd` region runs once on every admitted lab. `spmdIndex` returns the stable one-based lab rank, and `spmdSize` returns the number of labs in the gang:

```matlab
pool = parpool(4);

spmd
  rank = spmdIndex();
  total = spmdPlus(uint32(rank));
end

disp(total{1});              % 10
```

Ordinary values assigned in the region return as `Composite` values with one entry per lab. Use braces with a scalar, vector, or colon selector to read those entries. A variable that was not assigned on a particular lab has no entry for that lab.

The collective APIs include barriers, broadcast, gather, scatter, all-gather, reductions, concatenation, send, receive, send-receive, and probe operations. Every collective call site has a compiler-owned identity. All labs must reach compatible operations in a compatible order; otherwise RunMat reports the worker failure or a deterministic collective deadlock instead of waiting for a timeout.

## Work with Distributed Arrays

`distributed` and `codistributed` keep partition payloads in the execution service. The language value is a generation-fenced handle with the global shape, value class, distribution scheme, pool, and ownership identity.

Create a distributed array from driver data and materialize it with `gather`:

```matlab
pool = parpool(4);
codist = codistributor1d(uint32(2), uint64([25, 25, 25, 25]), uint64([20, 100]));
values = codistributed(uint16(reshape(1:2000, 20, 100)), codist);
result = gather(values);
```

`codistributor`, `codistributor1d`, and `codistributor2dbc` create immutable distribution descriptions. `getCodistributor` returns the resolved description for a live distributed value. `isComplete` reports whether a description includes its global size, and `iscodistributed` tests a value without reading its partitions.

Inside `spmd`, `codistributed` supports replicated input and designated-lab input. `codistributed.build` constructs one distributed value from the local contribution on every lab:

```matlab
spmd
  local = uint64([2 * spmdIndex() - 1, 2 * spmdIndex()]);
  codist = codistributor1d(uint32(2), uint64([2, 2, 2, 2]), uint64([1, 8]));
  values = codistributed.build(local, codist);
  indices = globalIndices(values, uint32(2));
end

result = gather(values);
```

The default `codistributed.build` form validates the class, shape, layout, and codistributor contributions across the gang. The optional `"noCommunication"` argument skips those cross-lab consistency checks. Use it only when the caller already guarantees that every local contribution matches the declared distribution.

`globalIndices(value, dimension)` returns the exact `uint64` indices owned by the current lab. Outside `spmd`, pass the lab as a third argument. With two outputs, it returns the first and last owned index. Empty partitions return an empty index vector and the endpoint pair `1, 0`.

Distributed values and Composites belong to one pool generation. Closing or resizing the pool retires them. Local-part access, materialization, redistribution, builtin placement, and Composite indexing all reject a stale handle.

## Errors, Retry, and Cancellation

A worker error retains its identifier, message, call stack, and source location when it returns to the coordinating process or browser. The coordinator cancels sibling chunks after a terminal loop failure and does not publish partially assembled loop outputs.

Native Direct attempts use their admitted invocation environment snapshot. Configured cluster Graph attempts have an empty invocation environment; neither ambient worker variables nor selected-unit packaging metadata supplies invocation values. Unconfigured standalone Graph execution retains its local VM environment semantics.

Compiler-approved `parfor` chunks use infrastructure-only retry when the scheduler has a classified failure that permits replay. Program errors are not retried. Losing a route or replacing a driver fences result publication but does not prove that physical work stopped: the original attempt and reservation remain owned, and the task becomes indeterminate even if no result was committed. An authentic original-owner retirement certificate can release capacity; it does not authorize replay of that indeterminate operation. Separately admitted new work may use available capacity under its own identity.

Cancellation is scoped. Cancelling a future, closing a pool, interrupting the parent execution, or cancelling a remote job propagates through the scheduler to its active worker attempts. Native calls and provider work remain cooperative and stop when they reach a cancellation boundary. RunMat reports a requested cancellation separately from worker loss, execution-infrastructure failure, and an error raised by the program.

## Host Boundaries

Native, browser, and remote workers consume the same versioned program request, callable identity, parallel-region contract, value payload, assignment, and structured failure schemas. Platform-specific code owns process creation, browser worker launch, transport, and resource admission; it does not redefine the language or result assembly rules.

Local durable jobs retain a supervisor profile in their execution-state directory. Later CLI commands and a restarted supervisor use that profile's worker executable, capabilities, device-inventory epochs, and admitted capacity. Rediscovering the host does not replace the original authority or its outstanding reservations. A malformed profile or a different executable path is an error; an explicitly different execution profile requires its own authority directory.

Remote execution uses the frozen package graph and exact executable bundle described in [Remote Execution](/docs/runtime/execution/remote). A pool can support `parfor` without supporting SPMD gangs or distributed values; the selected host must advertise each capability it executes.

## Read next

- [Remote Execution](/docs/runtime/execution/remote)
- [TypeScript/JavaScript & WASM](/docs/runtime/wasm)
