# Add session-owned language profiling

`profile` publishes function and source-line observations from the selected
execution route. `profsave` writes the resulting report through the selected
filesystem. The sections below record how the collector was built. The
"Language surface (0.7.3)" section describes the published behavior and
replaces earlier statements in this file that `info`, `viewer`, the
processor/real/cpu timers or browser clocks are unavailable.

## Language surface (0.7.3)

The pinned references are the R2026a
[profile](https://www.mathworks.com/help/releases/R2026a/matlab/ref/profile.html)
and [profsave](https://www.mathworks.com/help/releases/R2026a/matlab/ref/profsave.html)
pages.

- `p = profile('info')` stops collection and returns FunctionTable,
  FunctionHistory, ClockPrecision, ClockSpeed, Name and Overhead
  (`context/profiler/full_report.rs`). Every row carries the twelve documented
  fields. Empty tables, relations and line lists keep their field names
  (0-by-1 structure arrays, 0-by-3 ExecutedLines). Events of code without a
  FunctionTable row (the command-line request) are left out of
  FunctionHistory. With `-nohistory` FunctionHistory is 2-by-0.
- ExecutedLines counts line visits: a new visit starts when execution moves
  to another line or jumps back to the same line (a loop). Line time is the
  sum of completed instruction intervals on that line, including calls made
  from it.
- PartialData is true for a row whose definition was replaced while profiling
  (a later row has the same CompleteName) and for a row that was running when
  collection stopped on a fault.
- ClockPrecision is the timer's resolution: `clock_getres` on Linux and macOS,
  the performance-counter period on Windows, and the smallest observed step
  of `performance.now()` in the browser. ClockSpeed is the Linux CPUFreq
  estimate, otherwise 0. Name is `RunMat`; Overhead is 0 ("reserved for
  future use").
- Timers: performance and processor read the monotonic counter, real reads
  the adjustable system time, cpu reads process CPU time (`getrusage` or
  `GetProcessTimes`). The browser has no process CPU time, so `-timer cpu`
  fails there with an unavailable-clock error.
- `profile viewer` stops collection and presents one generated HTML document
  (summary plus a section per function, linked by anchors) to the selected
  application viewer. A host without a viewer raises
  `RunMat:Profiler:ViewerUnavailable`.
- `profsave` writes `file0.html` (summary) and `fileK.html` (FunctionTable row
  K), function pages first and the summary last. Native files use atomic
  replacement; browser and memory providers write each page in one call.
- The R2026a page documents no `-memory`, `-callmemory` or `-detail` option,
  so none is accepted.
- `profile` and `profsave` are registered in the browser build; browser
  sessions use the same standard control budget as native root sessions.

## Select physical observation time

The first source seam adds `RuntimeServicePorts::physical_observation_clock`
on the existing timing port. Its explicit mode selector grants an opaque
platform-issued handle only for native performance time. Processor, real and
CPU modes and browser observation clocks are unavailable. Missing selected
Clock authority retains the existing service-unavailable error; generic
injection cannot restore it. A deterministic-declared selected invocation
refuses physical selection even if its installed service could forward a
genuine handle. Ordinary deterministic timing services keep the trait's
unavailable default, and capability probes do not advance logical time.

The handle retains a process-local typed domain, with no public constructor or
serialized representation. Platform service construction allocates that domain;
handle cloning and observation add no backing allocation. A sample retains a
monotonic duration in that domain and an independently sampled Unix-epoch
duration. Checked elapsed comparisons reject different domains and decreasing
monotonic observations. Epoch adjustments do not enter elapsed calculations.
The samples are sequential, not an atomic correlation. Clock failure returns
unavailable rather than a clamped zero. A previously retained handle keeps its
original observation domain; it cannot restore a removed invocation port or
grant an effect to a replacement context.

This seam reports no precision or CPU-speed estimate, creates no profiler
state, and changes no VM dispatch or language controls. Physical sampling alone
does not establish function attribution or complete route coverage. Existing
timing fixtures cover logical-clock refusal, mode selection, port removal,
shared versus independent domains, and checked elapsed arithmetic. No tests or
builds were run for this source checkpoint.

## Review the private collector transition model

`context/profiler.rs` now stores an inline collector slot in the existing
`RuntimeContextState`. Context clones share it; new contexts and parallel-lab
forks receive fresh state through the existing constructor. No global registry,
serialized identity or language registration is added. The semantic VM producer
described below now uses this collector.

Preparation captures the physical clock and original allocation owner, then
admits fixed invocation and history backing through `HostControlVec`. Commit
checks session identity, control revision, clock domain, allocation authority
and the absence of active invocations before replacing state. Selected `on`
may instead retire exact selected frame epochs when replacing its collector.
Failed preparation
or a conflicting commit leaves the established collector and configuration
unchanged. Retired backing drops outside the session borrow. Clear invalidates
the generation and retires backing while preserving established configuration.
Clear works after cancellation so failed collection can release its claims.

The collector issues opaque session/generation/ordinal invocation tokens, with
an optional active parent from the same generation. Entry and completion sample
the sealed clock; completion records inclusive elapsed time. A parent cannot
complete before its active children. Guards retain only a weak session owner.
Clear fences a late completion or guard Drop from the next generation. An
abandoned guard invalidates its own collector without inventing an exit stamp.
Clock, cancellation and authority failures remain typed faults. Raw embedding
pause remains restricted to settled frames. Selected live controls use the
separate timed-stop transition described below; public controls remain gated.

History can be absent, sequence-only or timestamped. Filling history backing
truncates additional history while invocation timing continues. Exhausting the
invocation backing invalidates collection instead of silently dropping calls.
This packet retains bounded invocation records and the immutable aggregation
described below. These records are not a MATLAB FunctionTable. Entry, completion and history
storage never grow their backing implicitly.

## Freeze stopped observations

`snapshot_stopped_profiler` admits separate function, edge, history and line
backing, plus temporary invocation, index and history backing. Copying requires
a stopped collector with no active observation intervals. Retired physical
frames may still be returning. A session gate excludes resume and
replacement while the copy yields through the existing CPU cooperation owner.
Clear invalidates that generation and can still retire live backing. Dropping
the copy future releases its gate and admitted storage. After copying, aggregation
uses only frozen records, so clear and resume cannot change a retained result.

Function rows group exact retained definition and selected-source identities.
They count observed calls and completed/error returns, sum completed inclusive
intervals, and separately sum intervals without the same definition in the
ancestor chain. Edges retain observed direct parent/child calls and completed
child intervals. Child sums can overlap other intervals; they are not exclusive
time. Explicit control stops retain separate invocation, edge and line intervals
and counts. They do not increase normal completion counts or emit exit events.
Abandoned invocations retain no manufactured elapsed interval or exit.
History preserves its original mode, actual optional clock samples and truncation.
Unidentified raw lifecycle entries have no function index.
Frozen invocation receipts separately retain their ordinal, parent ordinal,
optional function index, completed interval and error/script flags. An unnamed
parent therefore remains observable without inventing a function-table index.

Each retained function row also exposes its observed line coverage. The
snapshot counts the recorded calls with and without installed compiler line
sites. It folds mapped instruction starts, completions, failures, control
stops, unsettled intervals, and visits to unavailable VM spans through the
same exact row links used for the underlying line observations. Equal names,
files, and line numbers do not combine separate definitions. The fold uses
the existing admitted snapshot rows and cooperation checkpoints. It does not
create another recorder or allocate a new coverage table.

These counters describe only observed dispatch. Zero unavailable-span visits
do not establish coverage of routes the profiler did not observe. The pinned
MATLAB probe must still establish how statement and line entries map to
`ExecutedLines`, and how edits and clears affect `PartialData`. Neither field
nor a complete live report is published from these counters. Supplied-report
export does not depend on them.

The snapshot retains fault and coverage counters. Its explicit coverage queries
report incomplete call-route coverage and unqualified MATLAB line-count parity.
The retained performance clock can report its nominal resolution. A supported
Linux collector can also retain a CPU frequency estimate, separately from the
clock domain and its elapsed or epoch samples. Current-invocation snapshot
admission does not renew the original collector's mutable authority across
command generations.

## Apply embedding controls

`ProfilerControlRequest` parses exact action/history/timer tokens into typed
Rust requests. `control_profiler` implements real on/off/clear/resume/info/status
transitions. On prepares admitted replacement backing before clearing old data;
info stops before snapshot allocation, and a failed snapshot stays stopped.
Options persist across off and clear. Resume retains recorded data. An explicit
embedding budget bounds invocation, line and requested history capacities; it
does not replace allocation authority or silently reduce requested history.

Core hosts can explicitly install an immutable session control ceiling with
`RunMatSession::install_profiler_control_budget`. The selected language ingress
requires that policy; unselected sessions refuse with
`RunMat:Profiler:ControlUnavailable`. There are no default capacity numbers.
Control requests intersect the installed ceiling, while actual backing still
requires the current invocation's exact allocation owner and performance clock.
Installation allocates no collector backing and cannot replace a different
policy or adopt an existing collector. Clear preserves the selected ceiling;
independent sessions and worker forks start unselected. Trusted raw embedding
prepare/pause operations keep their separate existing contract. This does not
register the public command or grant a client permission to choose host limits.

Selected collectors also fund one exact shared frame-epoch token. The collector
and its RuntimeProfilerFrame owners retain that token without a RuntimeContext,
source or collector-buffer backedge. Clear/replacement retires the exact epoch
before dropping observations. A later matching frame completion preserves its
user result without sampling a clock or inventing a profiler exit; a foreign
Runtime cannot use that retirement. Live selected frames can retain only this
charged small token after collector retirement. Raw embedding guards remain
weak and keep their existing stale-generation and pause behavior.

Selected `off` and `info` close live observation intervals at one actual sample
from the collector's original performance-clock domain. Before that sample,
the current allocation owner admits exact temporary invocation and line plans.
One synchronous collector borrow validates every elapsed interval and checked
aggregate before applying any changes. It runs no callbacks, allocations or
suspensions. Cancellation and original/current grant checks precede commit.
Admission failure leaves the live observations unchanged. The work scans the
retained invocation and line rows; hosts must choose ceilings that make this
atomic control turn responsive. Very large selected ceilings are not a
cooperative stop implementation.

The committed stop retires the current frame epoch, closes open line intervals
with typed control-stop evidence, and leaves normal exits and history unchanged.
Snapshots expose these intervals separately; their MATLAB timing/line rendering
remains unqualified. Resume funds a new exact epoch before collecting new frames.
New calls from an already stopped or replaced parent start without that retired
parent. Later old frame and line completions cannot add exits or change a newer
generation. Selected `on` admits replacement backing before retiring the old
collector; clear releases it. A frame already running before `on` gets no
invented entry or pre-On elapsed time.

Stopped, healthy idle collectors accept a changed history size in the same
history mode. `resume -historysize N` uses the same transaction and starts only
after clock and any replacement epoch admission succeed. Mode changes, including
`resume -history`, are accepted only when invocation, line and history rows are
all empty and history is not truncated. No retained observation is reinterpreted.
The existing copy gate fences cooperative preparation; exact new
event backing is admitted before copying retained entry/exit identities and
physical timestamps. Commit changes only event capacity and settings, preserving
invocation/line backing, generation and results. Shrinking below retained events,
resizing a truncated history, changing a populated collector's history mode or exceeding the selected
history budget refuses without replacing data. A no-history collector stores
the future size preference without allocating event backing. Drop, cancellation
or an intervening clear retires unpublished preparation without resuming or
publishing changed settings. Managed grant renewal
or a change between finite and unbounded policy is not provided by this operation.

Resume uses a nonmutating original-domain clock preflight. Missing or different
clock authority and cancellation refuse the proposed transition without faulting
the retained stopped observations. On and Resume recheck cancellation and the
original allocation owner after host selection/checkpoint callbacks and before
publication, including unbounded contexts. Ordinary live function sampling keeps
its existing fault-reporting behavior; raw embedding pause retains that behavior.

Only performance time is available. MATLAB rendering of control-stopped
intervals, history-mode changes over retained history, zero history size,
token aliases/duplication, language
argument conversion/output arity, viewer presentation and empty info schema
remain unqualified or explicitly refused. No builtin registration is added.
The exact R2026a reference is
[profile](https://www.mathworks.com/help/releases/R2026a/matlab/ref/profile.html).
Public publication still requires the route, metadata and authority decisions
listed below.

## Dispatch language arguments without publishing an incomplete report

`dispatch_profile_arguments` keeps the canonical rooted arguments through
dispatch. It admits UTF-8 token backing through the existing argument-text
owner and uses the same typed control parser. A numeric history size uses the
existing exact positive-integer scalar parser. Arity is checked before control
effects: this packet accepts zero outputs for controls and one for status/info.
Implicit display remains unqualified.
With an installed control ceiling, typed language dispatch accepts On, Off,
Info, Clear and Status inside active selected frames. Other live actions remain
refused before effects. Without that selected policy, active language controls
remain refused. The Rust embedding's clear operation remains available for
retirement and cleanup of an abandoned or cancelled generation. An existing Core
fixture drives On and nested Info through a selected test interaction host while
executing real compiled functions; it does not register a language command.

Status publishes the five documented fields in reference order through the
canonical ordered structure and character owners. Finite contexts admit every
character payload, shape, map and key; ordinary contexts use their established
owners. HistorySize must have an exact double representation. The fixed mmex
requested detail level does not certify native/MEX observation coverage.
The selected language adapter retains the original cancellation generation and
allocation policy while it yields, converts arguments and projects status. A
new generation cannot complete an earlier command, even when both remain
uncancelled. The Rust embedding control and snapshot transitions still apply
their own operation-specific fences.

Info stops collection and returns a Rust `ProfilerInfoProjection` retaining
real separately funded observations and typed report prerequisites. Converting
it into a MATLAB value raises `RunMat:Profiler:IncompleteReport`: route coverage,
definition names, script identity, line counts and physical clock metadata are
still incomplete. It does not publish zero timestamps, empty function metadata
or a fabricated precision. The live collector remains stopped and retains its
data after projection refusal. No builtin or generated registration is added.

Report prerequisites count rows missing the supported FunctionName, FileName or
TotalTime forms using the same availability policy as known-field projection.
This immutable evidence read allocates no output backing and survives collector
clear. Supported names no longer appear as unconditionally missing. Separate
schema, call-route, line and clock gates remain explicit, so established row
facts cannot make an incomplete report appear publishable. A control-stopped
row retains its separate stop interval and lacks qualified TotalTime.

`project_known_report_fields` pairs the existing known FunctionTable with its
own recorded FunctionHistory in that top-level field order. It uses one immutable
snapshot's row mapping, retains per-row/common availability and truncation, and
does not insert clock fields, Name or Overhead. The nonempty table keeps its
known column intersection and N-by-1 row order; history keeps its admitted double
2-by-E or 4-by-E storage and one-based indices into those rows. Missing event
indices refuse the pair. Disabled-history and empty-table geometry stay refused.
Both roots survive final canonical structure admission. Cancellation, grant
failure or a dropped future retires unpublished output through the existing
owners. This Rust known-fields projection does not replace full info conversion.

The paired report captures one CapturedHostAllocation at entry. Its table/row
control vectors, character payloads, map/key/shape/slot backing, history tensor
and final roots use explicit captured constructor entry points. Child operations
cannot recapture B and publish its new backing under a restored outer A. Current
host reads can refuse the captured grant, never replace it. Independent row,
table and history projections capture their own operation binding; the composite
passes its one binding through all three. Existing immutable snapshot payloads
retain their historical claims. Original cancellation remains latched across
history cooperation, caller token rebind and both finite/unbounded policies.
See [captured output admission](captured-output-admission.md). Status/control
dispatch remains a separate owner; this packet does not claim every Runtime
composite has adopted these entry points.

The focused fixture covers argument arity before effects, numeric history size,
status field order and character class, stopped info refusal and clear with
option persistence. The managed ledger fixture checks status backing release.
These source witnesses have not been executed in this no-build lane.

## Observe direct workspace execution

`interpret_workspace_inner` enters a real observation frame after input extent
and interpreter-state preparation and retains it through execution and completion/error.
Pending future destruction abandons that guard through the same lifecycle as
semantic frames. Inactive collection selects no clock, issues no definition and
allocates no observation metadata. Script child calls inherit the actual parent
ordinal. A mutable Bytecode view's
active-function marker cannot select the registry's definition on its behalf.
The compiler also sets that marker for a script's synthetic entrypoint. Workspace
observation selects its script route from the existing RuntimeInvocationArity::Script
and retains the actual BytecodeOwner receipt. Line targeting prefers that same
cached product receipt; it does not treat a synthetic marker as an ordinary
registry function or clear it to make a fixture pass.
Direct function views retain unavailable identity. Native resume
entry and controls enabled midway through a script remain separate coverage gaps.

The existing source-frame fixture includes a compiled script/local-function
call and an exceptional workspace exit. Its snapshot retains script intervals,
parent links and the selected script receipt below. The same aggregation now
assigns script and function row indices in actual first-invocation order. It does not
qualify compiled calls to a registered `profile` builtin; registration remains
closed.

## Retain the selected immutable script identity

`InterpreterState` owns its compiler product through `BytecodeOwner`. Active
script observation promotes that product through the existing admitted
`ExactShared<SharedBytecode>` owner. Its one-time receipt slot retains an opaque
`ProfilerScriptDefinition`; aliases of the same `BytecodeLease` share identity.
A new frozen product gets a fresh identity, even if its text is equal. Public
borrowed Bytecode entry creates a new owned product; this packet does not merge
such independent products into one MATLAB FunctionTable row.

The receipt admits its exact shared block through the original control owner.
It retains only the exact issued `RuntimeSourceLease`, without holding VM code,
registers, RuntimeContext or an executable capability. Snapshot aliases preserve
the receipt and source facts after the live collector and compiler owner retire.
The existing exact-shared deallocation order releases the block before its
claim. No additional definition Arc or parallel registry is introduced.

Source capture borrows the selected binding's exact lease. Borrowed name, text
and optional absolute path come from that lease's immutable facts; cloning
SourceInfo would allocate its private provenance Strings and is avoided. A
Program-only/legacy source with no issued runtime reference stays unavailable.
A supplied foreign reference or a receipt reused in another session is refused.
An issued reference that resolves locally without an exact selected-binding
lease remains executable. Its receipt records `IssuedWithoutSelectedLease`
and omits source attribution; enabling observation does not turn that missing
metadata into an execution error.
Missing absolute paths remain absent. The receipt's source name does not by
itself establish MATLAB FunctionName or CompleteName spelling for scripts.

The compiled source-frame witness checks exact source text/name, absent absolute
path, shared-lease identity, new-product distinction, foreign-session refusal
and retained snapshot facts. The managed ledger witness checks receipt retention
through clear and final-zero release. These fixtures remain unrun in this lane.
## Group scripts and target their actual instruction stream

The existing identity, snapshot aggregation and line owners accept either an
issued function definition or the same immutable script receipt. They build one
row sequence in first-invocation order; parent/child edges and history refer to
those same indices. Scripts use the existing checked inclusive/nonrecursive
totals. No independent reducer or second source store is introduced.

Line planning clones the cached receipt from the actual VM execution context's
BytecodeLease. The current frame must match that exact receipt before observation
begins. Ordinary dispatch uses the existing compiler StatementPcProjection and
retained source text to resolve physical lines; instruction completion/errors use
the same interval owner. A source-less or locally issued-but-unselected script
records an unavailable VM span, with absent instruction/time metrics. Fusion
and image skips keep their numerical routes and use that same gap owner.

Function rows and line receipts expose borrowed source facts. A present fullpath
is actual retained file evidence; an absent path stays absent. This does not
derive FunctionName or CompleteName from a display string. The fixture checks
script-before-child row order, aligned history/edge indices, the real source line,
and explicit missing-line records for both unavailable-source cases. The finite
ledger fixture covers script-row snapshot retention and final release.

## Finish report projection from authoritative metadata

Script grouping and source-line targeting are implemented source seams. A full
MATLAB info report remains refused. R2026a names FileName, CompleteName,
FunctionName and Type, and defines ExecutedLines as line, execution count and
time. Retained source facts can support an available FileName; they do not
establish qualified/local function names, script naming/type spelling or empty
field shapes. Function metadata must be frozen with the selected definition
owner, using canonical lexical parent/source-role facts and admitted backing.
Copying FunctionBytecode display strings per call would escape that contract.
The first metadata seam now adds one optional immutable slot to the exact
FunctionDefinitionOwner. Its separate ExactShared payload and UTF-8 name owners
are admitted before publication. It retains raw selected display, qualified
binding/local labels and typed source role, with no definition/registry backedge.
VM semantic entry supplies the same selected body and definition lease, and
checks cached recipe equality on every reuse. A conflicting recipe is refused;
existing metadata is never overwritten. Artifact serialization and definition
fingerprints still skip the process-local definition owner.

Primary binding labels and local/nested labels come directly from the
selected body. This does not establish MATLAB's qualified local-function name,
Type spelling, package/class/anonymous formatting or CompleteName. In particular,
the R2026a example uses myFunction>square for a local function; a bare local
label alone supplies no authoritative enclosing primary declaration. Those
formatting fields remain unavailable rather than deriving names from filenames.
Method names remain display-label/role facts until a qualified class-name recipe
is sourced from the canonical ClassMethodOwner; no bare method label is marked
as a qualified binding name.
The compiled fixture checks actual local labels/role; the finite ledger witness
checks cache reuse, conflict refusal and payload retirement after the real
definition owner drops. Clear need not release metadata while that owner lives.
Both fixtures are source-only and have not been run here.

Selected metadata now also retains typed declaring-class/method labels, static
and constructor/ordinary role flags from ClassMethodOwner. An enclosing label
comes only from the passed registry view: an explicit portable lexical parent,
or a unique typed Primary member of the same source/program for a Local body.
Origin, portable-parent and selected source facts must agree. The observer
shares the canonical allocation-free current/retired exact-lease lookup and
does not traverse captured-site DAGs with unbounded scratch or fall back to a
global/current name. Missing or ambiguous evidence stays absent.
This lookup runs only for a cold definition slot. Repeated entries reuse the
same frozen descriptor without rescanning source membership; actual selected
body labels, role and class-method facts are still checked against the slot.

Enclosing descriptors contain copied admitted text and immutable declaration
origin data, not a registry or parent-definition lease. They create no ownership
cycle. A previously unknown enclosing label stays unknown on cache reuse; absent
selected-view evidence does not contradict previously frozen facts. Conflicting
known facts are refused. Class and actual body label/role comparisons remain
strict. No class/local formatter or Type string is inferred from these labels.
Stopped snapshot copying freezes an O(1) alias of the observed metadata payload.
A later first-fill on the live definition cannot change an older snapshot's
unavailable metadata into a different result.
The [R2026a oracle request](profiler-r2026a-oracle.md)
specifies source files, exact calls, raw report preservation, platform/build
evidence and the remaining name, line, history and retirement observations.

## Project the known scalar-row fields

`project_known_function_fields` produces a bounded partial row through the same
ordered structure and character owners used by status. The typed result carries
field availability, collection fault and call-coverage information. It is not a
complete FunctionTable or profile info result, and no builtin registers it.

The row contains exact-double NumCalls for actually observed entries. TotalTime
uses completed inclusive intervals and the documented nonrecursive-call sum for
direct recursion. It is omitted when an exit is unobserved or the existing
aggregation detects an indirect recursion path; the latter remains unqualified
against the reference's mutual-recursion limitation. FileName is copied only
from an available retained fullpath. Missing paths/times are omitted, rather than
represented by empty strings or zero. The available fields preserve their
relative reference order and all finite map/key/character backing is admitted.

An observed call cycle makes `IsRecursive` available on each retained
function in that cycle. In `caller -> A -> B -> A`, the snapshot records
recursion for `A` and `B`; `caller` is outside that cycle. The collector
cannot yet observe every call route, so a row without an observed cycle
omits the field. The partial table includes the column only when every row
can supply it.

The partial row also projects FunctionName for a plain ASCII Primary declaration
whose retained qualified binding agrees with its selected display label. A Local
declaration requires its retained local label and a SourcePrimary descriptor
whose typed role is Primary. It uses the documented primary/local separator.
Both labels must be plain identifiers; no source display path is parsed to
obtain them. The [pinned R2026a profile example](https://www.mathworks.com/help/releases/R2026a/matlab/ref/profile.html)
shows this local form. Snapshot metadata is immutable, so a later definition
fill cannot add a name to an older snapshot. The result's availability flag
distinguishes an omitted name from a known character row.

Lexical-parent Nested names, script/local-script names, class methods,
constructors, package qualification, anonymous functions, Unicode labels and
unknown roles remain unavailable. CompleteName and Type spelling, report-wide
row/empty shapes, line-count qualification, clock precision/speed and complete
call-route coverage still prevent a full info result. This projection changes
no history behavior or registration. The existing managed fixture covers name
character/structure allocation denial, successful local composition and exact
release back to its retained snapshot/metadata baseline. These source assertions
require coordinated native and Wasm qualification.

`project_known_function_table` composes the same known scalar rows into an
internal nonempty column structure array. Row i corresponds exactly to
`snapshot.functions()[i]`; the existing generated-structure owner uses a scalar
Struct for one row and an N-by-1 StructArray for multiple rows. It admits final
map, keys, shape and value slots through the existing managed output path.
Intermediate rooted row/control backing is separately admitted and retired
after publication. Character owners transfer through their existing aliases.

Only fields available in every row become table columns. For example, one
unnamed row removes the FunctionName column even if other rows have names.
`common_availability` reports the included optional columns, while the separately
funded `row_availability()` retains each row's original facts in the same order.
Callers can use the scalar-row projector to obtain a known name omitted from
the common table. No missing field is replaced by an empty string, zero time or
invented classification. Collection faults and call-coverage limits remain
explicit in the typed result. Empty-table geometry still refuses; the full
FunctionTable schema and public info/report boundary remain closed.

The existing projection fixture checks scalar/multirow representation, mixed
availability, distinct row call counts, retained output after snapshot/collector
retirement, missing-exit omission, foreign context and empty refusal. The managed
profiler fixture checks exhausted table admission and exact claim retirement
after a two-row result. These are source assertions pending execution.

The existing direct-recursion fixture checks the measured outer-call time and
omits time for an indirect path. A focused source-owner witness checks a real
retained fullpath, field order and abandoned-call omission. The finite ledger
fixture checks partial-row allocation and exact release back to its snapshot's
retained baseline. Full info publication still fails on its separate metadata,
line/count, clock and coverage prerequisites. These source tests have not run.

`project_observed_function_relations` prepares the documented `Parents` and
`Children` fields for a selected snapshot row. The projection uses the same
row indices as the partial FunctionTable. Parent entries contain the exact
one-based `Index` and `NumCalls`. Child entries add the observed elapsed time
in seconds. A stopped, abandoned or recursive call can leave child timing
unqualified; the projection then omits `Children` and reports the number of
distinct observed children separately. When the collector observes no
relations, the field stays absent. The internal column layout and all-route
coverage remain separate release gates.

The existing compiled Core fixture verifies relation indices, counts and exact
retained child time. The recursion and finite ledger fixtures verify omission
of unqualified recursive time and release of relation output claims.
Snapshot row indices are zero-based Rust data. A MATLAB history producer must
check conversion to one-based exact double indices. The reference establishes
two history rows for sequence mode and four for timestamp mode; empty geometry
and sub-microsecond epoch rounding still need a pinned observation before that
matrix is published. The raw physical samples remain retained without rounding.

Internal line visits and completed instruction intervals remain observable,
including gaps and child overlap. They are not yet qualified MATLAB execution
counts. An independent R2026a receipt is needed for semicolon-separated
statements, repeated same-line loop/control sites and suspended/exceptional
instructions before publishing ExecutedLines. Source modification/clear semantics
also need a reviewed mapping to PartialData; generic missing coverage is not that
field. Full-path absence, unspecified empty/history shapes, incomplete native and
resume call routes, live-frame controls and managed cross-command authority stay
explicit gates. Physical clock precision and CPU speed need real selected host
capabilities or a verified unavailable-field policy. They cannot be inferred from
Duration's unit, a sampled zero delta or unrelated telemetry. No publication or
registration gate changes in this slice.

This lane continues `b42ff953d3` on `0a29e9308d` and incorporates the API behavior
from coordinator `7751d1d4c6`: live `ProfilerHistoryObservation`, frame-safe
pause/resume and public last-configuration access. Frozen history uses the
distinct `ProfilerSnapshotHistoryObservation` type. The commits have not been
merged into the integration worktree by this lane.

Managed backing retains its original host allocation grant. That owner's
checkpoint also binds its original cancellation generation. A later command
with a different generation currently invalidates collection explicitly, even
when it shares the session and ledger. Do not weaken that check. Cross-command
managed profiling needs a reviewed authority renewal/transfer contract for the
already funded backing before public controls can be implemented. Unrestricted
storage does not remove the current command's cancellation and clock checks.

The collector fixture covers nesting, history saturation, failed preparation,
conflicting commits, clear/restart fencing, independent sessions, abandoned
guards, session teardown and invocation capacity. Existing managed allocation
tests cover claims during preparation, allocation failure preservation, clear
before stale-guard Drop, cancellation-generation refusal and final zero claims.
The deterministic timing fixture refuses collector preparation without advancing
logical time. These are source witnesses; no builds or tests were run.

## Observe selected VM semantic frames

The VM now observes calls at
`invoke_semantic_function_with_rooted_captures`' existing queued function-cleanup
owner. That immutable registry view selects the body used by both observation
and execution. Records retain its counted `FunctionDefinitionLease` and, when
present, the exact `SelectedProgramSourceOwner` and issued source reference.
The Runtime bridge checks source issuance against the same session. A legacy
body without selected source metadata keeps that metadata absent; the observer
does not recover a file from its display name or numeric function ID. The
identity lease is not a complete captured FunctionTable metadata record.

The guard encloses argument preparation, execution, output rooting and function
cleanup. A normal return and an ordinary language-error return both record a
real exit observation, with the latter marked exceptional in internal records.
If profiler completion also fails, the existing owning-call completion helper
preserves the primary language error and retains the secondary failure. A
dropped pending future invalidates collection without fabricating an exit.
The extended Process-chain fixture observes genuine suspension before Drop.

Parent identity travels in a copy-only call-local RuntimeContext field, not a
thread-local stack or session-global current frame. Fresh cancellation
generations and background callback reconstruction clear the inherited parent.
Synchronous nested semantic calls and cleanup callbacks retain the entering
frame's projection. The inactive or stopped branch selects no clock, issues no
definition lease and creates no event metadata. Faulted collectors remain
invalid and stopped; they do not turn subsequent unobserved execution into
healthy profiling data. Context/continuation layout still includes the new
fixed field and guard storage under the existing allocation owners.

Covered calls are the VM's common semantic invocation path, including selected
bound calls, constructors, source methods and closures that enter that path.
The guard is not installed at interpreter entry, so interpreter resume is not
mistaken for another function call. A resume still enclosed by the same guarded
future remains inside that elapsed interval. Direct workspace/script frames,
direct interpret-function embeddings, standalone native/Core entries, native
inlined callees and direct builtin/MEX calls remain missing
sites. This packet supplies no all-route coverage or public profile output.

Rust embedding preparation/status and an opaque VM-frame bridge are exported
so the owning VM fixtures can use the real collector. No MATLAB registration,
SDK, wire format or report filesystem behavior changes. The source-frame suite
now checks nested parent attribution, selected source retention, counted
definition leases through collector retirement, preserved language failures and
inactive execution with Clock authority absent. Managed cross-command authority
renewal remains fenced by the original allocation checkpoint; this wiring does
not weaken it. No builds or tests were run.

## Observe ordinary source dispatch without changing numerical routes

`ProfilerCapacities.lines` now admits one bounded backing for source-line
aggregates and unavailable VM spans. Zero disables the producer. Each aggregate
retains the canonical definition lease, exact source issuance/reference and
physical line. Equal source text or reused function numbers cannot merge a new
definition. Read-only Rust observations clone those retained leases without
copying source text or allocating backing, and can outlive collector clear.

The VM borrows a validated `StatementPcProjection` from the existing statement
PC owner. That owner's Vec API and borrowed iterator share the same validation.
A forward cursor follows exact MIR statement ranges and resets on backedges.
It creates no per-frame plan Vec. Compiler statement spans must agree across
their emitted instructions; physical lines come from the existing diagnostic
source mapper and the retained original source. Missing source or statement
maps produce an unavailable-span observation rather than invented lines.

Ordinary dispatch starts a physical interval before the instruction's cleanup
owner and settles it after actual dispatch, cleanup and load substitution.
Started, completed and exceptional instruction counts are separate from source
line visits. Forward consecutive dispatch on one physical line is one visit;
a line change, unmapped control instruction, unavailable span or backedge starts
another. This is an internal dispatch-visit definition. Exact MATLAB line-count
parity for multiline expressions and semicolon-separated statements still needs
a pinned receipt; do not publish these counts as ExecutedLines yet.

An interval stays open across an awaited instruction. It includes performance
wall time during that wait and can overlap child-call measurements; it is not
exclusive self time or device execution time. Scheduler cooperation before
instruction entry, control/prologue work without a physical span, and region
selection overhead are unassigned. Unmapped control/prologue instructions,
including loop transitions without a source-owned condition, produce
unavailable-PC observations.
A normal or language-error instruction
result settles its real interval. Drop leaves started work unsettled and
invalidates collection; function completion cannot manufacture a missing
instruction exit. Arithmetic overflow, backing exhaustion and metadata or clock
failure remain explicit faults. No RefCell borrow survives service callbacks or
awaits, and completion rechecks its interval incarnation after observation.

MIR branches retain the tested expression's span, including each distinct
`elseif` test and short-circuit await guards. The VM compiler preserves that
span on condition loads and tests beyond the last ordinary statement PC. The
selected-source observer uses that span to record those instruction intervals.
The unconditional successor transfer keeps no source span and remains a
coverage gap. The compiled fixture exercises both branch outcomes and
distinct definitions backed by the same source. These observations do not
establish MATLAB's line counts for control headers.

Fusion and image execution paths remain unchanged. The existing region
observation owner reports skipped ordinary-dispatch spans, with no elapsed time
or instruction count. Native results follow their existing publication path;
profiling does not select original-source execution to populate lines. Numerical
or publication errors retain their primary failure if gap recording also fails.
These gaps and incomplete/missing site maps prevent full line-coverage claims.

The compiled source-frame fixture uses actual parser/HIR/MIR statement maps to
check repeated line visits, multiple opcodes per visit and replacement definition
identity. Existing statement-PC witnesses compare owned and borrowed validation.
Collector lifecycle witnesses cover an actual pending interval, exceptional exit,
bounded line capacity and retirement. The region observer witness confirms that
unavailable spans create neither a numerical route nor placement timing. Managed
allocation tests include the line backing in their final-zero gate. No builds
or tests were run; public controls, complete function metadata/aggregates, native
site coverage, clock metadata and cross-command managed renewal remain open.

## Follow the pinned reference

The exact [R2026a profile reference](https://www.mathworks.com/help/releases/R2026a/matlab/ref/profile.html)
was retrieved on 2026-11-18. `on` starts with cleared statistics; `resume`
preserves them; `off` stops; `clear` stops and clears. `info` stops and returns
results, `status` reads status, and `viewer` stops and opens the UI. Options
persist across stopping and clearing; changing options while running errors.
Default history records timestamps, with capacity 5,000,000 events. Other modes
record entry/exit only or omit history. Full history storage does not stop
other statistics. The default performance timer measures OS wall time;
processor, real and CPU timers have distinct documented meanings. Results
include per-function, parent/child, source-line and history data plus clock
metadata. Code-section profiling is unsupported.

The exact [R2026a profsave reference](https://www.mathworks.com/help/releases/R2026a/matlab/ref/profsave.html)
accepts no argument, a prior profiler snapshot, or a snapshot and destination.
The no-argument form calls `profile('info')`. It writes a summary and separate
function HTML files, defaults to `profile_results` under the current folder,
and creates a missing destination. These references establish behavior, not
RunMat implementation or release qualification.

## Reuse the existing owners

| Required fact | Existing source owner | Missing contract |
| --- | --- | --- |
| Session state across commands | `runmat-runtime/src/context/state.rs::RuntimeContextState` and `context/runtime.rs::RuntimeContext` | Managed authority renewal, public option defaults and release-qualified child-session policy |
| Exact selected callable and source generation | `runmat-vm/src/program_execution/callable_admission.rs`, `bytecode/program/source_facts.rs`, and `interpreter/runner.rs::selected_frame_source_basis` | Issued profiler frame admission after binding, retaining the selected body/source lease |
| Invocation lifecycle | `interpreter/runner.rs::invoke_semantic_function_with_captures_inner`, `run_interpreter_owned`, and Core source/executable entrypoints | One logical frame across native entry, deoptimization, VM resume, pending polls and Drop |
| Source execution sites | `bytecode/statement_pc.rs`, immutable statement spans and `interpreter/runner/instruction_loop.rs` | Control/terminator span bridge, native/fused site emission and release-qualified line-count semantics |
| Clock policy | `context/timing.rs::RuntimeTimingService` and `context/services/selected_timing.rs::RuntimeTimingPort` | Remaining timer modes and truthful precision/speed metadata |
| Bounded retained storage | `context/host_allocation/control_vec.rs::HostControlVec` and `HostControlAllocationOwner` | Exact admitted function/edge/line/history storage, including owned source labels and snapshot publication |
| Report output | `runmat-filesystem::capture_provider_path`, captured resource leases and `FsStagedOutput`; cancellation helper in `execution/staged_file.rs` | Multi-file report planning, bounded escaping and explicit partial-publication failure behavior |

The existing `runmat-execution/src/profiling.rs` collector owns command-level
provider, deferred-work and physical-submission evidence. Core joins those
receipts with private route admission in `runmat-core/src/profiling.rs`. Those
facts are not function elapsed times, call trees or source-line measurements.
Keep that collector's meanings unchanged. OpenTelemetry spans, tracing logs,
coverage hit counts, accelerator graph costs and total command milliseconds
cannot supply missing language-profiler observations.

The coverage owner in `runmat-runtime/src/coverage.rs` demonstrates
execution-scope isolation and shared site identities. It has no elapsed-time
or invocation stack contract and its counters grow in ordinary collections.
Reusing its source-site authority does not admit its collection strategy for
finite profiling or convert hits into elapsed time.

## Agree on the first shared production slice

The seams above implement parts of the following full-contract sequence. The
remaining route, authority and publication requirements still need review;
there are no callable placeholder APIs:

1. Add a selected observation-clock capability to the existing timing port.
   It supplies a domain-checked monotonic physical stamp, a physical epoch
   stamp for history and available metadata. Missing physical capability
   refuses admission. The current logical clock can advance on reads, and its
   process-CPU method can be supplied by deterministic services. Neither grants
   physical profiling authority. A thread-CPU sampler is not process-wide CPU
   time. Do not map processor or real modes to performance time.
2. Add one session collector to the existing context state. Configuration,
   run generation and issued frame tokens stay outside serialized snapshots.
   A prepared enable transition obtains clocks and admitted backing before
   replacing prior statistics. Failed preparation preserves prior state. Clear
   invalidates old frame tokens; old future completion cannot write into a new
   generation. Nested and unrelated sessions need explicit inheritance rules.
3. Admit frames from the exact bound callable/source owner at the common
   semantic invocation boundary. A token identifies collector generation,
   invocation and parent invocation; a display name or reusable function ID
   cannot issue it. Function identity keys include the selected source product.
   Freeze selection before first poll and retain it through suspension. Timing
   includes awaited elapsed time for wall-clock mode. No RefCell borrow or
   collector lock crosses user execution, callbacks or an await.
4. Connect real compiler-owned line-entry sites and intervals. The existing
   instruction loop provides a dispatch point and immutable spans, but spans
   alone do not establish MATLAB line execution counts. A single statement can
   lower to many instructions. Native code, fused regions and deoptimization
   must emit the same semantic events or be rejected/redirected at canonical
   route selection before user effects. Do not present missing routes as zero
   time or restart a frame when the same invocation resumes in the VM.
5. Publish status and snapshots through existing exact typed structure/tensor
   owners. History uses admitted fixed-capacity event storage; when it reaches
   its configured capacity, stop storing events while continuing admitted
   aggregate measurements. Other allocation exhaustion, arithmetic overflow,
   clock failure and cancelled/dropped invocation state require explicit
   validity handling. Do not overload the public PartialData field to conceal
   coverage gaps: the reference describes source modification there.
6. Add controls and language publication only once the event producer is
   connected and tested. `info` stops collection before creating its snapshot;
   snapshot allocation failure must not silently restart collection. Viewer
   requires a selected presentation service, rather than a hard-coded browser
   or successful no-op. Unsupported clock or route capabilities fail explicitly.

Retained function, parent/child and line storage must reserve exact backing as
it grows; bounding history alone does not bound the profiler. Snapshot storage
and HTML encoding have separate lifetimes and admissions. Collector retirement
releases owned backing after outstanding guards/snapshots drop. The normal
off path should not allocate or sample clocks on each instruction.

## Publish reports through the selected filesystem

`profsave` should consume a validated immutable snapshot produced by the same
collector, or structurally validate a caller-supplied snapshot before filesystem
effects. A MATLAB structure is data, not an authority token. A forged function
path must not grant source-read authority. Obtain source text from a retained
issued source or separately authorized provider reads; absence must be explicit.

Bare `profsave` and `profile('info')` use the same stop and snapshot.
After selecting a destination, `profsave` uses its captured allocation
authority to take the snapshot and then checks the destination lease again.
A refused report creates no output directory.

The known-field projection reports the profiler name (`RunMat`) and the
selected wall clock's precision if available. On Linux, an unbounded
collector samples CPU 0's [CPUFreq policy estimate](https://docs.kernel.org/admin-guide/pm/cpufreq.html#policy-interface-in-sysfs)
once when prepared. The kernel supplies the estimate in kHz, which the
report converts to Hz for `ClockSpeed`. The estimate can reflect the last
frequency requested by the scaling driver; it never sets the timer rate.
A finite collector skips the probe. An absent, unreadable or invalid value
leaves `ClockSpeed` absent, as do other platforms. Resume and report
projection reuse the original retained sample.

The known fields do not form an exportable report. Full projection still
requires qualified line counts and time attribution, call coverage, the
function row schema, empty and disabled-history geometry, and an explicit
policy for unavailable clock metadata.

Capture destination provider, resolved path and resource lease before the first
await, then recheck cancellation and lease validity during rendering and
publication. Use provider-owned staging for each replacement. Escape function
names, paths and source text as text; do not embed unsanitized HTML or script.
Generate child filenames from report-local indices, not untrusted function
paths. Plan and admit byte counts before creating output files.

The existing provider API stages one file at a time. It does not establish an
atomic directory replacement for a whole report. Decide whether this API reports
which files committed on a later failure, or requires a provider transaction.
Do not imply rollback, delete a pre-existing destination directory, overwrite
unrelated files or blindly retry an indeterminate publication. Filesystem and
presentation absence on browser hosts must remain explicit capabilities.

## Qualify the boundaries before publication

Extend the existing VM lifecycle and context timing fixtures with a nested
function/local function example, recursive calls, selected source replacement,
one multi-instruction statement, loops, pending waits, error, cancellation,
future Drop, native-to-VM resume and two interleaved sessions. Use injected
physical observation fixtures to prove exact elapsed intervals; arbitrary
logical clocks remain negative witnesses. Check history capacity separately
from aggregate growth, exact allocation refusal and final ledger release.

Pinned MATLAB receipts are still needed for history sizes at the smallest
accepted limits, option duplication/abbreviation and malformed options,
empty/stopped snapshots, builtin inclusion under mmex, recursion accounting,
and stopping/resuming/clearing from inside a live function. Capture exact field
order, empty shapes/classes and timestamp representation. The reference names
clock metadata fields but does not supply a truthful RunMat precision or CPU
speed measurement. Their unavailable-value policy needs explicit evidence or
an explicit unsupported boundary, not fabricated constants.

Use the existing filesystem staged-output fixtures for revoked leases,
cancellation, HTML escaping, destination creation and late multi-file failure.
Do not run `profsave` during this source audit. No builds, tests or external
writes were performed for this design checkpoint.
