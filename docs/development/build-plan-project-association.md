# Retain the project associated with a BuildFile

When Core captures a BuildFile, it checks the file's canonical parent and its
ancestors in the captured read-only filesystem. It keeps the nearest project
descriptor with the original BuildFile bytes and passes that same owner to the
finalized Plan. Discovery uses folder ancestry and does not consult the
project file list. The Plan's `RootFolder` is still
the BuildFile's directory, even when the project root is higher up.

MATLAB's [Plan reference](https://www.mathworks.com/help/matlab/ref/matlab.buildtool.plan-class.html)
defines `Project` separately from `RootFolder`. Its
[run version history](https://www.mathworks.com/help/matlab/ref/matlab.buildtool.plan.run.html)
records support for BuildFiles in any project subfolder starting in R2025a.
The [R2026a Project reference](https://www.mathworks.com/help/releases/R2026a/matlab/ref/matlab.project.project.html)
describes accessing a project without opening it. Project discovery does not
open or switch an active project, run startup or shutdown files, or change what
the BuildFile can read or execute.

## Recognize the descriptor pair

The `*.prj` file has a `MATLABProject` document element in the MathWorks
project namespace. Its sibling `resources/project/Project.xml` identifies the
layout. MathWorks' [R2026a-generated files](https://github.com/mathworks/traction-emotor-control-software-architecture/tree/be4847eca805905bba4088bd9f334a2b1c0a8a5d)
witness the fixed-path pair. The [pinned read-only MathWorks parser](https://github.com/mathworks/data-explorer-core/blob/v1.60.0/src/datamodel/parser/ProjectParser.ts)
documents the other two layouts. Core recognizes each of these signals:

| `Project.xml` document element | Definition layout |
| --- | --- |
| `Info` with `MetadataType="fixedPathV2"` | Fixed-path multi-file |
| `Info` with `MetadataType="distributed"` | Multi-file |
| `project` with no declared type or `MetadataType="monolithic"` | Single-file |

Core validates the descriptor documents without resolving external XML entities or
loading any paths from them. Its evidence contains the observed root, marker,
layout, and digests of both documents. It does not parse the full project file
inventory or claim that the filesystem remains unchanged after capture. It does
not infer a layout from a damaged store. Neither a RunMat package manifest nor
the R2026b `matlab.toml` project format supplies an R2026a association.

## Read the authored project name

The [R2026a Project reference](https://www.mathworks.com/help/releases/R2026a/matlab/ref/matlab.project.project.html)
defines `Name` as a string scalar. Core reads the authored name from the
same selected filesystem before authoring the BuildFile. The
[pinned MathWorks reader](https://github.com/mathworks/data-explorer-core/blob/v1.60.0/src/datamodel/parser/ProjectParser.ts)
and [R2026a example pointer](https://github.com/mathworks/traction-emotor-control-software-architecture/blob/be4847eca805905bba4088bd9f334a2b1c0a8a5d/resources/project/root/GiiBklLgTxteCEmomM8RCvWT0nQp.xml)
with its [definition](https://github.com/mathworks/traction-emotor-control-software-architecture/blob/be4847eca805905bba4088bd9f334a2b1c0a8a5d/resources/project/root/GiiBklLgTxteCEmomM8RCvWT0nQd.xml)
identify the name record:

- Fixed-path multi-file: find the `ProjectData` / `Info` pointer in
  `resources/project/root` and read the matching definition.
- Multi-file: read `resources/project/ProjectData.type.Info.xml`.
- Single-file: read the definition directly inside the top-level
  `Info Location="ProjectData"` entity of the captured `Project.xml`.

The fixed-path read visits at most 256 immediate entries and never follows a
directory or filename supplied by the XML. Each sidecar is limited to 16 KiB,
and the name attribute to 4 KiB. Core retains the verified name and record
digests with the descriptor. The CLI inspection returns that name even if
the files are later edited. If the record is missing, unreadable, ambiguous,
or malformed, reading `Name` raises `RunMat:buildplan:ProjectUnavailable`.
The inspection can still report its verified root and load status. Core
does not substitute the marker stem, directory name, or an empty string.
The format evidence does not establish a `Description` record or the
default value when no authored name exists; those paths remain unsupported.

## Use the captured authority

The native provider searches for a unique marker without returning an entire
directory listing. The attenuated read scope must remain active through each
filesystem operation. A filtered or unqualified provider cannot certify that
no marker exists; neither does a failed or denied scan. Core also refuses
ambiguous markers, invalid XML, symlinks that redirect a descriptor, and unknown
layouts. It caps directory scans at 16,384 visited entries, XML nesting at 256,
and reads at 16 KiB for the marker and 16 MiB for the definition. Running out of budget produces
an unavailable observation, not absence. Descriptor files need a provider
that can read from a retained, size-bounded handle.

An inline or portable BuildFile source has no captured filesystem observation.
A captured BuildFile records a verified descriptor, an observed absence throughout the
search, or a specific error with its path and I/O classification. Compilation
uses that observation after the host installs its RunMat package graph. Plan
authoring and the task runner keep the same BuildFile capture. They do not
recheck a later CWD, file, or project registration when creating task context.

## Project verified absence into the language

Authoring and `TaskContext.Plan` now use the same projection from the original
BuildFile capture. If the captured search confirms absence, the Plan stores a
typed empty `matlab.project.Project` object array. The project class inherits
`handle` as documented in the pinned reference. The runtime uses the [standard
empty object shape](https://www.mathworks.com/help/matlab/ref/empty.html) of
0-by-0. The exact empty shape returned by R2026a `Plan.Project` still needs a
local MATLAB observation. Plan edits preserve this read-only property.

A detected project without a retained inspection, or an unavailable observation, raises
`RunMat:buildplan:ProjectUnavailable` when code reads the property. The runtime
does not turn a failed or denied probe into absence. Outside BuildFile
authoring, the native interpreter captures the current folder and its
selected read scope for `buildplan()` or bare `buildplan`. It runs the same
descriptor search from that folder without selecting a BuildFile. A confirmed
absence produces the same typed empty array. No empty or standalone
projection grants filesystem or lifecycle authority.

## Select the original lifecycle for a positive result

Each verified descriptor has its own identity and a weak lease on the
discovering session. `SelectedBuildPlan::select_captured_project` asks the
selected host for an already retained lifecycle owner for that exact capture.
An equal path or equal descriptor digests cannot substitute for that identity.
The capture records the original selection once; replacing the host or
retiring its owner cannot make an old Plan follow a new owner. The selection
does not keep the host, session, or lifecycle alive. Application hosts must
provide their own lifecycle. Restricted executions cannot borrow it from the
session's presenter.

The selected view gets `RootFolder` from the captured root. Loaded state and
read-only permission come from the lifecycle owner as separate observations.
The [pinned Project reference](https://www.mathworks.com/help/releases/R2026a/matlab/ref/matlab.project.project.html)
gives different values for `ReadOnly` in its description and closed-project
example, so the descriptor cannot establish that property. Selection does
not read the filesystem, open a project, run hooks,
or replace a RunMat package graph.

### Inspect a project from the native CLI

Pass the absolute canonical project marker explicitly:

```sh
runmat buildtool --build-file /work/project/buildfile.m --matlab-project-file /work/project/example.prj --tasks
```

The marker must match the descriptor already captured with that exact BuildFile.
The command checks the original read scope and marker before resolving RunMat
packages. It does not open the supplied path again, search from a new current
folder, or accept an unrelated marker with equal content.

The standalone CLI holds a read-only inspection lease. It does not open a MATLAB
project or run project startup or shutdown files. Core verifies that the
authored Plan retained the inspection before it lists or runs tasks. Releasing
the lease at command exit retires the observation; a later command must make
its own capture. An installed application host or restricted invocation cannot
use this standalone inspection route. The option does not change which files
tasks can read or write.

With this explicit CLI option, `Plan.Project` and
`TaskContext.Plan.Project` share the one scalar, non-durable Project handle
owned by the closed inspection. `RootFolder` reports the captured project
root, `Name` reports the captured authored name when verified, and
`ReadOnly` reports the CLI inspection policy. The
[R2026a `isLoaded(proj)` query](https://www.mathworks.com/help/releases/R2026a/matlab/ref/matlab.project.project.isloaded.html)
returns a logical scalar. It is false for this closed inspection. The query
requires the original live scalar handle; an empty, foreign, or retired
receiver cannot report a load state. `isvalid` checks the exact run session
and inspection lease. Clearing a variable does not end the command's inspection.
Command exit retires its value, and a later inspection cannot revive it.
The closed inspection does not provide editing, a project inventory or an
open-project lifecycle.

The R2026a oracle still needs to establish how MATLAB's retained Project
references compare and behave after close or reopen. Load other properties
from the admitted descriptor store or a selected open-project owner. Keep
opening and startup separate from lookup. The
[R2026a `buildtool` reference](https://www.mathworks.com/help/releases/R2026a/matlab/ref/buildtool.html)
specifies that the MATLAB session opens the containing project before
authoring and leaves it open after the build. The
[`Plan.load` reference](https://www.mathworks.com/help/matlab/ref/matlab.buildtool.plan.load.html)
also specifies opening before authoring. In contrast, [`Plan.run`](https://www.mathworks.com/help/matlab/ref/matlab.buildtool.plan.run.html)
closes a project that it opened for the build. The explicit RunMat CLI
inspection does not implement these behaviors.

### Stock project-opening admission

Keep the closed inspection separate from permission to execute startup
files. A normal `runmat buildtool` invocation selects the BuildFile and
its task actions. An ancestor `.prj` may name additional executable
inputs outside the BuildFile folder. Reading that descriptor or
installing the BuildFile's RunMat package graph does not authorize those
inputs. The `--matlab-project-file` flag continues to request a closed,
read-only inspection.

To enable automatic opening, the native host must explicitly approve the
captured project root and its ordered startup inputs for execution. Bind
approval to the current session, selected provider, canonical marker,
descriptor and startup digests. Pass the approved capture to the existing
Core opening owner before it authors the BuildFile. A denied, unsupported
or changed capture must fail a requested opening without running any of
its hooks. A BuildFile with verified absence still runs without a Project.
The same approval rule applies to a future `Plan.load` or `Plan.run`
entry; the lifecycle owner decides whether to retain or retire the open
Project. Until a stock host supplies this approval, automatic opening
remains a selected Core operation.

### Retain a language Plan across calls

The foreground `buildtool` command consumes one call. It resolves the
original command words after ordinary callable resolution, then captures,
compiles and runs the exact selected BuildFile. The command's frame retires
with the original interpreter. A later call cannot reuse that frame.

`Plan.load()` [starts in the current folder](https://www.mathworks.com/help/matlab/ref/matlab.buildtool.plan.load.html).
It does not search parents the way a bare BuildTool command does. An
explicit file or directory selects the actual file before compilation.
The selected native Core loader authors in the selected BuildFile folder
through the original read-only filesystem view. It returns an editable Plan
that retains the original BuildFile and admitted callbacks. The value carries its
retention outside the public properties, so copying the Plan keeps the
source while copying its `RootFolder` text does not. The original session
must still be live. A later selected run validates the current value's
defaults, named task replacements, descriptions, and dependencies against
the retained authored plan. It then acquires a fresh invocation with the
original filesystem selection and runs the original callbacks. It never
reopens the BuildFile or derives authority from its pathname.

In the selected BuildFile, use
`plan("taskName").Actions(end+1) = @nextAction` to append a
[Task action](https://www.mathworks.com/help/matlab/ref/matlab.buildtool.taskaction-class.html)
after the existing actions. To replace one action, assign to its position.
The right-hand side must supply one action admitted by this BuildFile.
The property remains a `TaskAction` row, including after the first append.
An index past the next position leaves the original task unchanged.
This route covers ordinary Tasks; it does not add custom or built-in Task
subclasses.

The loader accepts a BuildFile whose lack of a Project is established by
the captured read. A Project-associated capture must already carry its
exact admitted open Project. A descriptor alone cannot open a Project or
run startup. A loaded Plan is not portable or accepted in
generic MAT or durable-workspace serialization. The ordinary detached
`buildplan()` value still has no executable source lease. In a selected
native foreground script, `matlab.buildtool.Plan.load` uses the ordinary
static method resolver, with or without parentheses. This language route
retains the admitted interpreter definitions with the Plan, without
retaining the invocation or its cancellation state.

[`Plan.run`](https://www.mathworks.com/help/matlab/ref/matlab.buildtool.plan.run.html)
uses the current Plan's task names and dependencies, including edits made
after load. It also returns a `BuildResult` with the observed build and
task outcomes and durations. The native Core graph runner can return an
internal observation of the tasks that ran, explicit skips, and tasks
left pending after a failure. It measures elapsed time and retains the
original action error. Argument validation, graph admission, and
cancellation still return errors without a receipt. The command stops
at the first task failure by default. Use
[`buildtool -continueOnFailure`](https://www.mathworks.com/help/releases/R2026a/matlab/ref/buildtool.html)
in a native script or `runmat buildtool --continue-on-failure` in the
terminal to run the remaining independent tasks. Their effects remain
visible. Tasks that depend on a failure, directly or indirectly, do not
run. The command still reports the first task error; the terminal exits
unsuccessfully. Argument errors, cancellation, and loss of the selected
execution authority stop either form immediately.

The graph receipt can now project a scalar `matlab.buildtool.BuildResult`
in its issuing session. It exposes logical `Failed`, the measured scalar
`duration`, and a row of `matlab.buildtool.TaskResult` values, including
an empty typed row when no task was scheduled. Each task reports its
name, outcome, duration, and typed
[`TaskSkipReason`](https://www.mathworks.com/help/matlab/ref/matlab.buildtool.diagnostics.taskskipreason-class.html).
An explicit skip reports `UserRequested`; a proved transitive dependency
on a failed task reports `DependencyFailed`. A task that ran has an empty
enumeration. The serial runner does not check incremental inputs, so it
does not emit `UpToDate` skips. The runner keeps the original action error
in its internal receipt. The result classes have no direct constructor
and no generic durable-workspace or MAT codec.

Core refuses to project an unrelated task left pending by fail-fast
execution: an earlier failure alone does not establish its skip reason.
Environment setup and teardown failures still pass through the existing
error path; the serial receipt does not supply their BuildResult fields.
In the selected native foreground interpreter, `plan.run()` and
`run(plan)` run default tasks; pass one task-name vector, character vector,
or cell vector of character vectors to select tasks instead. The runner
reports each actual start and reported task failure through the normal
console and returns the typed result. The build reuses the loaded Plan's
captured executable and original callbacks. It never searches for a file
named by `RootFolder` or by a task. No source path is passed to this method.

Use `Skip="check"` to skip a task while allowing its dependents to run.
Use `ContinueOnFailure=true` to continue independent work after an action
fails. Its direct and indirect dependents receive `DependencyFailed`.
That option accepts logical or numeric scalar zero or one. When no task
name was supplied and `Skip` is the first option, pass a string vector or
character vector. The compiler currently passes names and values as
ordinary arguments, so a leading cell-valued `Skip` is indistinguishable
from a task named `Skip` with positional task arguments. An explicit task
name or an earlier unambiguous option permits a cell vector of character
vectors.

The selected runner can bind task arguments when its caller supplies authored
argument positions. A flat cell vector supplies the same inputs to each named
task. A vector of nested cell vectors supplies one group per named task in
request order; use an empty group to pass no extra inputs. Only explicitly
named tasks receive arguments. Dependencies that were not named receive their
usual `TaskContext` input. When the graph invokes a named task as a prerequisite,
it uses that task's original requested group. Repeating a name with grouped
arguments is rejected because the graph invokes each task once. MATLAB R2026a
behavior for duplicate names with conflicting groups has not been verified.
Nonempty argument groups require one selected action per task. The reference
examples cover that form; distribution across multiple actions is unverified.

Compiled language calls still need to deliver these positions to the runner
before those task argument forms are available in stock. Legacy calls keep the
existing ambiguity check. The full setup/teardown report and incremental
results remain unavailable. The separate BuildTool command supports serial
skip and defaults to fail-fast. A Project opened for `Plan.run` must retire
when that run ends; a Project retained by an approved load must remain
open with the session. These language methods do not open a Project
without a host grant and are unavailable on hosts that lack foreground
admission.

## Retain fixed-path startup inputs without opening the project

An R2026a [example collection pointer](https://github.com/mathworks/traction-emotor-control-software-architecture/blob/be4847eca805905bba4088bd9f334a2b1c0a8a5d/resources/project/root/KAXfQgCar2Yb8zOxgvf9hdmLP1Ep.xml)
selects the project's root `EntryPoints` collection. Its
[startup record](https://github.com/mathworks/traction-emotor-control-software-architecture/blob/be4847eca805905bba4088bd9f334a2b1c0a8a5d/resources/project/KAXfQgCar2Yb8zOxgvf9hdmLP1E/lmkKOmlh5SWy80kV1YKwVkJwrBUd.xml)
contains a project-relative `File` and a `StartUpPrev` extension. The
[pinned MathWorks reader](https://github.com/mathworks/data-explorer-core/blob/v1.60.0/src/datamodel/parser/ProjectParser.ts)
describes both an explicit `HEAD` and an omitted link on the first entry.
Core follows the predecessor chain. It refuses multiple heads, forks,
unknown predecessors and cycles instead of using directory order.

The fixed-path name and startup reads share the bounded sidecar reader and
the same root pointer capture. Each directory is capped at 256 direct entries
and each metadata document at 16 KiB. The startup capture accepts up to 16
UTF-8 `.m` files of at most 256 KiB each. The original provider must admit
each normalized project-relative path; files, metadata and intermediate
directories cannot redirect through symlinks. The capture retains the bytes,
their digests and the entry-point metadata digests in order. A known basic
shortcut or shutdown entry does not become a startup input. An incomplete
store, unsupported layout or target type, or denied input leaves the startup
sequence unavailable without changing the verified project identity or name.
The readback is internal to the original live session. It does not publish
the language `StartupFiles` property. A verified startup chain is only one
part of the opening admission.

The [R2026a startup reference](https://www.mathworks.com/help/releases/R2026a/matlab/ref/matlab.project.project.addstartupfile.html)
distinguishes running `.m` and `.p` files, loading `.mat` files, and
opening models. The selected native Core opening supports only an admitted
fixed-path project with executable UTF-8 `.m` scripts and default settings.
The [empty root settings record](https://github.com/mathworks/traction-emotor-control-software-architecture/blob/be4847eca805905bba4088bd9f334a2b1c0a8a5d/resources/project/rootp.xml)
and the canonical marker and manifest must be present. Opening refuses
project path and working-folder collections, project references, extensions,
unknown root entries and shutdown actions. These restrictions apply to
opening, not to ordinary closed descriptor inspection.

The qualification host can call
`RunMatSession::execute_captured_build_tool_with_project_open` to run the
retained scripts before authoring. Core uses the foreground script request
owner, preserving the session base workspace and the caller's cancellation.
The provider's existing execution-directory scope starts in the project root.
Opening never changes the process working directory. A failed startup
prevents authoring and does not publish a Project. Effects from scripts
that already ran are not rolled back. After startup succeeds the session
keeps its open Project, including if the following build fails, until that
owner is explicitly closed or disposed.

`run_selected_build_plan_with_project_open` opens against the original
retained file and supplies that Project in the task context. It retires its
temporary lease on success, error, cancellation or drop. It does not
retire a previously opened exact Project. This selected path refuses to
replace a different retained capture, even at the same path; replacing an
open Project needs the licensed close/reopen and failure witness. A retired
receiver cannot follow a successor. No stock CLI, `openProject`, or
`Plan.run` language entry is enabled by this work. The existing
`--matlab-project-file` inspection still stays closed.

The `function_file_excludes_primary_from_localfunctions` fixture checks native
discovery and then exercises the empty property during actual selected
BuildFile authoring and task execution, including after edits. The
`captured_leaf_task_receives_typed_context_and_original_read_scope` fixture
checks that an unqualified provider cannot return an apparent empty project.
`selected_project_lifecycle_requires_the_exact_descriptor_session_and_host`
checks both host-reported property states, equal-byte capture refusal, host
and session replacement, and inspection lease retirement without rebinding.
The CLI fixture `buildtool_lists_and_runs_the_nearest_selected_buildfile` checks
inspection through the normal executable, property and load-status reads during
authoring and task execution, a malformed name record, clearing a handle
variable, refusal of an unrelated marker,
and a fresh invocation against the same descriptor. The fixture's intentional
erroring startup script must not run. The Core capture fixture also checks the
two startup head spellings, linked order, immutable source replacement, and
refusal of a cycle, escaping path, unsupported type, and foreign session.
The selected opening assertions observe startup effects before authoring,
success against original script bytes after replacing the file, unsupported
settings refusal before effects, failed startup, and persistent versus
temporary retirement.
The CLI fixture's ordinary script uses the
same CLI binary to check standalone typed-empty readback and to distinguish
an unprojected folder from one with a detected or invalid descriptor.
