# RunMat Command Line Interface (CLI)

The RunMat CLI is a fast and easy way to run `.m` files locally, open an interactive REPL, inspect runtime behavior, and work with remote project filesystems.

Install RunMat first if the `runmat` command is not already on your `PATH`. See [Installation](/docs/get-started/install) for install options.

To check the version of RunMat, run:

```bash
runmat --version
```

## REPL

Run `runmat` with no command to open the interactive REPL.

```bash
runmat
```

You can also start it explicitly:

```bash
runmat repl
runmat repl --verbose
```

The REPL keeps one session alive, so variables remain available between prompts.

```matlab
A = magic(3)
sum(A)
```

REPL commands:

| Command | Use |
| --- | --- |
| `help` | Show REPL help. |
| `exit`, `quit` | Leave the REPL. |
| `.info` | Show runtime information. |
| `.stats` | Show execution statistics. |
| `.gc`, `.gc-info` | Show garbage collector statistics. |
| `.gc-collect` | Force a major collection. |
| `.reset-stats` | Reset execution statistics. |
| `!cmd` | Run `cmd` in the platform shell and print stdout/stderr. |

Shell escapes are local CLI REPL behavior. A line such as `!pwd` runs `pwd` through the host shell without submitting it to the RunMat parser. Non-zero shell exits are reported at the prompt and do not close the REPL. `.m` scripts and other hosts do not treat leading `!` as a shell escape.

The REPL also accepts piped input:

```bash
printf "1 + 1\n" | runmat repl
printf "!pwd\n1 + 1\n" | runmat repl
```

## Run

Run a local `.m` file by passing the path directly:

```bash
runmat analysis.m
```

The explicit form is:

```bash
runmat run analysis.m
```

Call setup and cleanup functions explicitly. The CLI currently skips `startup.m` and `finish.m` alongside a script. Calling `exit(17)` from a script currently raises `RunMat:UndefinedFunction`.

`runmat run` also runs `.fea` study and parametric sweep files:

```bash
runmat run studies/bracket_static.fea
runmat run --json studies/bracket_static.fea
```

The default `.fea` output is a concise run summary with the `run_id`, quality status, evidence path, and a `fea.results("<run_id>")` post-processing hint. Use `--json` when automation needs structured output.

Local `.fea` runs mesh and solve offline. They need no sign-in, organization or connection to RunMat Server. Only cluster runs (`--cluster`) connect to the server.

RunMat also resolves configured project entrypoints. If a project has `runmat.toml` with an entrypoint named `main`, this works:

```toml
% runmat.toml
[entrypoints.main]
path = "src/main.m"
```

```bash
runmat run main
```

See [Projects](/docs/get-started/projects) for project layout and entrypoint configuration.

For relative source paths, RunMat can infer a missing `.m` extension:

```bash
runmat run src/main
```

Execution uses the same session pipeline as other hosts: parse, lower, compile, run, emit streams, update workspace, and report structured diagnostics.

## Compile

Compile a `.m` script or a function with no required inputs into an executable for the current computer:

```bash
runmat compile main.m -o main
./main
```

On Windows, use `-o main.exe` and run `.\main.exe`. The executable includes the program and its RunMat execution runtime. Deployment still needs the native libraries enabled in the build, such as HDF5; it does not need the RunMat CLI or an SDK directory.

### Prepare the compile-time runtime

The first compile asks to install the matching AOT runtime pack if it is missing. Accept to download, verify and cache it, then continue the compile. Ordinary `.m` execution never requests this pack.

For an unattended build, install the pack first:

```bash
runmat aot install
runmat compile main.m --offline -o main
```

Alternatively, pass `--install-aot-runtime` to authorize installation during compilation. Without prior installation or this flag, a noninteractive compile reports the missing pack and exits.

To provision an offline machine, transfer the exact version-and-target pack from the RunMat release and run `runmat aot install --offline --from PATH`. RunMat checks both downloaded and cached packs against the manifest embedded in the CLI.

### Select sources and linking behavior

Compilation uses the shared project/package composition, HIR, MIR, static analysis, builtin catalog and Native IR. Functions in the entry file and configured source roots retain their program identities. List stable cross-directory sources under `[sources].roots`; `addpath` during execution cannot add source to an executable that has already been linked.

The default policy, `native-specialized`, selects exact reachable builtin bindings with ordinary archive extraction and platform dead stripping when runtime capabilities and complete reachability/catalog analysis permit it. Otherwise it retains runtime builtin discovery.

Use `--policy=closed-world` when every runtime target can be proven. This policy links the exact reachable catalog-backed bindings. Unknown calls, dynamically extensible targets and builtins without an exact native binding produce a diagnostic. The resulting runtime omits parser, compiler, VM, JIT and object-emission code while retaining the HIR/MIR operation schema needed to decode Native IR.

The reserved `dynamic-runtime` and `portable` policies currently return capability diagnostics. Their intended products are an executable with a frontend and dynamic source loader, and a target-independent artifact, respectively.

### Inspect and troubleshoot a compile

`--optimization=none|size|speed` selects native object optimization; `speed` is the default. The host linker needs a supported C/C++ toolchain and the native development libraries used by the RunMat build. Use `--linker PATH` to select a driver.

`--explain-link` reports retained program functions, builtin bindings, classes, method boundaries, providers, extensions and runtime families, including direct, finite-dynamic and unknown reachability reasons. `--link-plan-json PATH` writes the same report with program, archive, catalog, target, policy and capability identities. Closed-world reports also identify binding variants and their native symbols.

Temporary objects, the decoded archive and linker response files are private and removed after linking. Use `--keep-temps` to inspect them. `--force` permits replacing an executable or JSON link plan; the previous output remains intact until publication succeeds.

Before linking, RunMat validates the pack against the host target, native ABI, schemas, RunMat version, runtime identity and builtin catalog. For source development, use the [two-phase build helper](/docs/runtime/development/build-system#native-standalone-runtime): plain `cargo build` provides ordinary execution without a compile-time distribution manifest.

See [Native Compilation](/docs/runtime/getting-started/cli#compile) for platform requirements, source-closure rules, composition policies and failure diagnosis.

## Check

Use `runmat check` before running a `.m` script or `.fea` study:

```bash
runmat check analysis.m
runmat check --path ./toolbox analysis.m
runmat check -D warnings analysis.m
runmat check --json analysis.m
runmat check studies/bracket_static.fea
runmat check --json studies/bracket_static.fea
```

For `.m` files, check runs the same parser, HIR and MIR lowering, static analysis, source lookup, and compile validation used by editor tooling without executing the script. It reports syntax and semantic errors, proven type or shape incompatibilities, and function calls that cannot be resolved from builtins, the file, or the configured project sources. `--path DIRECTORY` adds an explicit MATLAB lookup root for the check and may be repeated.

Dynamic MATLAB behavior is reported without being rejected by default. For example, a function that is not present in the static source catalog produces a warning, and a call after `addpath` identifies that path mutation as the reason the final target must be selected and loaded at runtime. This warning describes a supported dynamic execution boundary, not an execution failure; use `[sources].roots` or `--path` when the target should participate in static cross-file analysis. Warnings leave the command successful, while errors return a nonzero exit code. Use `-D warnings` (or `-D warning`) when CI should also return nonzero for any warning.

The default output is human-readable and includes diagnostic codes, source locations, related causal locations, notes, and help. For `.m` files, `--json` emits the stable `schema_version: 1` envelope with an explicit `outcome` (`clean`, `warnings`, or `failed`), per-domain analysis completeness, structured diagnostics with byte and line/column spans, and summary counts. A failed check still emits that JSON payload before returning nonzero.

For `.fea` files, check loads geometry, resolves selectors, validates the study or sweep, and builds the solve plan without running the solver.

FEA JSON mode returns structured validation and plan payloads for CI and tooling.

### Project sources

If `main.m` calls `toolbox/helper.m`, add the helper directory to the check:

```bash
runmat check --path toolbox main.m
```

A helper beside `main.m` is discoverable without `--path`. For a project-wide
setting, configure source roots in `runmat.toml`:

```toml
[package]
name = "check-example"

[sources]
roots = ["toolbox"]
```

Then use `runmat check main.m`. The CLI checks that entrypoint and its statically
reached source closure; it does not recursively check independent scripts.
Cross-file diagnostics retain each source's location. Verbose and JSON output
identify partial analysis of unknown inputs, recursion or conditional calls.

The check does not execute `addpath`. A call whose resolution depends on a runtime
path change reports `RM-RES0002`; configure a source root or use `--path` to make
the helper available during analysis. JSON reports that coverage as
`runtime_dependent`.

### Reading diagnostics

Diagnostic codes, source locations and help text describe the problem. For
example, a call to an unavailable `definitely_missing` function reports:

```text
warning[RM-RES0001]: cannot find function `definitely_missing`
 --> missing.m:1:9
```

Check the spelling and put the function beside the script or in a configured
source root. This warning exits successfully by default; `-D warnings` makes it
fail the check.

For `A = ones(2, 3); B = ones(4, 2); C = A * B;`, the check reports
`RM-TYPE-MATMUL`: the inner dimensions 3 and 4 differ. Change the matrix dimensions
to match the intended calculation. Syntax errors, such as `value = ;`, report
`RunMat:ParseError` with the source location.

### Exit status and automation

| Result | Exit status |
| --- | --- |
| No errors or warnings | `0` |
| Warnings, without `-D warnings` | `0` |
| Errors, or warnings with `-D warnings` | `1` |

Treat any nonzero status as failure; argument and startup failures may use other
nonzero values. To save JSON while preserving the command's status:

```sh
status=0
runmat check --json -D warnings analysis.m > check.json || status=$?
cat check.json
exit "$status"
```

Keep stderr separate from the JSON. Analysis failures emit the diagnostic report;
startup, argument or file-loading failures may occur before a report is available.
`outcome` is `clean`, `warnings` or `failed`. A `partial` analysis domain describes
coverage and does not itself fail the check.

Diagnostics retain source IDs, byte offsets and line/column coordinates, including
related locations in other files. The `sources` array maps IDs to paths without
embedding file contents. When source text is unavailable, paths and line/column
coordinates are `null`, while byte offsets and source identity remain available.
`analysis_incomplete_sources`, `call_context_budget_exhausted` and
`call_context_precision_withheld` describe composition and call-analysis limits.

For checks through the public SDK, see [JavaScript and browser checks](#javascript-and-browser-checks).

## Pass Runtime Options

Global options apply to the REPL, local scripts, and most commands.

```bash
runmat --no-jit analysis.m
runmat --gc-preset low-latency analysis.m
runmat --plot-headless analysis.m
```

Common options:

| Option | Use |
| --- | --- |
| `--config PATH` | Load a specific `runmat.toml` or `runmat.json`. |
| `--color MODE` | Control ANSI styling for human output (auto | always | never). |
| `--debug` | Enable debug logging. |
| `--log-level LEVEL` | Set log verbosity. |
| `--verbose` | Print more execution detail. |
| `--offline` | Resolve packages only from locally available content. |
| `--locked` | Require an existing, current `runmat.lock`. |
| `--frozen` | Require the lock and prohibit network access or lock mutation. |
| `--no-jit` | Disable native JIT compilation. |
| `--jit-threshold N` | Accepted but does not control native tiering. |
| `--jit-opt-level LEVEL` | Accepted but does not select native compiler optimization. |
| `--gc-preset PRESET` | Select a GC tuning preset. |
| `--gc-young-size MB` | Override young generation size. |
| `--gc-threads N` | Override GC worker count. |
| `--gc-stats` | Collect GC statistics. |
| `--plot-mode MODE` | Select plotting mode (auto | gui | headless). |
| `--plot-headless` | Force headless plotting. |
| `--plot-backend BACKEND` | Select plotting backend (auto | wgpu | static | web). |

Local scripts and the REPL use one native window host on the OS main thread.
Command and interpreter lanes each use a 64 MiB stack. In `auto` mode,
redirecting stdout preserves native plotting when a display is available.
On Linux and other Unix platforms except macOS, a nonempty `DISPLAY`,
`WAYLAND_DISPLAY`, or `WAYLAND_SOCKET` selects a display candidate. The window
backend validates and connects to it. `CI`, `GITHUB_ACTIONS`, `HEADLESS`,
and `NO_GUI` disable automatic native plotting when present.
An SSH session without a display candidate also uses static rendering.
`--plot-mode gui` explicitly selects native plotting and reports a missing
Unix display as an error. `--plot-headless` and `--plot-mode headless` create
no native event loop and use static rendering. Static export still requires
a supported graphics provider. Remote execution and hidden worker modes do
not acquire the CLI's native window host.
Library callers of `run_cli` use static rendering in Auto mode unless they
supply the explicit OS-main owner; explicit Gui requires that owner.

Configuration is resolved from built-in defaults, project files, environment variables, and CLI flags. CLI flags have the highest precedence. See [Configuration Reference](/docs/runtime/getting-started/config).

`--jit-threshold N` and `--jit-opt-level LEVEL` are parsed and retained as configuration, but do not select compilation triggers or native compiler optimization. Native tiering tracks function and loop activity, profiles of runtime representations, and compilation budgets. Placement separately chooses among eligible implementations. See [JIT Compilation Pipeline](/docs/runtime/jit/pipeline). Enabling JIT permits native execution but does not force a particular tier or provider route.

JIT and acceleration settings are independent. With `--no-jit`, the VM can still use supported GPU operations and fusion. Set `[runtime.accelerate].enabled = false` when measuring execution without acceleration.

## Clusters and Remote Jobs

Create a cluster once, join the machines that will execute work, then add
`--cluster` to your usual run command. On your computer, sign in as an
organization administrator and create the cluster:

```bash
runmat login
runmat cluster create --name engineering
```

On the machine joining the cluster, sign in with an authorized account or supply
its API key through `RUNMAT_API_KEY`, then join by name:

```bash
runmat login
runmat cluster join engineering
```

Leave that terminal running to accept work. Back on your computer, confirm the
node is active, select a Server project if needed, and run your script from its
local project directory:

```bash
runmat cluster nodes engineering
runmat project select PROJECT_ID
runmat analysis.m --cluster engineering
```

RunMat trusts the authenticated Server to identify the execution machine,
verifies its signed run/allocation evidence, and encrypts the workload automatically.
`runmat run analysis.m` uses the same path. Omit `--cluster` to run locally.

The command waits for completion. Add `--detach` to return after submission:

```bash
runmat analysis.m --cluster engineering --detach
runmat job show RUN_ID
runmat job attach RUN_ID
runmat job cancel RUN_ID
```

Join authorizes machine registration with your signed-in account or API key.
Cluster commands use names. `--org` is optional with a selected or single authorized
organization; interactive commands ask when the choice is ambiguous.

For background services, automation/JSON output, organization selection,
cluster-name rules, dependency locking, draining and organization recovery, see
[Remote Execution](/docs/runtime/execution/remote). These are separate from the
normal create → join → run flow.

For independent endpoint verification, supply `--trust-identity FINGERPRINT` or
set `RUNMAT_TRUST_IDENTITY`. Explicit pins remain strict. See the guide's
[encryption and trust details](/docs/runtime/execution/remote#encryption-and-independent-identity-verification).

## Packages

Package resolution is available directly and is also applied automatically by run, REPL, check, benchmark, and bytecode workflows:

```bash
runmat package resolve
runmat package fetch
runmat package update
runmat package tree
runmat package why DEPENDENCY
runmat package vendor
runmat package cache status
runmat package cache gc
runmat package cache prune
```

`resolve` creates or refreshes `runmat.lock`; `fetch` fills missing immutable cache content without selecting a newer locked commit; and `update` is the explicit operation that may advance a branch or tag. `tree` and `why` project the same resolved graph used by execution and static analysis. `vendor` writes project-local dependency copies plus a workspace-root `runmat-vendor.json`; frozen execution requires and verifies that record for live path dependencies. See [Projects](/docs/get-started/projects) for Git syntax, lock modes, browser behavior, cache recovery, and vendoring.

## Test Projects

`runmat test` discovers MATLAB-style script, function, and class tests semantically, selects them without executing test bodies, freezes the package graph and source revision, and runs the resulting immutable plan:

```bash
runmat test
runmat test tests/solver --name convergence --tag fast
runmat test --jobs 4 --isolation process --report junit
runmat test --coverage --coverage-format lcov
runmat test --cluster engineering --max-workers 8
```

Runtime and test dependency groups are resolved together before discovery. The default native isolation is a fresh killable process; `session` and `none` are explicit weaker modes. Reports, captured output, diagnostics, artifacts, retries, cancellation, and coverage are projections of one deterministic event/result stream. Human, JSON, JUnit, and TAP reports are supported, as are JSON, LCOV, Cobertura, and HTML coverage reports. Exact options and defaults are available from `runmat test --help`.

`--report-dir` places requested reports directly in that directory (for example, `test-results.json`, `test-results.xml`, and `coverage.lcov`). A later run may replace only the same requested report filenames; other files are left alone. Run-scoped artifact copies remain in hashed subdirectories for manifest identity and safe per-run cleanup.

The same portable discovery, plan, coordinator, result, and coverage authorities back `runtests`, browser Web Worker execution, and Desktop. Test snapshots retain the project's `[runtime.language].compat` policy through discovery and execution, including isolated workers. CLI test workers inherit the resolved JIT, acceleration and foreign-runtime settings. Browser hosts use fresh dedicated Web Workers as their strongest available isolation and preserve selected source and fixture bytes in an immutable worker-local filesystem snapshot.

Process workers receive platform startup variables and any parent variables explicitly selected with `--allow-env NAME` or `[test].environment-allowlist`. Set `[runtime.foreign.python].executable` to pin interpreter selection; use `--allow-env PATH` when tests intentionally need the parent's command lookup path.

Remote tests use the same coordinator through the general execution scheduler and encrypted execution control/data plane. `--cluster` overrides `[test.cluster].profile`, `--queue` overrides `[test.cluster].queue`, and `--max-workers` caps concurrent remote fixture groups. Endpoint identity comes from authenticated Server admission; optional `--trust-identity` or `RUNMAT_TRUST_IDENTITY` adds independent pinning. Workload content is encrypted after the signed evidence is verified. The Server receives the coarse metadata needed to coordinate execution, not the plaintext test content or detailed results.

Remote jobs carry an exact compiled program artifact and frozen package identities inside the encrypted execution bundle, without source bytes or a project handoff. Drivers and workers validate the artifact, target, package graph, and source revision identities and execute it without reconstructing a source tree. Remote tests retain the separate source-project closure they need for fixtures, dynamic test discovery, and source-aware reporting; workers validate and materialize those verified logical objects into a private read-only source root. Package resolution and private-package decryption happen only on the submitting client in both cases, so remote workers need no Git, Server-project, registry, or package-decryption credentials and cannot silently select a different dependency.

## BuildFile Tasks

Run an existing BuildFile from a native terminal:

```bash
runmat buildtool
runmat buildtool compile package
runmat buildtool --tasks
runmat buildtool --verbosity detailed test
runmat buildtool package --skip check
runmat buildtool --build-file tools package
runmat buildtool --help
```

Without `--build-file`, RunMat selects the nearest `buildfile.m` in the current directory or its parents. Pass a `.m` file or a directory containing `buildfile.m` to select it explicitly. RunMat evaluates the primary function to obtain its Plan. `--tasks` prints the authored names and descriptions without running any actions.

To inspect a MATLAB project while running its BuildFile, pass the absolute canonical `.prj` marker with `--matlab-project-file`. It must match the project descriptor captured for the BuildFile. During the command, the BuildFile and its tasks can read `plan.Project.RootFolder`, `plan.Project.ReadOnly`, and `plan.Project.Name` if the captured store supplies a verified name. Call `isLoaded(plan.Project)` to confirm the project is closed. The inspection does not open the project, run startup files, or change task filesystem permissions.

With no task names, the command runs the Plan's `DefaultTasks`. Dependencies run first, and each task runs at most once per invocation. A task depends on the tasks in its `Dependencies` and on every task whose `Outputs` it uses as `Inputs`: after `plan("archive").Inputs = plan("mex").Outputs`, `buildtool archive` runs `mex` and then `archive`. Each task starts at the BuildFile directory. A failed task stops execution and returns a nonzero exit status; it does not undo completed actions or writes. Use Ctrl+C to cancel the run.

Pass `--skip TASK` to omit that task's actions from this run. Repeat the option to skip more than one task. The Plan and its dependency order stay the same: prerequisites and dependents still run unless explicitly skipped. RunMat rejects unknown task names before it starts any task action. Use `--skip` with a run, not with `--tasks`.

The `runmat buildtool` terminal command runs local tasks serially. `--verbosity LEVEL` sets the output detail as `-verbosity` does below: `none`, `terse`, `concise` (the default), `detailed` or `verbose`, in any letter case, or `0` to `4`. Task arguments, `-init`, `-parallel` and `-ui` are available in the language `buildtool` command below.

A native foreground script can run the same tasks with the MATLAB `buildtool` command:

```matlab
buildtool                                  % run DefaultTasks
buildtool package -skip check              % run named tasks, skip one
buildtool fail check -continueOnFailure    % keep going after a failure
buildtool check test("tests",OutputDetail="concise")   % task arguments
buildtool check -verbosity Detailed        % None, Terse, Concise, Detailed or Verbose
buildtool -tasks                           % list tasks; -tasks all lists the same tasks
buildtool -buildFile 'tools'               % select another BuildFile or folder
buildtool -init                            % create a starter buildfile.m here
buildtool("package", "-skip", skipName)    % function form; arguments may be variables
```

Task arguments follow the task name in parentheses, with no space before the opening parenthesis. Each argument is quoted text (`"tests"` is a string, `'tests'` a character vector), a number, `true` or `false`. `Name=Value` passes the name as a string followed by the value. The task's action receives them after its `TaskContext` input, as `run(plan, "test", {"tests"})` does. A task that receives arguments must have exactly one action.

A run prints `** Starting name` before each task and `** Finished name` (or `** Failed name`) after it, then a summary:

```text
** Starting test
** Finished test

Build Successful:
    1 Task: 0 Failed, 0 Skipped
    0.042131 sec total build time
```

`-verbosity Terse` prints only the summary and task errors, `None` prints nothing, and `Detailed` or `Verbose` also gives the reason for each skipped task. `run(plan)` prints the same output at `Concise`.

`buildtool -init` writes a `buildfile.m` that creates `clean`, `check` and `test` tasks from the `matlab.buildtool.tasks` classes, and fails if the folder already has one.

A plan can mix `matlab.buildtool.Task` values with these built-in task classes. Each keeps its class in the plan, and `isa(task, "matlab.buildtool.Task")` is true:

- `matlab.buildtool.tasks.CleanTask` deletes every file and folder that the other tasks list in `Outputs`, and their stored up-to-date traces, so the next build runs those tasks again. A task argument limits it to the named tasks: `buildtool clean("archive")`, or `run(plan, "clean", {["mex" "archive"]})` for several. A task group name cleans every task in the group; an unknown name is an error.
- `matlab.buildtool.tasks.CodeIssuesTask(sourceFiles)` analyzes the source files (the plan root folder by default) and fails when the count of errors, warnings or information messages exceeds `ErrorThreshold` (default 0), `WarningThreshold` (default `Inf`) or `InfoThreshold` (default `Inf`). `Configuration` selects the Code Analyzer configuration: `"active"` (the default), `"factory"`, or the path of a configuration file. Suppressed issues are not counted. The task always runs.
- `matlab.buildtool.tasks.TestTask(tests)` runs the tests (the plan root folder by default) and fails when any test fails or is incomplete. `Tag="name"` runs only the tests with that tag. With `SourceFiles` set, the task declares the tests and source files as `Inputs` and is skipped while none of them changed.
- `matlab.buildtool.tasks.PcodeTask(source, outputFolder)` writes RunMat P-code files with `pcode`. A source file produces `<outputFolder>/<name>.p`. A source folder produces one P-code file for each `.m` file below it and keeps the folder structure; with `PreserveSourceFolder=true` the output also keeps the source folder's name. Each file that a wildcard pattern matches goes directly under the output folder. `Algorithm` is `"R2022a"` (the default) or `"R2007b"`. `PcodeFiles` lists the P-code files for the source files found when the task is constructed. The task is skipped while the sources, the P-code files and the BuildFile are unchanged.
- `matlab.buildtool.tasks.MexTask(sourceFiles, outputFolder)` builds one MEX file from the source files with `mex`, named `<outputFolder>/<Filename>.<mexext>`. `Filename` defaults to the name of the first source file, and `Options` (a string vector, such as `"-R2018a"`) is passed to `mex` after the source files. `MexFile` is a FileCollection of the MEX file and is the task's `Outputs`. The task is skipped while the sources, the MEX file and the BuildFile are unchanged.

```matlab
plan("clean") = matlab.buildtool.tasks.CleanTask;
plan("check") = matlab.buildtool.tasks.CodeIssuesTask("source", WarningThreshold=0);
plan("test") = matlab.buildtool.tasks.TestTask("tests", SourceFiles="source");
plan("test").Dependencies = "check";
```

`plot(plan)` draws the plan as a dependency graph in the current axes: one labeled node per task, and an arrow from each task to each task it depends on. A task depends on the tasks named in its `Dependencies` and on every task whose `Outputs` appear in its `Inputs`, so `plan("archive").Inputs = plan("mex").Outputs` draws an arrow from `archive` to `mex`. Tasks that no task depends on are in the top row. A plan with a dependency cycle raises `RunMat:buildplan:CyclicDependencies`. A task group is one node; `plot(plan, ShowAllTasks=true)` draws each member of a group as its own node.

A task group runs several tasks under one name. `plan("mex:explore") = task` adds the task `explore` to the group `mex` (and creates the group), and `plan("mex") = matlab.buildtool.TaskGroup([t1 t2], TaskNames=["explore" "yprime"])` stores a whole group. `plan("mex") = matlab.buildtool.tasks.MexTask.forEachFile(["explore.c" "yprime.c"], "output")` stores a group with one `MexTask` per source file, named `mex:explore` and `mex:yprime`. `plan("mex").Tasks` is the group's row of member tasks, and `plan("mex").Description` and `plan("mex").Dependencies` describe the group; the group's dependencies apply to each member. `buildtool mex` runs every member and `buildtool mex:explore` runs one; a task whose `Dependencies` include `"mex"` runs after every member, and `-skip mex` skips them all. `buildtool -tasks` lists a group as one line and `buildtool -tasks all` (`runmat buildtool --tasks all`) also lists the members. Groups nest through colon names: `plan("g1:t1") = task` and `plan("g1:g2:t2") = task` make `g1` hold the task `g1:t1` and the group `g1:g2`, `plan("g1:g2")` returns the inner group, and `buildtool g1` runs the tasks of both. The `TaskGroup` constructor takes tasks only; passing it a group raises `RunMat:buildplan:NestedTaskGroup`.

`buildtool -parallel` runs the build on the current parallel pool and starts a pool when none is open, as `gcp` does. A task starts only after every task it depends on has finished, so independent tasks run at the same time on different workers. Each task's actions run on one worker, which compiles the same BuildFile; built-in task classes (`TestTask`, `CodeIssuesTask`, `CleanTask`, `PcodeTask`, `MexTask`) and tasks with no actions run on the client. Up-to-date checks run on the client before a task is scheduled. The output shows `== Scheduled t2 (Worker 1)` when a task is sent to a worker, `== Completed t2 (Worker 1)` when the worker returns, and then `** Done t2`, or the error block and `** Failed t2`. The R2026a documentation does not describe failures in a parallel build; RunMat applies the serial rules. Without `-continueOnFailure`, no task starts after a task fails: tasks already running finish and are reported, every task not yet started is skipped, and the build fails with the first error. With `-continueOnFailure`, every task whose dependencies all succeeded still runs, the tasks that depend on a failed task are skipped, and the build still fails with the first error.

These statements request no output and leave `ans` unchanged. A variable, local function or path function named `buildtool` takes precedence, as in MATLAB. The language route requires verified absence of a MATLAB Project or an already admitted open Project for the exact capture. It does not grant permission to run startup files. In a script, `plan = buildfile` (a call to the `buildfile.m` function, as in the MATLAB examples) or `plan = matlab.buildtool.Plan.load` loads the BuildFile's Plan and `result = run(plan, ...)` runs it and returns a `matlab.buildtool.BuildResult`.

Engineering gaps in the language route, tracked for 0.7.3:

- `runmat buildtool` (the CLI subcommand) has no `--parallel` flag yet; use `buildtool -parallel` from a script or the command window.
- With `-parallel`, a task action receives its `TaskContext` as a value object on the worker, so `isa(context, "handle")` is false there.
- `-ui` warns (`RunMat:BuildTool:TestBrowserUnavailable`) and shows results in the Command Window, because RunMat has no Test Browser.
- The `CodeIssuesTask` option `Results`, and the `TestTask` options `Strict`, `Selector`, `SupportingFiles`, `TestResults` and `CodeCoverageResults`, are not available yet.
- An unsuppressed `plan` or `task` statement prints the compact `matlab.buildtool.Plan(props=4)` form instead of the MATLAB property list.

## Color and Terminal Output

RunMat uses restrained ANSI styling for human-readable diagnostics, help, headings, status messages, and summaries. The default `--color=auto` mode checks stdout and stderr independently, styles only streams connected to capable interactive terminals, and stays plain when output is redirected, `TERM=dumb`, or a non-empty `NO_COLOR` value is present.

Use the global color option before or after a subcommand:

```bash
runmat --color=never check analysis.m
runmat check analysis.m --color=never
runmat --color=always check analysis.m | less -R
```

An explicit `--color=always` or `--color=never` overrides the environment. Without an explicit option, a non-empty `NO_COLOR` disables color; `CLICOLOR=0` also disables it; and `CLICOLOR_FORCE` or `FORCE_COLOR` can request color for eligible human output. `NO_COLOR` takes precedence over those environment force variables. An empty `NO_COLOR` value is treated as unset.

Structured and byte-oriented output remains plain even under `--color=always`. This includes JSON, TOML configuration, bytecode, stable tab-separated remote listings, telemetry payloads, and raw remote file contents. RunMat also leaves MATLAB stdout and stderr, displayed MATLAB values, and REPL shell-command output unchanged.

## Emit Bytecode

Use bytecode output when debugging the compiler pipeline or checking what a script lowers into before execution.

```bash
runmat --emit-bytecode analysis.m
```

Write the disassembly to a file:

```bash
runmat --emit-bytecode bytecode.txt analysis.m
```

When bytecode emission is enabled, the script is compiled and disassembled instead of being executed.

## Capture Artifacts

For batch jobs, CI, and notebook-style hosts, the CLI can write a run manifest and exported figure images.

```bash
runmat \
  --artifacts-dir .runmat-artifacts \
  --capture-figures auto \
  --figure-size 1280x720 \
  analysis.m
```

The manifest records execution metadata, stream sizes, touched figure handles, figure export paths, JIT usage, and any error identifier. Figure capture writes PNG files under the artifact directory when figures are touched or when capture is forced on.

Artifact options:

| Option | Use |
| --- | --- |
| `--artifacts-dir PATH` | Directory for run artifacts. |
| `--artifacts-manifest PATH` | Exact JSON manifest path. |
| `--capture-figures MODE` | Figure export policy (off | auto | on). |
| `--figure-size WIDTHxHEIGHT` | Figure export dimensions. |
| `--max-figures N` | Maximum number of touched figures to export. |

## Inspect Runtime

Use these commands when filing issues, tuning performance, or checking what runtime configuration is active.

```bash
runmat info
runmat version --detailed
runmat gc stats
runmat accel-info
```

| Command | Use |
| --- | --- |
| `info` | Print version, runtime configuration, environment, and GC status. |
| `info --json` | Emit versioned JSON describing the runtime features compiled into this executable. |
| `version --detailed` | Print build details useful for support and bug reports. |
| `gc stats` | Print current GC counters. |
| `gc minor`, `gc major` | Force a minor or major collection. |
| `gc config` | Print current GC configuration. |
| `accel-info` | Print acceleration provider and telemetry details. |
| `accel-info --json` | Emit acceleration details as JSON. |

## Configuration

Generate a starter config:

```bash
runmat config generate -o runmat.toml
```

Inspect resolved configuration:

```bash
runmat config show --format toml
runmat config show --format json
```

Validate and locate config files:

```bash
runmat config validate runmat.toml
runmat config paths
```

`config generate` writes both project and runtime sections. If the destination already exists, the command returns an error and preserves the file.

## Benchmark

Benchmark a script or named entrypoint with repeated execution in one session.

```bash
runmat benchmark analysis.m --iterations 25
runmat benchmark main --iterations 25 --jit
```

The benchmark command performs warmup runs, then reports total iterations, JIT executions, interpreter executions, total time, average time, and throughput.

## Remote Projects

Remote commands connect the CLI to a RunMat server project. They are useful for hosted workspaces, shared project filesystems, and remote data layouts that should be mounted into local execution.

To read and write cloud object storage (`s3://`, `gs://`, `wasbs://`, `hdfs://`) or project files (`runmat-server://`) from a script, use the file functions directly; see [Read and Write Remote Data](/docs/runtime/fs/remote-data).

Authenticate first:

```bash
runmat login

# or explicitly specify the server URL

runmat login --server https://api.runmat.com
```

For automation, pass an API token:

```bash
runmat login \
  --server https://api.runmat.com \
  --api-key "$RUNMAT_API_KEY" \
  --project <project-id>
```

Alternatively, use environment variables to set the server URL and API token:

| Variable | Use |
| --- | --- |
| `RUNMAT_CONFIG` | Runtime config path. |
| `RUNMAT_SERVER_URL` | Remote server URL. |
| `RUNMAT_API_KEY` | Remote API token. |
| `RUNMAT_ORG_ID` | Default remote org. |
| `RUNMAT_PROJECT_ID` | Default remote project. |
| `RUNMAT_FS_SHARD_THRESHOLD_BYTES` | Size at or above which `runmat fs write` and `remote run` store a file as shards (default 4294967296, 4 GiB). |
| `RUNMAT_FS_SHARD_SIZE_BYTES` | Shard size in bytes (default 536870912, 512 MiB). |

`runmat login` stores its credential in a file by default; `--credential-store` takes `auto`, `secure`, `file` or `memory`. A script that opens `runmat-server://` locations reads `RUNMAT_API_KEY` and `RUNMAT_SERVER_URL`, not the stored login.

List and select projects:

```bash
runmat org list
runmat project list
runmat project select <project-id>
```

Use the project filesystem:

```bash
runmat project fs ls /data
runmat project fs read /data/input.mat --output input.mat
runmat project fs write /data/input.mat ./input.mat
runmat project fs mkdir /data/results --recursive
runmat project fs rm /data/old.mat
```

The top-level `fs` command is a shorthand for the project filesystem namespace:

```bash
runmat fs ls /data
```

Run a script loaded from the remote filesystem:

```bash
runmat remote run /scripts/analysis.m
runmat remote run /scripts/analysis.m --project <project-id>
```

`remote run` reads the source from the selected remote project, installs the remote filesystem provider for the run, and executes the script locally with the current runtime configuration.

Remote filesystem commands also cover file history, manifest history, snapshots, retention policy, and git-style project sync. [Read and Write Remote Data](/docs/runtime/fs/remote-data#cloud-projects-from-the-command-line) lists the commands by task. Use command help for every option:

```bash
runmat project fs --help
runmat project retention --help
runmat fs --help
```

### Restore a project snapshot

List snapshots in the selected project, then pass the ID you want to restore.
The restore replaces the project's active file tree with the saved one.

```bash
runmat fs snapshot-list
runmat fs snapshot-restore SNAPSHOT_ID
```

Use `--project PROJECT_ID` to list or restore snapshots in a different
project. Your server must support prepared snapshot restore.

The server prepares the restore before applying it. Pressing Ctrl+C before
the final step starts leaves the active files unchanged. If the project
changes during preparation, review those changes before trying again. If the
CLI says the restore may have completed, check the active files and project
history before retrying.

## Command Help

Every command and subcommand has built-in help.

```bash
runmat --help
runmat run --help
runmat config --help
runmat project fs --help
```

Use command help as the source of truth for exact flags in the installed version.

## JavaScript and browser checks

After installing the host filesystem through `initRunMat`, the public SDK's
`checkSource` calls the same Rust project frontend as the CLI. No JavaScript
parser or shadow checker runs, and checking does not execute user code.

```typescript
import { checkSource } from "runmat";

const script = await checkSource({ target: { kind: "script", path: "/project/src/main.m" } });
const fn = await checkSource({
  target: { kind: "function", path: "/project/src/helper.m", function: "helper" },
});
const project = await checkSource({ target: { kind: "project", path: "/project/runmat.toml" } });
const diagnostics = project.documents.flatMap(document => document.diagnostics);
```

Script/function checks compose the statically reached source closure. A project
check additionally checks **every indexed root-package `.m` source**, including
unreached scripts/functions. Each document has its own source table; never join
source IDs from different document reports. Shared dependency diagnostics can
occur in more than one root report. The compiler's completeness/resolution fields
remain visible; a clean report does not prove runtime-dependent calls safe.

`userSettingsJson` supplies the optional host-owned user layer; project settings,
including language compatibility, come from the selected project's actual
manifest. `policy: "clusterWorker"` excludes the user layer. `searchPaths` uses
the original captured filesystem CWD, as the CLI does. Function selection uses
the actual primary HIR module's top-level function identities, not a filename,
public-callability catalog or name-only match in a companion source. A private
function file or `server.m` declaring `main` can be checked directly. Parse and
lowering errors remain their original diagnostics when no HIR is available.

Optional `inputManifest` uses the existing immutable versioned filesystem
contract. Include the manifest, primary source and any reached sources; missing
versions reject rather than reading live replacements. Otherwise the check uses
the current host filesystem captured at request admission. It retains that
authority across asynchronous reads using a filesystem-owned thread/poll-local
read scope, without mutating the process provider. Selected runtime filesystem
authority takes precedence; a different selected owner is refused, never masked.
Infrastructure/configuration/selection failures reject the
Promise; compiler findings remain structured diagnostics in the returned report.

Diagnostics retain CLI `code`, `severity`, `category`, `primary`, `secondary`,
notes/help/suggestions, plus typed producer `stage` and `location`/`related`
aliases. Stages come from compiler operations, never diagnostic message/category
strings. Locations preserve UTF-8 byte `start`/`end` and one-based
Unicode-scalar line/column coordinates. They are **not** zero-based LSP UTF-16
positions. A span with an unknown explicit source ID stays unlocated rather
than borrowing another document's coordinates. Older WASM without `checkSource`
rejects explicitly and requires matching rebuilt browser assets.

## Read next

- [Configuration](/docs/runtime/getting-started/config)
- [Values & Type Model](/docs/runtime/values)
