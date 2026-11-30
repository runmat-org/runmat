# Native Compilation

`runmat compile` turns a MATLAB-syntax `.m` script or a function with no required inputs into an executable for the current computer:

```bash
runmat compile simulation.m -o simulation
./simulation
```

On Windows:

```powershell
runmat compile simulation.m -o simulation.exe
.\simulation.exe
```

The executable contains native program code and a matching compiler-free RunMat runtime. It runs without the RunMat CLI, project source or a separate RunMat SDK. Native libraries enabled in the build must still be available on the execution host.

## Install the compile-time runtime

The first compile asks to download the matching AOT runtime pack if it is missing. Accept to verify and cache the pack, then continue compiling. Declining leaves the installation unchanged and prints the command for installing it later. Ordinary `.m` execution never requests this pack; FEA and geometry remain included in ordinary execution.

### Unattended builds

Install the pack before compiling:

```bash
runmat aot install
runmat compile simulation.m --offline -o simulation
```

You can also authorize installation as part of the compile:

```bash
runmat compile simulation.m --install-aot-runtime -o simulation
```

A noninteractive compile requires a cached pack or the affirmative installation flag. It exits with instructions when neither is available.

### Offline machines

Download the pack for the exact CLI version and target from the RunMat release, transfer it to the offline machine, then install it explicitly:

```bash
runmat aot install --offline --from /path/to/runmat-aot-runtime-VERSION-TARGET.zip
runmat compile simulation.m --offline -o simulation
```

Both explicit provisioning and cached compilation use the same verifier. It checks the trusted pack size and digest, native ABI, target and runtime identities. Mismatched or damaged packs are refused. `--offline` and `--frozen` prohibit downloads.

### Cache location

Packs live in the platform user cache under `runmat/aot-runtime`. Set `RUNMAT_AOT_CACHE_DIR` to choose a dedicated cache, such as one managed by a build environment. Changing the location preserves the same verification requirements.

The installer retains the current pack and at most one previous pack. The operating system may clear its cache; after cache removal or a CLI update, another matching pack may be needed.

## Run the compiled program

Plain compiled programs run offline without sign-in, including programs whose FEA branch is not taken.

Object-based FEA meshing and solving require sign-in, a connection and an available simulation allowance on the execution host. They use the same local Server lease adapter as the CLI. Configure the account with `runmat login`, or use the supported API-key and organization configuration. Credentials are resolved when FEA executes and are never embedded by compilation. The runtime archive must provide the numerical and geometry capabilities used by the program.

Standalone images have no document study runner, so `fea.run("study.fea")` is unsupported there. Use the supported object-based `.m` APIs to build the study.

## Choose an execution form

RunMat can execute a project in a live session or link it into a native process image:

| Form | Compilation | Source availability during execution | Function discovery |
| --- | --- | --- | --- |
| `runmat run`, REPL, or Desktop | VM execution with adaptive JIT compilation | Project source remains available | Session lookup and runtime path changes are supported |
| `runmat compile --policy=native-specialized` | Native object linked before launch | Program source closure is fixed at compile time | Exact reachable bindings when proven; runtime discovery otherwise |
| `runmat compile --policy=closed-world` | Native object linked before launch | Program source closure is fixed at compile time | Runtime calls must resolve to the selected builtin bindings |

Use a live session when a program adds source paths, defines functions interactively, or selects source files at runtime. Use native compilation when the entrypoint and its project/package source closure are known before launch.

## Compilation pipeline

Native compilation starts from the compiler product used by VM and JIT execution:

```text
MATLAB-syntax source + project/package closure
                    │
                    ▼
         parser → HIR → MIR → analysis
                    │
                    ▼
          immutable executable unit
                    │
                    ▼
             verified Native IR
                    │
                    ▼
          Cranelift native object
                    │
                    ├──────────────┐
                    ▼              ▼
              program object   matching RunMat runtime archive
                    │              │
                    └──────┬───────┘
                           ▼
                     system linker
                           │
                           ▼
                 host-native executable
```

Project composition resolves entry-file functions, configured source roots, package dependencies, package and class folders, private functions, and imports. HIR and MIR preserve source bindings, requested output counts, control flow, call identities, effects, and analysis facts. Core packages those products into an immutable executable unit bound to the program and environment revision.

`runmat-native-codegen` lowers the executable unit into verified Native IR. Cranelift then emits a Mach-O object on macOS, an ELF object on Linux, or a COFF object on Windows. The system linker combines that object with the verified runtime archive from the installed compile-time pack.

Adaptive JIT and ahead-of-time compilation share executable-unit construction, Native IR lowering, the native ABI, runtime operations, and `runmat-native-executor`. The JIT publishes machine-code entrypoints into a running session. `runmat compile` emits relocatable objects and links them into an executable before launch.

See [Mid-Level IR (MIR)](/docs/runtime/compiler/mir) for the compiler representation and [JIT Compiler](/docs/runtime/jit) for adaptive native execution.

## Entrypoints and source closure

The command accepts a `.m` script or function entrypoint. The AOT process launcher supplies no function arguments, so a function entrypoint must have no required inputs.

RunMat composes source from:

- the entry file;
- functions declared in that file;
- directories listed under `[sources].roots` in `runmat.toml`; and
- dependencies resolved through the project and package lock.

For example:

```toml
[sources]
roots = ["src", "lib"]
```

The linked executable contains a fixed program-source closure. A runtime `addpath(...)` call can change path state but cannot add another `.m` file to an executable that has already been linked. Add stable source directories to `[sources].roots`; keep programs that load source dynamically on `runmat run`.

See [Projects](/docs/runtime/getting-started/projects) and [Module Composition](/docs/runtime/compiler/modules) for source lookup and package composition.

## Runtime composition policies

Select runtime composition with `--policy`.

### `native-specialized`

`native-specialized` is the default:

```bash
runmat compile simulation.m --policy=native-specialized -o simulation
```

RunMat compiles the retained program functions. When the runtime archive supports closed-world linking and canonical reachability and catalog metadata prove the complete builtin target set, the executable installs those exact bindings and uses ordinary archive extraction with platform dead stripping. Otherwise it preserves inventory-backed builtin discovery and force-loads the runtime archive.

This policy accepts programs whose source closure is fixed but whose builtin targets cannot all be reduced to a finite set during analysis.

### `closed-world`

`closed-world` requires a bounded program and builtin target set:

```bash
runmat compile simulation.m --policy=closed-world -o simulation
```

Each reachable catalog-backed builtin contributes a stable native binding symbol. The executable installs the selected bindings as its invocation-scoped lookup authority. Calls cannot fall back to the process-global builtin registry.

Archive extraction and platform dead stripping can omit unreferenced runtime members. Compilation returns a diagnostic when analysis finds an unknown call target, an unbounded dynamic call such as `feval`, a builtin without a canonical native binding, or an unresolved target-conditional binding. RunMat does not switch policies after such a failure.

### Reserved policies

The CLI reserves two additional names:

| Policy | Intended artifact | Current behavior |
| --- | --- | --- |
| `dynamic-runtime` | Executable with an embedded frontend and dynamic source loader | Returns a capability diagnostic |
| `portable` | Target-independent executable artifact | Returns a capability diagnostic |

Neither policy is implemented by the current host-native workflow.

### Selected native service policies

The selected-target pack API admits the complete reached-effect service union,
not just non-effect requirements such as SourceEvaluation. The current linked
receiver implements SourceEvaluation through its compiler-bearing factory and
Clock through its actual linked timing factory. Other reached host services
fail admission rather than acquiring ambient implementations from a label.

Clock behavior is explicit. `HostedAmbient` preserves the platform clock,
timezone and available CPU counters; an ordinary hosted application does not
silently become virtual. `DeterministicDeclared` requires versioned
`NativeClockInputs`: initial monotonic/wall instants, a positive bounded read
increment, a fixed calendar offset, and an optional advancing logical process
CPU counter. Absence of that counter means unavailable, not zero or wall time.
Logical CPU values never create physical command-thread profiling evidence.
Absolute calendar conversion has its own signed instant type, preserving
pre-1970 RFC3339 dates and valid leap-second representation under the captured
timezone or declared fixed offset. It is not normalized through elapsed/sleep
`Duration`. Timer scheduling explicitly rejects calendar instants outside its
nonnegative, non-leap epoch domain rather than silently changing their value.

The object producer supplies application inputs through
`NativeObjectOptions.clock_inputs`; they are captured in AOT program schema 11
and authenticated with the linked program bytes. Paired target-test request
schema 2 supplies its own per-attempt `clock_inputs`, covered by its complete
request digest. Missing deterministic inputs, virtual inputs for an ambient
service, mismatched factory ABI/component, or a replaced timing port fail
closed. Decoding a policy does not issue service or execution authority.
Deterministic selected setup first restricts timing access, including for a
product whose effect closure contains no Clock. Only exact selected Clock
installation restores that access; generic injection cannot undo the
restriction. Language timing reads return a service-unavailable error instead
of falling back to the default platform clock. Business-calendar declarations
conservatively retain Clock for accepted relative date and holiday text.

Deterministic monotonic/wall reads share logical elapsed time. Calendar
conversion uses only the declared fixed offset, without ambient timezone/DST
resolution. Sleep is a cold, cooperative wait: completion advances by the
requested duration; unpolled, abandoned, cancelled and overflowing waits do
not advance it. Checked duration arithmetic retains the last representable
instant on infallible read exhaustion; subsequent sleep reports exhaustion.
Each invocation owns its clock state and cancellation generation without a
strong RuntimeContext backedge. These source contracts are not a substitute
for matching physical application/test, replay, cancellation and target-pack
qualification receipts.

The logical read increment is consumed by language clock/stopwatch operations
and timer scheduling, not telemetry stamps or physical profiling. Current and
relative calendar producers (`now`, `clock`, `today`, `datetime`, legacy date
conversions and business-calendar defaults) use the same owned timing port.
RFC3339 instants are interpreted under that port's calendar policy; absolute
naive calendar parsing does not consult current time. Context-free Rust helper
calls cannot request current/relative time or timezone conversion.

This is partial selected-service implementation, not native capability closure.
Selected WorkspaceRead/Write, EnvironmentRead/Write, SecretRead, FilesystemRead/Write,
Network, UserInterface, Randomness and HostCallback effects, plus hosted dynamic
dispatch, are not yet admitted by this receiver. Selected programs using such
operations now fail closed instead of reaching ambient behavior (for example,
`disp`, file I/O or RNG). This restriction does not change unselected hosted
compilation into deterministic execution. MayThrow and MaySuspend remain
runtime-driver control effects, not invented external-service grants.

The existing `native_paired` example accepts an optional fifth argument, a JSON
file containing `NativeClockInputs` (or JSON `null` for the HostedAmbient Clock
variant). Its default four-argument pure witness and three semantic controls
remain unchanged. Both the application and passing test assert real reached
clock/calendar/wait/CPU behavior through the ordinary compile/link/process path:

```bash
cargo run -p runmat-test-runner-native --example native_paired -- \
  PACK_MANIFEST COMPONENT_ROOT INDEPENDENT_HOST_ADMISSION EXISTING_OUTPUT_DIRECTORY CLOCK_INPUTS_JSON
```

For a deterministic pack, a replayable example policy is:

```json
{"schema_version":1,"initial_monotonic_nanos":71,"initial_wall_unix_seconds":1700000000,"initial_wall_nanosecond":0,"read_step_nanos":1000000,"local_offset_seconds":19800,"process_cpu":null}
```

Use a freshly rebuilt, matching archive and an independently admitted pack with
the canonical Clock ABI. Repeating into a different existing output directory
exercises fresh invocation state. A modeled CPU variant supplies
`"process_cpu":{"initial_nanos":2000000000,"read_step_nanos":25000000}`.
These commands describe the witness; they do not assert it has been qualified.

## Executor-specific operations

Canonical builtin contracts distinguish ordinary runtime calls from operations that require executor lowering. Direct calls to `parfeval`, `parfevalOnAll`, `fetchOutputs`, and `fetchNext` use VM lowering. Adaptive JIT leaves programs containing these calls in the VM; native compilation reports a capability diagnostic before publishing executable code. Pool creation and lookup (`parpool` and `gcp`) have shared runtime implementations and remain available to native code.

## Inspect the link plan

Use `--explain-link` to print the program and runtime nodes retained by compilation:

```bash
runmat compile simulation.m --explain-link -o simulation
```

The explanation includes program functions, builtins, classes, provider and extension boundaries, runtime families, and the edge that retained each node. Reachability edges distinguish direct, finite-dynamic, and unknown targets. The explanation reports the actual selected or dynamic runtime composition and lists each selected builtin binding and native symbol.

Use `--link-plan-json` to write the deterministic plan for CI or artifact inspection:

```bash
runmat compile simulation.m \
  --policy=closed-world \
  --link-plan-json build/simulation.link.json \
  -o build/simulation
```

The JSON includes the program graph, runtime archive, builtin catalog, target, policy, capabilities, reachability, and binding identities used by the compilation. An existing plan is protected; pass `--force` to replace it.

## Optimization and output

The native object supports three optimization settings:

| Setting | Cranelift policy | Use |
| --- | --- | --- |
| `none` | No optimization | Compilation and linker diagnosis |
| `size` | Optimize for speed and size | Reduce generated program-object size |
| `speed` | Optimize for speed | Default |

Select a setting with `--optimization`:

```bash
runmat compile simulation.m --optimization=size -o simulation
```

Without `-o`, the output uses the entrypoint stem in the current directory and adds `.exe` on Windows. RunMat refuses to replace an existing output unless `--force` is present. Forced replacement preserves the previous executable until the new link succeeds.

Temporary objects, the decoded runtime archive, and the linker response file are created in a private directory beside the requested output and removed after linking. Pass `--keep-temps` to retain that directory for diagnosis.

## Runtime archive and compatibility checks

RunMat verifies the runtime archive before linking it with program objects. The manifest binds the target, object format, native ABI, schema versions, runtime and builtin-catalog identities, archive digests, native link requirements and supported capabilities. A mismatch stops compilation.

The compile-time pack contains a compressed static archive built from `runmat-aot-runtime`, its native manifest, first-party licenses and third-party notices. The archive supplies `Value`, garbage collection, runtime operations, builtins and the shared native executor. Parser and lowering code, static analysis, Core composition, VM, adaptive JIT policy and the native object emitter remain in the compiler.

Stock-runtime compilation uses the host clock. A selected target pack instead needs an independent host-admission file. If its Clock service declares deterministic behavior, provide typed `clock_inputs`; the compiler validates them and binds them into the executable. Missing or inconsistent inputs stop compilation.

For source development, the [two-phase helper](/docs/runtime/development/build-system#native-standalone-runtime) builds the CLI and matching pack together. Plain `cargo build` provides ordinary execution without a compile-time distribution manifest. Explicitly supplied packs and cached packs use the same admission path.

## Platforms and linkers

`runmat compile` currently produces an executable for the host that runs the compiler. Packaged native compilation covers:

| Host | Rust target | Object and executable format |
| --- | --- | --- |
| Windows x86-64 | `x86_64-pc-windows-msvc` | COFF / PE |
| macOS Intel | `x86_64-apple-darwin` | Mach-O |
| macOS Apple Silicon | `aarch64-apple-darwin` | Mach-O |
| Linux x86-64 | `x86_64-unknown-linux-gnu` | ELF |

Cross-compilation is not part of this workflow. The program object, runtime archive, system linker, ABI, and enabled native libraries must describe the host target.

RunMat searches for `cc`, `clang`, or `gcc` on macOS and Linux, and `link.exe` or `lld-link.exe` on Windows. Set `--linker PATH` or `RUNMAT_LINKER` to select a specific driver. Native libraries enabled in the RunMat build, such as HDF5 or BLAS/LAPACK, must be available through the platform's standard linker search paths.

WebAssembly hosts cannot launch Mach-O, ELF, or PE executables or allocate host-native executable memory. Browser execution continues through the portable VM and browser runtime. The reserved `portable` policy will require a separate distribution and execution contract.

See [Supported Architectures](/docs/runtime/development/supported-architectures) for packaged targets and native dependency details.

## Diagnose compilation failures

| Failure | Check |
| --- | --- |
| Entry file is rejected | `runmat compile` currently accepts `.m` entrypoints |
| A project function cannot be resolved | Add its stable directory to `[sources].roots` or its package to the project lock |
| `closed-world` reports an unknown or unbounded target | Remove the dynamic call, provide a statically resolvable target, or select `native-specialized` explicitly |
| The matching compile-time pack is missing | Run `runmat aot install`, or provision the exact pack with `runmat aot install --offline --from PATH` |
| The RunMat build has no distribution manifest | Install an official native CLI or build the CLI and pack with the native build helper |
| No supported linker is found | Install a platform C/C++ toolchain or set `--linker` or `RUNMAT_LINKER` |
| The linker cannot find a native library | Install the development library used by the RunMat build and expose its standard search path |
| The output or JSON link plan already exists | Choose another path or pass `--force` |
| The linker returns an error | Read the bounded linker diagnostic and repeat with `--keep-temps` when object and response-file inspection is needed |

## Related documentation

- [Command Line Interface](/docs/runtime/getting-started/cli)
- [Projects](/docs/runtime/getting-started/projects)
- [Compilation Pipeline](/docs/runtime/compiler)
- [Module Composition](/docs/runtime/compiler/modules)
- [Mid-Level IR (MIR)](/docs/runtime/compiler/mir)
- [JIT Compiler](/docs/runtime/jit)
- [Supported Architectures](/docs/runtime/development/supported-architectures)
- [Build System](/docs/runtime/development/build-system)
