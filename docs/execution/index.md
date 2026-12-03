# Execution

This section covers the cross-cutting pieces that do not belong only to the compiler, VM, or session API docs: asynchronous boundaries, error propagation, diagnostics, and observability.

## Execution Path

```mermaid
flowchart TD
  Host["host<br/>CLI, WASM, notebook, editor"]
  Request["ExecutionRequest"]
  Source["source resolution<br/>text or path"]
  Guard["session execution guard<br/>reset streams, warnings, figures, profiling"]
  Compile["compile_input"]
  Parser["parser AST"]
  HIR["HIR lowering"]
  MIR["MIR lowering and analysis"]
  Bytecode["VM bytecode"]
  Workspace["workspace slots<br/>workspace_values <-> variable_array"]
  Tier{"execution tier"}
  JIT["adaptive native JIT<br/>hot eligible work"]
  VM["async VM interpreter"]
  Runtime["runtime builtins<br/>I/O, GPU, plotting, diagnostics"]
  Outcome["ExecutionOutcome"]

  Host --> Request --> Source --> Guard --> Compile
  Compile --> Parser --> HIR --> MIR --> Bytecode --> Workspace --> Tier
  Tier --> JIT
  Tier --> VM
  JIT --> Runtime
  VM --> Runtime
  Runtime --> Workspace --> Outcome
```

## Stages

| Stage | Primary owner | Runtime role |
| --- | --- | --- |
| Source resolution | `runmat-core` session | Loads `SourceInput::Text` or `SourceInput::Path` and records source identity for diagnostics. |
| Compilation | `compile_input` | Parses, lowers HIR, lowers and analyzes MIR, emits bytecode, and prepares semantic function registry updates. |
| Workspace preparation | Session workspace bridge | Maps durable workspace values into VM variable slots and preserves stable binding keys. |
| Execution | Adaptive native JIT or VM interpreter | Runs bytecode or verified Native IR, calls shared runtime semantics, and updates invocation state. |
| Runtime services | `runmat-runtime` | Handles builtins, GPU gathers, plotting hooks, console streams, warnings, input, and object dispatch. |
| Outcome assembly | `runmat-core` session | Converts final value, workspace state, streams, diagnostics, figures, profiling, and fusion metadata into host ABI values. |

The session prevents concurrent execution on a single `RunMatSession`. Hosts that need concurrent execution should use separate sessions or serialize requests through one session.

Execution placement follows the same session boundary. Each `RunMatSession` owns its guarded decision cache and bounded aggregate feedback; separate sessions cannot change one another's placement state. The runtime exposes one executor-neutral graph, signature, feedback, invalidation, and resource contract so VM, JIT, and AOT execution paths can share policy without moving provider scheduling into the runtime. A host scheduler remains authoritative for its allocation and can install that allocation as the CPU/memory budget placement must obey. Profile snapshot and restore are explicit host operations and use a portable data-only format suitable for native and WebAssembly hosts.

## Managed-memory limits and plot properties

A managed execution limit covers allocations admitted through RunMat's allocation
owners. Temporary host buffers used by `get` and `set` on existing plot handles
are outside that accounting in 0.7.0. This includes property snapshots, source
readback and prepared property updates. New chart construction is refused in a
finite-managed context, but an existing handle can still reach these property
operations. Handle validity and revision checks remain enforced.

Do not use the managed limit as a bound on the total memory consumed by plot
property operations. Hosts that require a process-wide bound need an operating
system or container limit. GPU compiler and driver allocations have a separate
[memory-budget boundary](../gpu/wgpu.md#memory-budget-boundary).

## Outcome Contract

`ExecutionOutcome` is the host-facing result of a request.

| Field | Meaning |
| --- | --- |
| `flow` | Public result value, output list, comma list, dynamic list handle, or no value. |
| `workspace_delta` | Workspace version and snapshot requirements for host-side workspace views. |
| `display_events` | Values that should be displayed when output is not suppressed. |
| `streams` | Captured stdout, stderr, and clear-screen events. |
| `diagnostics` | Runtime error and warning records with severity and stable code. |
| `effects` | Declared workspace or environment effects. |
| `suspension` | Reserved ABI for resumable work. The current session path completes awaits internally and returns `None`. |
| `profiling` | Wall-clock and provider profiling summary, when available. |
| `figures_touched` | Plot figure handles changed during execution. |
| `stdin_events` | Prompts, values, and errors from host interaction. |
| `fusion_plan` | Optional Accelerate fusion plan snapshot. |

Warnings are diagnostics, not failed executions. A request can complete successfully while returning warning entries. Runtime errors raised after bytecode execution begins are also returned as diagnostics in the outcome. Source resolution and compile-stage failures leave the request as `RunError` before outcome assembly.

## Observability

The execution path resets and drains per-thread runtime buffers around every request. Console output is captured through `runmat-runtime` console hooks, warnings are drained from the warning store, recent figure IDs come from plotting hooks, and GPU/provider profiling comes from provider telemetry snapshots.

`runmat-logging` bridges Rust `tracing` and `log` events into runtime log records and optional Chrome-trace-style events. It is infrastructure for hosts and developer tooling; it does not change execution semantics.

## Page Map

| Page | Purpose |
| --- | --- |
| [Async Execution](/docs/runtime/execution/async) | Where execution awaits host input, builtin futures, GPU/provider work, filesystem/network work, async semantic calls, and current RunMat async extensions. |
| [Parallel Execution](/docs/runtime/execution/parallel) | How to use `parfor`, SPMD, distributed arrays, collectives, pools, futures, cancellation, and native, browser, or remote worker backends. |
| [Errors & Diagnostics](/docs/runtime/execution/errors) | How syntax, semantic, compile, runtime, warning, `MException`, catch/rethrow, and WASM error payloads are represented. |
| [Remote Execution](/docs/runtime/execution/remote) | How to configure clusters, enroll customer nodes, submit content-blind jobs and tests, use browser workers, drain nodes, and configure organization recovery. |
| [Native Library Interfaces](/docs/interop/c-and-cpp) | How to prepare, declare, package, compile, distribute, and call native shared-library interfaces. |
| [C, C++, and MEX Extensions](/docs/interop/mex) | How to build, call, package, isolate, and distribute C, modern C++, Fortran, and GPU MEX modules. |
| [Java Interoperability](/docs/interop/java) | How to configure the JVM, call Java code, manage classpaths, use callbacks, and dispatch Desktop UI calls on the EDT. |
| [Python Interoperability](/docs/interop/python) | How to configure CPython, use `py.*` and Python workspaces, package wheels, and choose in-process or isolated execution. |

For request and workspace details, see [Session Engine](/docs/runtime/session). For instruction-level behavior, see [Interpreter Dispatch & Execution Loop](/docs/runtime/vm/interpreter). For JIT behavior, see [JIT Compiler](/docs/runtime/jit).

## Read next

- [Async Execution](/docs/runtime/execution/async)
- [Errors & Diagnostics](/docs/runtime/execution/errors)
