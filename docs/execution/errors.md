# Errors & Diagnostics

RunMat separates request setup and compile-stage failures from runtime failures. Source resolution, parser, HIR, and bytecode compilation failures leave `execute_request` as `Err(RunError)`. Runtime failures raised after bytecode execution begins use `RuntimeError`; the session captures them as diagnostics in `ExecutionOutcome` so hosts can still receive streams, warnings, figures, and other execution metadata.

## Error Flow

```mermaid
flowchart TD
  Source["MATLAB source"]
  Parse["parser"]
  HIR["HIR lowering"]
  MIR["MIR / bytecode compile"]
  VM["VM or JIT execution"]
  Builtin["runtime builtin"]
  RuntimeError["RuntimeError"]
  Try{"active try/catch?"}
  Catch["MException catch value"]
  Session["session normalization<br/>namespace + call stack"]
  Diagnostic["diagnostic or error payload"]
  Host["host payload<br/>CLI, WASM, notebook"]

  Source --> Parse --> HIR --> MIR --> VM --> Builtin
  Parse -->|SyntaxError| Session
  HIR -->|HirError| Session
  MIR -->|CompileError| Session
  Builtin --> RuntimeError --> Try
  Try -->|yes| Catch --> VM
  Try -->|no| Session
  Session --> Diagnostic --> Host
```

Compile-stage failures do not enter MATLAB `try`/`catch`; they occur before bytecode execution. `try`/`catch` handles `RuntimeError` values raised during VM or JIT execution.

Static analysis can identify a failing value operation, such as multiplication with incompatible matrix dimensions. `runmat check` and editor diagnostics still report that error. Executable compilation retains the operation's runtime check rather than rejecting the entire program: an enclosing `try`/`catch`, including one in a caller, can handle the failure. Syntax errors and failures that prevent lowering or compilation remain compile-stage errors.

## `RunError`

`runmat-core` exposes four failure stages through `RunError`:

| Variant | Source |
| --- | --- |
| `Syntax` | Parser errors from source text. |
| `Semantic` | HIR lowering, validation, name resolution, and semantic checks. |
| `Compile` | VM bytecode compilation and lowering failures after semantic analysis. |
| `Runtime` | `RuntimeError` values used for runtime failures and runtime diagnostics. |

Telemetry and host error payloads keep the stage so callers can distinguish invalid source from a runtime exception. Runtime failures that occur inside an assembled execution outcome use the same `RuntimeError` structure, but they are carried through `ExecutionOutcome::diagnostics`.

## `RuntimeError`

`RuntimeError` is the shared runtime failure type re-exported by `runmat-runtime`. It carries:

| Field | Meaning |
| --- | --- |
| `message` | Human-readable error text. |
| `identifier` | Stable MATLAB-style identifier such as `RunMat:UndefinedFunction`. |
| `span` | Optional source span for diagnostics. |
| `source` | Optional wrapped Rust error. |
| `context.builtin` | Builtin that produced the error, when known. |
| `context.phase` | Runtime phase, when known. |
| `context.task_id` | Async task identifier, when relevant. |
| `context.call_stack` / `call_frames` | Human-readable call stack or structured call frames. |
| `context.call_frames_elided` | Number of hidden call frames when the stack is truncated. |

The builder API adds identifiers, builtin names, phases, spans, source errors, task IDs, and call-stack context. Diagnostic formatting can include source snippets, caret spans, builtin/phase/task metadata, and call-stack lines.

## Namespace And Call Stack Normalization

The session sets the active HIR and VM error namespace before execution. Runtime identifiers are normalized through that namespace before the host sees them, preserving the suffix while replacing the configured prefix when needed.

If a runtime error leaves the VM, the session populates call-stack text from VM call frames and the `SourcePool`. This is where function names, source names, line/column positions, and elided-frame counts become host-visible diagnostic context.

## MATLAB Exceptions

In a catch block, read `e.identifier` and `e.message` to inspect the caught
`MException`. Dot access and `getfield` return character vectors for these
properties. Empty text is a 0-by-0 character array.

`e.stack` returns an N-by-1 structure array for the source frames RunMat
retained. Each row contains the retained source name (`file`), function name
(`name`), and one-based source line (`line`). The throw site comes first.
An unthrown exception has a 0-by-1 structure array with the same fields.
Ordinary selected VM and native calls record each caller at its call site.
A rethrow preserves the recorded chain and source span. A caught exception
with no typed source frames, a text-only stack, or known incomplete frame
coordinates raises `RunMat:MException:StackUnavailable` on stack access.
These cases include traces truncated by the configured frame limit. RunMat
does not reconstruct coordinates from printed error text.

`e.cause` is a column cell of explicitly attached exception values. A new
exception has an empty cell; a caught exception without authored causes has
a 0-by-1 cell. Retained language causes and their order survive local
`rethrow`. Host and provider errors remain in the diagnostic system's
separate source chain. Ordinary exception value transport preserves the
ordered cause tree and each child's selected source metadata. A child with
an opaque provider error still cannot cross the value boundary. Durable
preferences, finite transport, and the direct runtime-failure envelope
refuse cause lists instead of discarding them.

Create an exception with `e = MException('Project:BadIndex', 'Index %d is invalid', 7)`.
The optional text and numeric scalar arguments fill format conversions in the
message. The exception has an empty stack until it is raised. Constructed
and caught exceptions can both be inputs to `base = addCause(base, cause)`
or `base = base.addCause(cause)`. The returned value appends the cause after
any existing causes without changing either input.

Call `throw(e)` or `e.throw();` to raise the exception at the current call
site. The raised exception keeps the identifier, message, and attached
causes, and records a new stack. Use `rethrow(e)` to preserve the stack of a
caught failure. Function-syntax statements `throw(e)` and `rethrow(e)` do
not write `ans`, even without a semicolon. A selected `throw` method does
not accept an assigned output. Normal name resolution still takes
precedence: a user function named `throw` can return a value.
Construction, cause append, and new stack capture require
ordinary host allocation. A finite policy can still admit reads of the
retained properties. `Correction` is not implemented.

`try`/`catch` compiles to bytecode-level exception routing:

| Bytecode state | Role |
| --- | --- |
| `EnterTry(catch_pc, catch_var)` | Pushes a catch target onto the interpreter `try_stack`. |
| `PopTry` | Removes the target when the protected region exits normally. |
| `redirect_exception_to_catch` | Converts `RuntimeError` to `MException`, stores the optional catch variable, establishes the active lexical catch authority, and jumps to the catch block. |

`rethrow(e)` preserves the original runtime failure, including its source location and call frames, when `e` was caught from execution. In RunMat compatibility mode, `rethrow()` without an argument uses the currently active lexical catch, including in a callback invoked by that catch. After the catch exits, the shorthand cannot reuse its exception.

## Diagnostics Builtins

The diagnostics builtins are ordinary runtime builtins that raise `RuntimeError` or record warnings.

| Builtin | Behavior |
| --- | --- |
| `error` | Raises a runtime error from a message, identifier/message pair, formatted message, `MException`, or message struct. |
| `assert` | Raises an assertion error when the condition is false. Real numeric, logical, and character arrays pass only when nonempty and all elements are nonzero; NaN cannot convert to logical. GPU values are gathered before evaluation. |
| `warning` | Records or emits a warning, controls warning state, queries status, and can promote warnings to errors. |

Unqualified identifiers are normalized with a `RunMat:` prefix. Message structs can use `identifier` or `messageid` for the code and `message` or `msg` for the text.

Warnings are stored separately from errors. The session drains the warning store after execution and appends warning diagnostics to `ExecutionOutcome::diagnostics`. A warning promoted to error is returned as a `RuntimeError`.

## WASM Error Payloads

The WASM bindings serialize errors into structured JavaScript payloads instead of plain strings. A payload includes:

| Field | Meaning |
| --- | --- |
| `kind` | `syntax`, `semantic`, `compile`, or `runtime`. |
| `message` | Human-readable message. |
| `identifier` | Stable error identifier, when available. |
| `diagnostic` | Formatted diagnostic text. |
| `span` | Start, end, line, and column when source span information exists. |
| `callstack` | Runtime call-stack lines or frame function names. |
| `callstackElided` | Number of elided runtime frames. |

Initialization failures are separate JavaScript `Error` values with codes such as `InvalidOptions`, `FilesystemProvider`, and `SessionCreation`.

## Boundaries

Runtime errors are data-rich, but not every failure has a source span or call stack. Parser, HIR, and compiler errors are often attached to source spans before execution begins. Runtime builtin errors may only know the builtin name and message unless the VM call site or session source pool can attach more context.

Host integrations should display identifiers and messages prominently, preserve structured fields for programmatic handling, and include formatted diagnostics when a text console view is appropriate.

## Read next

- [Parallel Execution](/docs/runtime/execution/parallel)
- [Remote Execution](/docs/runtime/execution/remote)
