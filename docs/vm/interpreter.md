# Interpreter Dispatch & Execution Loop

The RunMat interpreter executes the bytecode emitted by the VM compiler. It is an async instruction loop over `Instr` values, with runtime state held in `InterpreterState` and passed into the dispatch layer as a mutable `DispatchState`. The loop owns the program counter, value stack, variable slots, try/catch stack, semantic function resolver hooks, and optional native-acceleration fusion plan.

## Runtime State

`InterpreterState` is created from a `Bytecode` program and the caller's initial variable slots. Before execution begins, the interpreter installs semantic function hooks, prepares workspace state, initializes GC roots, and activates a fusion plan when the `native-accel` feature is enabled.

### Key Runtime Fields

| Field | Purpose |
| --- | --- |
| `bytecode` | The instruction stream, variable metadata, function registry, and fusion metadata. |
| `stack` | Temporary operand stack used by bytecode instructions. |
| `vars` | Workspace or frame-local variable slots addressed by `LoadVar`, `StoreVar`, and local fallbacks. |
| `context` | Call stack, local frame storage, instruction pointer metadata, and async task tracking. |
| `pc` | Program counter into `bytecode.instructions`. |
| `try_stack` | Stack of scoped catch targets used by `try`/`catch` bytecode. |
| `last_exception` | Last caught exception value, used by exception-sensitive built-ins such as `rethrow`. |

### Exact native continuation

The compiler retains a portable MIR-program-point to bytecode-PC map for boundaries where the VM operand stack is empty. When native execution exits at one of those verified boundaries, Core can resume this same interpreter loop with materialized variable assignment state, global and persistent aliases, omitted inputs, `nargin` and `nargout`, imports, source context, and the exact next `pc`. The bytecode before that boundary is not executed again. If the native frame contains state the interpreter cannot represent exactly, execution stays in the generic-native continuation instead.

## Execution Loop

The main loop in `run_interpreter_inner` repeatedly fetches the instruction at `pc`, offers eligible spans to the fusion executor, dispatches the instruction, and then applies the resulting control-flow decision.

```mermaid
flowchart TD
  State["InterpreterState"]
  Setup["Install semantic hooks and workspace guards"]
  Loop["while pc < instructions.len()"]
  Cancel["check_cancelled()"]
  Fusion{"Fusion group starts at pc?"}
  ExecuteFusion["try_execute_fusion_group()"]
  Fetch["Fetch bytecode.instructions[pc]"]
  Dispatch["dispatch_instruction(meta, state, hooks)"]
  Decision{"DispatchDecision"}
  FallThrough["pc += 1"]
  Continue["continue loop"]
  Return["return InterpreterOutcome"]
  Error{"RuntimeError?"}
  Catch["redirect_exception_to_catch()"]
  Uncaught["propagate error"]

  State --> Setup --> Loop --> Cancel --> Fusion
  Fusion -->|yes| ExecuteFusion
  ExecuteFusion -->|success| Continue
  ExecuteFusion -->|fallback| Fetch
  Fusion -->|no| Fetch
  Fetch --> Dispatch --> Error
  Error -->|no| Decision
  Error -->|yes| Catch
  Catch -->|caught| Continue
  Catch -->|uncaught| Uncaught
  Decision -->|FallThrough| FallThrough --> Continue
  Decision -->|ContinueLoop| Continue
  Decision -->|Return| Return
  Continue --> Loop
```

## Instruction Dispatch

`dispatch_instruction` receives three grouped inputs:

- `DispatchMeta`: the current instruction, function registry, source metadata, call spans, and call-count context.
- `DispatchState`: mutable stack, variables, context, try stack, imports, aliases, persistent state, missing-input slots, and `pc`.
- `DispatchHooks`: callbacks used by the runner for residency cleanup and workspace or persistent-variable synchronization.

The dispatcher first gives broad instruction families to specialized modules. Indexing, object, and arithmetic handlers return `true` when they consume the instruction. The remaining bytecode variants are handled by the central `match` in `dispatch/mod.rs`.

```mermaid
flowchart LR
  Instr["Instr"]
  Dispatch["dispatch_instruction"]
  Indexing["indexing::dispatch_indexing"]
  Object["object::dispatch_object"]
  Arithmetic["arithmetic::dispatch_arithmetic"]
  Core["core match arms"]
  Calls["calls helpers"]
  Control["control_flow ops"]
  State["stack / vars / context / pc"]
  Result["DispatchHandled"]

  Instr --> Dispatch
  Dispatch --> Indexing
  Dispatch --> Object
  Dispatch --> Arithmetic
  Dispatch --> Core
  Core --> Calls
  Core --> Control
  Indexing --> State
  Object --> State
  Arithmetic --> State
  Calls --> State
  Control --> State
  State --> Result
```

### Dispatch Categories

| Category | Representative Instructions | Primary Handler |
| --- | --- | --- |
| Indexing | `Index`, `StoreIndex`, `IndexSlice`, `StoreSliceExpr` | `interpreter/dispatch/indexing.rs` |
| Arithmetic and logical ops | `Add`, `Sub`, `Mul`, comparisons, boolean ops | `interpreter/dispatch/arithmetic.rs` |
| Object support | Object literals and object operations | `interpreter/dispatch/object.rs` |
| Variables and stack | `LoadVar`, `StoreVar`, `LoadLocal`, `Pop`, `Swap` | `interpreter/dispatch/mod.rs` |
| Control flow | `Jump`, `JumpIfFalse`, `EnterTry`, `Return` | `ops/control_flow.rs` |
| Calls | Built-ins, semantic functions, `feval`, multi-output calls | `interpreter/dispatch/calls.rs` and `call/*` |
| Async | Semantic futures, `Spawn`, `Await` | `interpreter/dispatch/mod.rs` |

Indexed assignment instructions push the updated base value back onto the stack. Follow-up bytecode is responsible for storing that value into the target variable or local slot with `StoreVar` or `StoreLocal`.

## Exception Routing

`try`/`catch` is represented directly in bytecode. `EnterTry` pushes a compiler-assigned scope and catch target onto `try_stack`. MIR control-flow analysis identifies the complete try-only region, including nested branches, loops, and await continuations. `LeaveTry` removes that exact scope on each normal edge out of the protected region; it does not accidentally remove an enclosing handler or require the try body to fit in one basic block. If a handler returns `RuntimeError`, the runner calls `redirect_exception_to_catch`.

When a catch target exists, the VM:

- Pops the innermost active catch entry while retaining enclosing handlers.
- Converts the runtime error into Runtime's canonical `MException`.
- Stores that exception into the optional catch variable slot.
- Updates `last_exception`.
- Sets `pc` to the catch handler.

If no catch entry exists, the error leaves the interpreter.

## Semantic Function Hooks

Before entering the loop, the interpreter installs scoped semantic invoker and resolver ports backed by the bytecode `FunctionRegistry` and selected `RuntimeContext`. This lets the runtime call back into bytecode-defined functions from several paths: direct semantic calls, closures, `feval`, object dispatch, and end-expression calls inside indexing. Selected callback factories return a fallible canonical continuation owner with rooted arguments/results; admission failure is terminal before the callback body is constructed, and execution failure is terminal after selection.

Those ports are scoped by guards. Bound semantic calls depend on the exact-definition port and retained callable generation being active; an ordinary numeric semantic callback cannot confer that authority. Without the interpreter-installed invoker, a semantic function ID cannot be executed by the runtime layer. Legacy context-free embedding callbacks use distinct `Unscoped*` aliases and unbounded-only adapters, not the selected-context admission route.

From here, call-specific behavior is covered in [Callable Resolution & Function Dispatch](/docs/runtime/vm/dispatch), and indexing-specific behavior is covered in [Indexing Subsystem](/docs/runtime/vm/indexing).

## Read next

- [Indexing Subsystem](/docs/runtime/vm/indexing)
- [Callable Resolution & Function Dispatch](/docs/runtime/vm/dispatch)
