# runmat-vm

`runmat-vm` compiles RunMat programs to bytecode and runs them in an interpreter. `compile` takes a lowered `HirAssembly`, its `MirAssembly` and an entrypoint and returns `Bytecode`; the interpreter executes it, running fused array regions on the GPU when the default `native-accel` feature is on. Language semantics that every executor shares (indexing, calls, objects, argument validation) live in `runmat-runtime`; the VM adapts bytecode stacks, slots and control flow to those shared operations.

This crate is part of RunMat's execution layer; most users want the [`runmat`](https://crates.io/crates/runmat) CLI or [`runmat-core`](https://crates.io/crates/runmat-core) instead. Its API is not stable for outside use, and serialized bytecode carries a schema version that changes between releases.

## Module map

### `bytecode/`
- Bytecode contracts and compile entrypoints: `Instr`, `Bytecode`, `FunctionBytecode`, `compile(...)` and the function-registry compilers.
- Serialized interpreter payloads and their schema versions.
- Retains the complete analyzed region inventory and maps each stable MIR entry/exit point to an exact empty-stack bytecode PC; missing boundaries fail executable construction.

### `compiler/`
- HIR- and MIR-to-bytecode lowering.
- `core.rs` holds compiler state, expression and statement lowering, and shared emit/error helpers.
- `exceptions.rs` derives explicit try-scope regions and normal-exit edges from the MIR control-flow graph.
- `parallel.rs` lowers `parfor` and `spmd` regions.

### `interpreter/`
- Interpreter entrypoints, the main loop (`runner`), and loop setup (`engine.rs`).
- `dispatch/` routes opcode groups: arithmetic, arrays, calls, control flow, exceptions, futures, indexing, objects and parallel regions.
- `debug.rs` owns interpreter debug tracing helpers.

### `runtime/`
- VM adapters for runtime state outside the main interpreter loop.
- `call_stack.rs` adapts Runtime-owned call-stack limits and attaches bytecode source frames to errors.
- `workspace.rs` and `workspace_service.rs` own workspace snapshot, import and export.
- `globals.rs` synchronizes bytecode slots with Runtime-owned global and persistent storage.
- `gc.rs` registers interpreter GC roots.

### `ops/`
- Opcode-family semantics: arithmetic, comparison, arrays, stack and control flow.
- Try/catch handlers carry an explicit compiler-assigned scope. Normal control-flow edges leave only the scopes whose protected MIR regions they exit, while exceptional edges consume the innermost handler and preserve enclosing handlers.

### `call/`
- Bytecode call decoding and interpreter-frame preparation for builtins, closures and `feval`.
- Comma-list expansion, callable descriptors, object brace dispatch, function-entry preparation, argument validation and defaults, and output contracts are delegated to Runtime, so the VM, native and browser executors share one language implementation.

### `object/`
- Runtime class registration from compiled class declarations.

### `accel/`
- Acceleration support for compile and run time.
- `graph.rs` and `stack_layout.rs` hold fusion graph metadata.
- `fusion.rs` and `fusion/` run fused GPU regions and write their results back.
- `auto_promote.rs` promotes the operands of elementwise, matrix-multiply and transpose operations to the GPU provider.
- `residency_tests.rs` checks that GPU values held in containers and closures are released with their owners.

## Part of RunMat

RunMat compiles and runs MATLAB-syntax code on CPUs and GPUs.

- Product: https://runmat.com
- Docs: https://runmat.com/docs/runtime/vm
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 with the RunMat Free Use grant. Each version converts to the Apache License 2.0 three years after it is first published. See https://runmat.com/license.
