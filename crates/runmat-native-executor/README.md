# runmat-native-executor

`runmat-native-executor` runs verified RunMat Native IR. It binds one exact Native IR function set to machine-code entrypoints, either generated at run time by the JIT or linked into a standalone executable, and owns everything about each call: invocation state, semantic callbacks into the runtime, GC roots, workspace publication, cancellation, suspension, deoptimization and on-stack replacement.

This crate is part of RunMat's compiler and runtime; most users want the `runmat` CLI instead. Its API is not stable for outside use.

The crate does not compile machine code, decide when compilation happens, publish session versions, or own frontend and bytecode fallback policy. `runmat-jit` supplies dynamically owned entrypoints and adaptive profiles; `runmat-aot-runtime` supplies linked entrypoints kept by the process image. Both paths use the same executor and the runtime-owned native ABI.

## Main types

- `NativeExecutable` makes code ownership explicit. A dynamically allocated executable keeps an opaque `Send` owner alongside its entrypoint table and measured code bytes. A linked executable records no reclaimable code-memory owner.
- `NativeExecutor::bind` verifies the Native IR and requires the executable's function identities to match it exactly before any entrypoint can run.
- `NativeInvocationRequest` describes one invocation, and `NativeExecutorOptions` configures the executor. Together they carry capture, workspace, deoptimization, OSR, representation-profile, resume-point and timing state explicitly.

## Part of RunMat

RunMat runs MATLAB-syntax code on CPUs and GPUs, compiles hot code with its JIT, and compiles programs into standalone executables.

- Product page: https://runmat.com/runtime/compile
- JIT docs: https://runmat.com/docs/runtime/jit
- Compile docs: https://runmat.com/docs/runtime/getting-started/cli#compile
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 (each release converts to Apache 2.0 three years after its release date). See https://runmat.com/license.
