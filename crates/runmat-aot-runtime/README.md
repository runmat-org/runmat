# runmat-aot-runtime

`runmat-aot-runtime` is the runtime host linked into every standalone executable that `runmat compile` produces. At startup it decodes and verifies the program's Native IR, function-registry and resume-point payloads, binds the linked `runmat_aot_entry` symbol, and runs the program through `runmat-native-executor` with the same `runmat-runtime` semantics as the `runmat` CLI.

This crate is part of RunMat's native compilation toolchain; most users want `runmat compile` in the `runmat` CLI instead. It is not a public SDK or a separately installed runtime, and its API is not stable for outside use.

## How it is built and linked

The crate builds as an `rlib` for tests and a `staticlib` for distribution. The static archive is embedded in the matching `runmat` executable. The `runmat-aot` orchestration layer checks target, ABI, catalog, archive and linker compatibility before linking.

Native-specialized executables use the archive's ordinary runtime discovery. Closed-world executables reference the exact stable symbols derived from the reachable builtin catalog bindings and install those bindings for each invocation, so nested builtin calls cannot fall back to the process-global registry. The linker extracts only referenced archive members and dead-strips unused sections. Runtime Native IR decoding keeps its portable HIR/MIR operation schema, but the parser, lowering, static analysis, Core, object emission, VM and JIT are not part of a closed-world executable.

This crate does not compile source, lower MIR, emit objects, select reachability, discover a linker, or carry a second builtin, value or runtime implementation. Its exported C boundary copies and validates every linked payload before decoding and catches panics before they can unwind into the generated launcher.

## Part of RunMat

RunMat runs MATLAB-syntax code on CPUs and GPUs and compiles it into standalone executables.

- Product page: https://runmat.com/runtime/compile
- Docs: https://runmat.com/docs/runtime/getting-started/cli#compile
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 (each release converts to Apache 2.0 three years after its release date). See https://runmat.com/license.
