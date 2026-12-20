# runmat-native-codegen

`runmat-native-codegen` turns RunMat programs into machine code. It defines RunMat's deterministic Native IR, lowers canonical MIR into it, verifies it, and emits relocatable object files with Cranelift. The JIT (`runmat-jit`) and ahead-of-time compilation (`runmat-aot`, used by `runmat compile`) both use it, and `runmat-aot-runtime` and `runmat-native-executor` read its verified IR at run time.

This crate is part of RunMat's compiler; most users want the `runmat` CLI instead. Its API is not stable for outside use.

## Native IR and verification

The crate owns the Native IR, its verifier, MIR lowering, ABI compatibility binding, liveness and a deterministic textual form. It consumes canonical MIR, the `AnalysisStore`, executable manifests, shared facts and contracts, and the runtime-owned native ABI. It never infers types or builtins on its own.

Decoded IR must pass four checks: `NativeAssembly::verify` for structural invariants, `verify_against_manifest` for executable identity and requirements, `verify_against_analysis` for the exact admitted operation contracts, and `verify_against_mir` for construct, local, binding and canonical-name completeness. The analysis check is meaningful only together with the manifest check, which owns the `AnalysisStore` component digest. Target-specific cache keys bind the complete executable key to the Native IR schema version and the runtime ABI and layout.

Native IR keeps every ordered MIR local with its kind and optional semantic binding identity and name, so workspace, global, persistent and workspace-first name resolution never depend on executor-specific VM slots. It also keeps the argument default and validation contract for each fixed input, verified output-local identities, and a catalog of context-dependent indexing expressions, so hosts resolve `end` exactly once against the selected base shape.

## Features

The default `compiler` feature adds MIR-to-Native-IR lowering and Cranelift object production. Runtime consumers disable it and keep only the versioned Native IR schema, decoder and verifier, so a linked standalone executable carries no Cranelift or compiler-only lowering code. Web and WASM hosts use the same verified Native IR and do not compile host-native Cranelift modules.

## Object emission

Cranelift lowering and object emission consume the same verified assembly. An object manifest binds the host target and ABI, optimization policy, executable and native cache keys, exact entrypoint and function symbols, emitted bytes, and bounded embedded runtime data by digest. ELF, Mach-O and COFF are selected from the validated host target; unsupported or unprobed cross-target layouts fail before emission.

The selected AOT entry uses the stable `runmat_aot_entry` symbol; every other function gets a deterministic identity-derived symbol. Optional embedded data is canonicalized by symbol, limited in count and total size, and emitted through Cranelift's object module. The backend produces a relocatable user object only. It does not discover linkers, own a runtime archive, write output paths or set artifact-distribution policy. Hotness, tiering, entry cells, provider placement, executable-memory lifecycle, link policy and runtime language semantics live in other crates.

An AOT program manifest records its runtime binding mode. Closed-world objects contain an ordered exact builtin-binding manifest and a generated resolver that references collision-free catalog symbols in the runtime archive. Dynamic objects contain no binding list. The object manifest carries the same mode, so system linking cannot apply broad force-loading to a closed-world product or selective extraction to a dynamic one.

Generated entrypoints use the runtime-owned ABI and identify semantic work with a typed, path-independent site request that a host adapter maps back to Native IR and shared runtime operations. Generated code does not embed MIR payload layouts, runtime `Value` storage or an executor-private value ABI. Entrypoints dispatch through the exact runtime-owned resume block, and invalid function or block resume identities fail before a semantic site runs. Resume records keep position, phase and ordinal for exact-site continuation, exception transfer and deoptimization.

## Part of RunMat

RunMat runs MATLAB-syntax code on CPUs and GPUs, compiles hot code with its JIT, and compiles programs into standalone executables.

- Product page: https://runmat.com/runtime/compile
- JIT docs: https://runmat.com/docs/runtime/jit
- Compile docs: https://runmat.com/docs/runtime/getting-started/cli#compile
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 (each release converts to Apache 2.0 three years after its release date). See https://runmat.com/license.
