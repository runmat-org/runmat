# runmat-gc

`runmat-gc` is the generational garbage collector that owns RunMat values while code runs. It allocates `runmat_value::Value`s by size class into young and old generations, collects with a mark-sweep collector (`gc_collect_minor`, `gc_collect_major`), tracks old-to-young references with a card-table write barrier, and scans registered roots: stack, global, variable-array and explicit roots, plus external root providers. It also coordinates safepoints across attached threads, runs finalizers and reports collection statistics through `gc_stats`.

This crate is part of the RunMat runtime; most users want the `runmat` CLI or the `runmat` npm package instead. The RunMat VM, JIT and builtins call it directly. Its API is not stable for outside use.

## Configuration

`GcConfig` holds generation sizes, collection thresholds, promotion age and collector threads. It has four presets, `GcConfig::low_latency()`, `high_throughput()`, `low_memory()` and `debug()`, a `GcConfigBuilder`, and `GcConfig::from_env()`. `gc_configure(config)` applies a configuration to the global collector. RunMat users select these through the `runtime.gc` settings (`preset`, `young_size_mb`, `threads`, `collect_stats`); see `runmat-config`.

Cargo features:

- `pointer-compression`: stores heap pointers as 32-bit offsets from a heap base on 64-bit targets, which limits the compressed heap to 4 GiB.
- `debug-gc`: extra collector validation.
- `profile-gc`: collection timing.

Types shared with crates that hold handles without depending on the collector (`GcHandle`, `GcRoot`, `Trace`, safepoint polls) live in `runmat-gc-api` and are re-exported here.

## Part of RunMat

RunMat runs MATLAB-syntax code on CPUs and GPUs. RunMat, CompileCAD and RunPhysics share this runtime.

- Product page: https://runmat.com
- Docs: https://runmat.com/docs/runtime/gc
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 (each release converts to Apache 2.0 three years after its release date). See https://runmat.com/license.
