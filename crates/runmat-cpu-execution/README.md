# runmat-cpu-execution

`runmat-cpu-execution` runs RunMat's shared-memory CPU work inside an explicit, bounded thread budget. `with_cpu_pool` and `with_cpu_pool_cancellable` install a reusable Rayon pool of 1 to 1024 threads for one piece of work and refuse nested installation; `ordered_map`, `for_each_mut` and `for_each_mut_indexed` run data-parallel loops inside it. The crate also provides checkpointed sorts and the `machine_memory` probe of the machine's or container's memory and this process's footprint, so every local memory limit derives from one measurement.

This crate is part of RunMat's execution layer; the runtime, sparse solvers and native execution host use it. Most users want the `runmat` CLI or the `runmat` crate instead. Its API is not stable for outside use.

There is no implicit global Rayon pool: callers must install an admitted thread budget. Domains own partitioning, resource admission and result semantics. On `wasm32` the pool accepts only one thread and runs work on the calling thread, and `machine_memory` is not available.

## Part of RunMat

RunMat runs MATLAB-syntax code on all CPU cores, GPUs and clusters. RunMat, CompileCAD and RunPhysics share this execution layer, along with one runtime, matrix and GPU math substrate, and sign-in.

- Product page: https://runmat.com/runtime/parallel
- Docs: https://runmat.com/docs/runtime/execution/parallel
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 (each release converts to Apache 2.0 three years after its release date). See https://runmat.com/license.
