# runmat-execution

`runmat-execution` defines the shared data types that every RunMat execution host agrees on: program identity, typed execution IDs, user-visible handles for tasks, gangs (`spmd`) and distributed arrays, resource and lifecycle vocabulary, serialized value payloads, protocol envelopes, limits and validation. Native processes, browser workers, test runners and remote cluster nodes exchange these types, so a program and its results mean the same thing wherever they run.

This crate is part of RunMat's execution layer; most users want the `runmat` CLI or the `runmat` crate instead. Its API is not stable for outside use.

The crate has few dependencies and carries no scheduler, runtime `Value`, MATLAB behavior, threads, processes, filesystem, network transport, package solver, authentication, tenancy or billing. `runmat-runtime` converts live values to and from these payloads, `runmat-execution-runner` schedules work, and native and browser host adapters supply the mechanisms.

## Part of RunMat

RunMat runs MATLAB-syntax code on CPUs, GPUs and clusters. RunMat, CompileCAD and RunPhysics share this execution layer, along with one runtime, matrix and GPU math substrate, and sign-in.

- Product page: https://runmat.com/runtime/parallel
- Docs: https://runmat.com/docs/runtime/execution
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 (each release converts to Apache 2.0 three years after its release date). See https://runmat.com/license.
