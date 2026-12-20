# runmat-execution-runner

`runmat-execution-runner` is RunMat's portable, deterministic execution driver. It schedules the work behind `parfor`, `spmd`, background tasks, distributed runs and test attempts: it owns the task graph, resource scheduling, pool and worker state, attempts, result fencing, cancellation, deadlines, retry policy, event sequencing and recovery snapshots. The same driver runs in native processes, in the browser and on cluster nodes.

This crate is part of RunMat's execution layer; most users want the `runmat` CLI or the `runmat` crate instead. Its API is not stable for outside use.

## Design

The driver is an actor. Callers enqueue ordered commands, the actor is the only writer of scheduler state, and provider backends receive immutable attempt requests and return reports. Backends never change driver state.

The crate has no dependency on native processes, the filesystem, the network, Core, the MATLAB `Value` type, tests, Desktop, Server, tenancy, billing or any platform. Native, browser and remote hosts implement its provider ports.

Recovery snapshots keep each attempt's original terminal disposition, logical driver closure time and available worker accounting. The driver restores only snapshots of the current schema version. `task_attempt_history` returns the complete ordinal history of a task's attempts, and `task_resource_aggregate` rejects active or unaccounted attempts instead of reporting only the winning retry. Closing an attempt for a lost worker does not prove that the process stopped or how many resources it used. See the [attempt-history qualification boundary](https://github.com/runmat-org/runmat/blob/main/docs/simulation/qualification/attempt-history.md).

## Part of RunMat

RunMat runs MATLAB-syntax code on CPUs, GPUs and clusters. RunMat, CompileCAD and RunPhysics share this execution layer, along with one runtime, matrix and GPU math substrate, and sign-in.

- Product page: https://runmat.com/runtime/parallel
- Docs: https://runmat.com/docs/runtime/execution/parallel
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 (each release converts to Apache 2.0 three years after its release date). See https://runmat.com/license.
