# runmat-execution-runner-native

`runmat-execution-runner-native` runs RunMat work in native operating-system processes. It connects the portable driver in `runmat-execution-runner` to real worker processes and supplies the native execution service behind the `runmat` CLI: program sessions and worker processes, local and remote job submission, test workloads, Parquet range workers, process output capture, and a filesystem object store for execution bundles.

The same crate hosts native execution of simulation work: geometry materialization and meshing jobs, and structural, thermal, modal, frequency, transient, buckling, acoustic, electrical, magnetic, fluid and nonlinear studies, run locally or on a cluster pool. It holds a RunMat Server simulation lease for cluster drivers through `runmat-fea-admission-native`.

This crate is part of RunMat's execution layer; most users want the `runmat` CLI instead. Its API serves the CLI and the native test runner and is not stable for outside use.

## Features

- `gui`: enables the GUI features of `runmat-core` and `runmat-runtime`.
- `occt-native`: builds the native OpenCASCADE geometry kernel into `runmat-geometry-io` and analysis execution, for studies on exact CAD geometry.

## Examples

`cooperative_scaling` measures strong and weak scaling of one finite element solve split into subdomains across 1 to N worker processes started from the example executable:

```sh
cargo run --release -p runmat-execution-runner-native --example cooperative_scaling -- \
  --physics elastic --order tet4 --cells 176x44x44 --subdomains 16 --processes 1,2,4,8,16
```

## Part of RunMat

RunMat runs MATLAB-syntax code on CPUs, GPUs and clusters. RunMat, CompileCAD and RunPhysics share this execution layer, along with one runtime, matrix and GPU math substrate, and sign-in.

- Product page: https://runmat.com/runtime/parallel
- Docs: https://runmat.com/docs/runtime/execution/remote
- Simulation: https://runphysics.com
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 (each release converts to Apache 2.0 three years after its release date). See https://runmat.com/license.
