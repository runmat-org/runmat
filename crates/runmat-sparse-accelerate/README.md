# runmat-sparse-accelerate

`runmat-sparse-accelerate` runs the smoothed-aggregation multigrid preconditioner of `runmat-sparse-solvers` on a GPU. `DeviceAmg` exports a host multigrid hierarchy in single precision, uploads it once through the RunMat accelerator provider (the wgpu provider in `runmat-accelerate`, which owns the device, pipelines and residency), and applies it as a `Preconditioner<f64>`. Each application uploads the residual and downloads the correction; everything else stays on the device. `DeviceApply::VCycle` applies one V-cycle. `DeviceApply::InnerCg` runs a few device conjugate gradient steps preconditioned by the V-cycle, which makes it a variable preconditioner, so the drivers pair it with flexible CG or flexible GMRES.

The device works in `f32`. The outer Krylov iteration stays in `f64` on the host and checks convergence against its own `f64` true residual, so the accuracy of the solution does not depend on device precision. WebAssembly builds have no device path; callers solve on the host there.

This crate is part of RunPhysics, RunMat's simulation product. Most users want RunPhysics itself, which uses this path for multigrid-preconditioned conjugate gradient solves when a study runs on the accelerator backend and a GPU provider is available. The API is internal to RunMat: it changes between releases without notice and is not stable for outside use.

## Part of RunPhysics

RunPhysics runs finite element and multiphysics studies on exact CAD geometry. It shares one runtime, matrix and GPU math layer, parallel and distributed execution layer, and sign-in with RunMat and CompileCAD.

- Product: https://runphysics.com
- Docs: https://runphysics.com/docs/simulation/solves
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 (each release converts to Apache 2.0 three years after its release date). See https://runmat.com/license.
