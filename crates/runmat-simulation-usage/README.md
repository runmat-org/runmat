# runmat-simulation-usage

`runmat-simulation-usage` counts the numerical work a simulation run does. It defines `OperationCount`, an exact count of reference floating-point operations serialized as a decimal string so JavaScript clients can read values above 2^53 without rounding, plus usage categories (meshing, assembly, factorization, solve), a fixed-size per-run `UsageLedger` that kernels reserve against and report into without heap allocation or per-operation locking, and the grant-target and outage-window rules shared by lease clients.

This crate is part of the simulation usage accounting shared by RunPhysics studies and the RunMat runtime; most users want the `runmat` CLI instead. Its API is not stable for outside use.

Kernel owners supply counts from defined reference algorithms. The crate has no account policy, wall-time conversion, implicit counters or allocation hooks; network grant renewal and account policy belong to the host that admits the run.

## Part of RunPhysics

RunPhysics runs FEA and multiphysics studies on the same runtime, matrix and GPU math substrate, parallel and distributed execution substrate, and sign-in as RunMat and CompileCAD.

- Product page: https://runphysics.com
- Docs: https://runphysics.com/docs/simulation/usage-accounting
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 (each release converts to Apache 2.0 three years after its release date). See https://runmat.com/license.
