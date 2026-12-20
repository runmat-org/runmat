# runmat-analysis-distributed

`runmat-analysis-distributed` solves one finite element problem across several cooperating ranks with domain decomposition. It graph-partitions the solver mesh into non-overlapping element subdomains. Each rank owns the degrees of freedom of its subdomain's nodes, assembles its own elements plus one overlapping element layer, and factorizes its overlapping subdomain operator with a sparse direct method. The ranks then run a two-level additive Schwarz preconditioned conjugate gradient iteration. The coarse space holds each subdomain's null-space modes (one constant for scalar fields, the six rigid-body modes for elasticity), so iteration counts stay bounded as the number of subdomains grows. Ranks exchange only interface values with their neighbors and small reductions; no rank holds the global operator.

The `Communicator` trait connects ranks. `ThreadCommunicator` runs them as threads in one process, and `TcpCommunicator` runs them as processes on one machine or on several nodes. `solve_in_threads` partitions, solves and gathers in one call for the in-process case. The RunMat native worker (`runmat-execution-runner-native`) uses this crate for cooperative solves of small-strain linear elasticity and steady conduction.

This crate is part of RunPhysics, RunMat's simulation product. Most users want RunPhysics itself, or the `runmat` command-line tool, which places cooperative solves from a study's execution policy. The API is internal to RunMat: it changes between releases without notice and is not stable for outside use.

## Part of RunPhysics

RunPhysics runs finite element and multiphysics studies on exact CAD geometry. It shares one runtime, matrix and GPU math layer, parallel and distributed execution layer, and sign-in with RunMat and CompileCAD.

- Product: https://runphysics.com
- Docs: https://runphysics.com/docs/simulation/studies/execution-parallel-and-distributed
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 (each release converts to Apache 2.0 three years after its release date). See https://runmat.com/license.
