# runmat-meshing-execution

`runmat-meshing-execution` runs the RunMat mesher's curve, surface, volume and solver-projection stages as execution tasks and publishes their results as shared artifacts. Through it, a mesh can be generated locally or on remote workers, and verified stage results are reused when their canonical identity matches.

This crate is the narrow dependency-direction bridge from meshing-owned deterministic artifacts to RunMat's portable execution and artifact contracts.

`runmat-meshing-core` remains authoritative for geometric stages, logical identities, chunks,
manifests, and closure validation. The execution and execution-artifact crates remain authoritative
for values, authorization, encryption context, storage, transfer, retries, fencing, and result
commit. This bridge translates between those domains without teaching the scheduler meshing
semantics. Its serial reference adapter validates host envelopes and input closures, supplies
algorithm-local cancellation/budget/progress control to meshing-owned stage kernels, and converts
validated logical records into fenced shared-artifact publications. It does not implement geometry
algorithms or select stage behavior.

This crate is part of RunPhysics, RunMat's simulation product. Most users want RunPhysics itself, or the `runmat` command-line tool (`runmat mesh part.step`), instead. The API is internal to RunMat: it changes between releases without notice and is not stable for outside use.

## Part of RunPhysics

RunPhysics turns exact CAD geometry into deterministic Tet4 or Tet10 solver meshes and runs finite element and multiphysics studies on them. It shares one runtime, matrix and GPU math layer, parallel and distributed execution layer, and sign-in with RunMat and CompileCAD.

- Product: https://runphysics.com
- Docs: https://runphysics.com/docs/simulation/meshing
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 (each release converts to Apache 2.0 three years after its release date). See https://runmat.com/license.
