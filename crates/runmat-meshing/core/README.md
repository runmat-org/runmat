# runmat-meshing-core

`runmat-meshing-core` defines the contracts every stage of the RunMat mesher shares. It holds the meshing request and its resolved sizes, stage identities and manifests, chunked canonical stage payloads and their closure checks, the solver-mesh artifact (nodes, Tet4 and Tet10 elements, boundary faces and edges, named regions, interfaces and contacts) and its topology validation, and the progress, failure, evidence and resource-budget records each stage reports. It also provides the geometric predicates (orientation, circumsphere and distance tests), element quality and Tet10 checks, and a check-time estimate of a solver mesh's element and node counts from the geometry and mesh settings before any meshing runs.

The stage crates (`runmat-meshing-curve`, `-surface`, `-tetrahedron`) implement the algorithms; this crate holds no stage algorithm of its own.

This crate is part of RunPhysics, RunMat's simulation product. Most users want RunPhysics itself, or the `runmat` command-line tool (`runmat mesh part.step`), instead. The API is internal to RunMat: it changes between releases without notice and is not stable for outside use.

## Part of RunPhysics

RunPhysics turns exact CAD geometry into deterministic Tet4 or Tet10 solver meshes and runs finite element and multiphysics studies on them. It shares one runtime, matrix and GPU math layer, parallel and distributed execution layer, and sign-in with RunMat and CompileCAD.

- Product: https://runphysics.com
- Docs: https://runphysics.com/docs/simulation/meshing
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 (each release converts to Apache 2.0 three years after its release date). See https://runmat.com/license.
