# runmat-meshing-curve

`runmat-meshing-curve` is the first geometric stage of the RunMat mesher. It discretizes the edges of an exact CAD model into curve meshes, sizing each segment from the metric field of `runmat-meshing-size` and the curve's own geometry. Each CAD edge is meshed once and shared by every face that uses it, so neighboring faces see identical boundary nodes. The crate validates the curve geometry and split sets, partitions large edge sets into batches, and encodes and decodes the resulting shared-curve meshes in canonical form for the surface stage (`runmat-meshing-surface`).

This crate is part of RunPhysics, RunMat's simulation product. Most users want RunPhysics itself, or the `runmat` command-line tool (`runmat mesh part.step`), instead. The API is internal to RunMat: it changes between releases without notice and is not stable for outside use.

## Part of RunPhysics

RunPhysics turns exact CAD geometry into deterministic Tet4 or Tet10 solver meshes and runs finite element and multiphysics studies on them. It shares one runtime, matrix and GPU math layer, parallel and distributed execution layer, and sign-in with RunMat and CompileCAD.

- Product: https://runphysics.com
- Docs: https://runphysics.com/docs/simulation/meshing
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 (each release converts to Apache 2.0 three years after its release date). See https://runmat.com/license.
