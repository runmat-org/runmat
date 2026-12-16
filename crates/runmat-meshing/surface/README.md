# runmat-meshing-surface

`runmat-meshing-surface` meshes the faces of an exact CAD model. For each face it builds the boundary from the shared curve meshes of `runmat-meshing-curve`, splits the face into parameter charts, triangulates each chart with a constrained Delaunay triangulation, recovers the boundary segments and carves the face domain. It then refines the triangles against the metric field of `runmat-meshing-size`, evaluates the result on the exact surface geometry and accepts the face only after validation. Faces are meshed in partitions, and an accepted face can be reused when its inputs are unchanged. The tetrahedron stage (`runmat-meshing-tetrahedron`) takes the surface mesh as its boundary.

This crate is part of RunPhysics, RunMat's simulation product. Most users want RunPhysics itself, or the `runmat` command-line tool (`runmat mesh part.step`), instead. The API is internal to RunMat: it changes between releases without notice and is not stable for outside use.

## Part of RunPhysics

RunPhysics turns exact CAD geometry into deterministic Tet4 or Tet10 solver meshes and runs finite element and multiphysics studies on them. It shares one runtime, matrix and GPU math layer, parallel and distributed execution layer, and sign-in with RunMat and CompileCAD.

- Product: https://runphysics.com
- Docs: https://runphysics.com/docs/simulation/meshing
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 (each release converts to Apache 2.0 three years after its release date). See https://runmat.com/license.
