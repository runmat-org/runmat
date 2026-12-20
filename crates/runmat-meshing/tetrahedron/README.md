# runmat-meshing-tetrahedron

`runmat-meshing-tetrahedron` fills the volume of a CAD solid with tetrahedra. Starting from a piecewise linear complex built from the surface mesh, it builds a constrained Delaunay tetrahedralization: it inserts the points, recovers the boundary segments and facets, and carves away tetrahedra outside the solid. It then refines the volume against the metric field of `runmat-meshing-size`, removes slivers and improves quality with local flips and cavity edits that roll back when a check fails. For adaptive studies it refines and coarsens an existing mesh and records the lineage needed to transfer fields between meshes. The last step projects the result to solver topology, including elevation to quadratic Tet10 elements, and validates it.

This crate is part of RunPhysics, RunMat's simulation product. Most users want RunPhysics itself, or the `runmat` command-line tool (`runmat mesh part.step`), instead. The API is internal to RunMat: it changes between releases without notice and is not stable for outside use.

## Part of RunPhysics

RunPhysics turns exact CAD geometry into deterministic Tet4 or Tet10 solver meshes and runs finite element and multiphysics studies on them. It shares one runtime, matrix and GPU math layer, parallel and distributed execution layer, and sign-in with RunMat and CompileCAD.

- Product: https://runphysics.com
- Docs: https://runphysics.com/docs/simulation/meshing
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 (each release converts to Apache 2.0 three years after its release date). See https://runmat.com/license.
