# runmat-meshing-size

`runmat-meshing-size` gives every meshing stage the target element size and direction at any location. It builds a metric field (a 3×3 size tensor per location) from contributions by global, region, point, curve, face and volume controls, curvature, features, proximity, loads, contacts and solution-error indicators. Contributions combine by most-restrictive intersection, and grading caps limit how fast the size changes between neighbors. The `SizingFieldService` trait serves point and segment size queries to the curve, surface and volume stages. For adaptive refinement, the crate turns solution-indicator samples into refinement markers, updates the sizing field between iterations and tracks convergence.

This crate is part of RunPhysics, RunMat's simulation product. Most users want RunPhysics itself, or the `runmat` command-line tool (`runmat mesh part.step`), instead. The API is internal to RunMat: it changes between releases without notice and is not stable for outside use.

## Part of RunPhysics

RunPhysics turns exact CAD geometry into deterministic Tet4 or Tet10 solver meshes and runs finite element and multiphysics studies on them. It shares one runtime, matrix and GPU math layer, parallel and distributed execution layer, and sign-in with RunMat and CompileCAD.

- Product: https://runphysics.com
- Docs: https://runphysics.com/docs/simulation/meshing
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 (each release converts to Apache 2.0 three years after its release date). See https://runmat.com/license.
