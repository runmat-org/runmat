# runmat-meshing

`runmat-meshing` is the umbrella package of the RunMat mesher. It exports no API. Its tests check the layout of the meshing crates and the rules their sources follow: stage implementations stay out of `runmat-meshing-core`, no code treats a tessellation as the CAD authority, retired contracts stay deleted, development observability stays test-only, meshing code carries no lint suppressions, and meshing code uses no analysis or material vocabulary.

The mesher itself is split across these crates:

| Crate | Role |
| --- | --- |
| `runmat-meshing-core` | Meshing contracts, solver-mesh topology, geometric predicates and quality checks |
| `runmat-meshing-size` | Sizing fields and adaptive refinement sizing |
| `runmat-meshing-curve` | CAD edge discretization |
| `runmat-meshing-surface` | Triangulation of exact CAD faces |
| `runmat-meshing-tetrahedron` | Constrained Delaunay tetrahedralization and solver-mesh projection |
| `runmat-meshing-execution` | Bridge to RunMat's execution and artifact services |

These crates are part of RunPhysics, RunMat's simulation product. Most users want RunPhysics itself, or the `runmat` command-line tool (`runmat mesh part.step`), instead. Their APIs are internal to RunMat: they change between releases without notice and are not stable for outside use.

## Part of RunPhysics

RunPhysics turns exact CAD geometry into deterministic Tet4 or Tet10 solver meshes and runs finite element and multiphysics studies on them. It shares one runtime, matrix and GPU math layer, parallel and distributed execution layer, and sign-in with RunMat and CompileCAD.

- Product: https://runphysics.com
- Docs: https://runphysics.com/docs/simulation/meshing
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 (each release converts to Apache 2.0 three years after its release date). See https://runmat.com/license.
