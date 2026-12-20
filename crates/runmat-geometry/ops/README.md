# runmat-geometry-ops

`runmat-geometry-ops` provides pure functions over the `runmat-geometry-core` model. It computes axis-aligned bounds, mesh statistics and a quality report (warnings and errors, such as unverified source units) for a `GeometryAsset`, finds a named region, resolves region selections, and plans and materializes typed exact-geometry feature graphs independently of the geometry provider. Its 2D Delaunay triangulation, boundary edges, point location and nearest-neighbor queries back the RunMat runtime's MATLAB-syntax triangulation functions. Nothing here reads files; a geometry provider plugs into feature execution through the `GeometryFeatureProvider` trait.

This crate is part of RunMat's geometry layer, which the RunMat runtime and RunPhysics use; most users want the `runmat` crate or RunPhysics instead. Its API changes between releases and is not stable for outside use.

## Part of RunPhysics and RunMat

RunPhysics uses these operations when it prepares imported geometry for meshing, and RunMat's runtime calls them from its geometry functions. CompileCAD, RunPhysics and RunMat share one runtime, math substrate and sign-in.

- Products: https://runphysics.com and https://runmat.com
- Docs: https://runphysics.com/docs/simulation/geometry
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 (each release converts to Apache 2.0 three years after its release date). See https://runmat.com/license.
