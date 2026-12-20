# runmat-geometry-core

`runmat-geometry-core` defines the geometry data model that RunMat's importers, meshers, simulation studies and runtime share. It holds `GeometryAsset` (source, tessellation, surface meshes, named regions and diagnostics), the exact B-rep model and topology (`ExactBRepModel`, `ExactBody`, faces, edges and vertices with persistent ids), NURBS curves and surfaces, faceted solids, assemblies and instances, material evidence, cross-section definitions, healing reports, revision maps and STEP AP242 exchange records. It validates exact topology and encodes and decodes each artifact in a versioned, canonical form with a content digest.

This crate is part of RunMat's geometry layer, which RunPhysics, CompileCAD's importers and the RunMat runtime use; most users want RunPhysics, CompileCAD or the `runmat` crate instead. Its API changes between releases and is not stable for outside use.

The `tool-schema` feature adds JSON Schema derives (`schemars`) to the model types, for tool definitions that embed them.

## Part of RunPhysics

RunPhysics imports CAD files into this model, meshes it and applies loads to its named regions; the RunMat runtime's geometry functions read the same assets. CompileCAD, RunPhysics and RunMat share one runtime, math substrate and sign-in.

- Products: https://runphysics.com, and https://compilecad.com for CAD import and export
- Docs: https://runphysics.com/docs/simulation/geometry and https://compilecad.com/docs/mcad/import-export
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 (each release converts to Apache 2.0 three years after its release date). See https://runmat.com/license.
