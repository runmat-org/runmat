# runmat-geometry-io

`runmat-geometry-io` imports geometry files into the `runmat-geometry-core` model and runs CompileCAD's geometry kernel on OCCT (Open CASCADE Technology). `import_geometry` reads STL, OBJ, PLY and glTF meshes and, with OCCT, STEP, IGES and BREP files into a `GeometryAsset` with an `ImportReport` of diagnostics. `import_exact_cad` imports exact B-rep with persistent face, edge and vertex names, source units, assembly structure, healing and STEP AP242 semantics. `detect_geometry_format` picks the format from the file name and bytes, and the preview session API streams a large model to a viewer in chunks.

With the `occt-kernel` feature, `OcctKernel` implements the `runmat-geometry-kernel` contract, so `runmat-cad` regenerates parts on exact B-rep and writes STEP.

This crate is part of RunMat's geometry layer, which CompileCAD and RunPhysics both use; most users want CompileCAD, RunPhysics or the `runmat` crate instead. Its API changes between releases and is not stable for outside use.

## Features and build

| Feature | Adds |
|---|---|
| `occt-native` | The OCCT backend through a C++ bridge: exact STEP, IGES and BREP import |
| `occt-kernel` | `occt-native` plus the kernel programs behind `OcctKernel` |
| `occt-wasm-host` | On `wasm32`, STEP, IGES and BREP import through the OCCT geometry host module that the page loads |

With `occt-native`, the build script compiles a bundled OCCT through `occt-sys`, which needs CMake. To link an installed OCCT instead, set `RUNMAT_OCCT_ROOT`, or set `RUNMAT_OCCT_INCLUDE_DIR` and `RUNMAT_OCCT_LIB_DIR` together. `RUNMAT_OCCT_LINK_MODE` is `static` (default) or `dylib`; `dylib` needs an installed OCCT.

## Part of CompileCAD and RunPhysics

CompileCAD regenerates parts and exports STEP through this crate's kernel, and RunPhysics imports the CAD geometry its studies mesh.

- Products: https://compilecad.com and https://runphysics.com
- Docs: https://compilecad.com/docs/mcad/import-export and https://runphysics.com/docs/simulation/geometry
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 (each release converts to Apache 2.0 three years after its release date). See https://runmat.com/license.
