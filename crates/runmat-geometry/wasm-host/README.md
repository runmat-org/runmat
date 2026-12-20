# runmat-geometry-wasm-host

`runmat-geometry-wasm-host` builds the OCCT geometry host that CompileCAD and RunPhysics run in the browser and in the desktop app's worker. Built for Emscripten, it produces a WebAssembly module with a C ABI that takes and returns JSON:

| Export | Does |
|---|---|
| `runmat_occt_exact_import` | Imports a CAD file as exact B-rep or as a preview mesh |
| `runmat_occt_exact_execute` | Materializes and meshes a simulation study's geometry |
| `runmat_cad_call`, `runmat_cad_call_framed` | Runs the CompileCAD design runtime (`runmat-cad-wasm`) and the design tools on the OCCT kernel |
| `runmat_occt_exact_free`, `runmat_cad_free_framed` | Frees a response from the same module instance |

The native build of the binary reads one JSON request on standard input (`--cad` for a CAD call, `--execute` for an execution request) and prints the response, so tests can check that native and WebAssembly builds answer the same.

This crate is part of RunMat's geometry layer; most users want CompileCAD or RunPhysics instead. Its ABI changes between releases and is not stable for outside use.

## Part of CompileCAD and RunPhysics

CompileCAD regenerates, displays and exports designs in this host, and RunPhysics imports and meshes study geometry in it. CompileCAD, RunPhysics and RunMat share one runtime, math substrate and sign-in.

- Products: https://compilecad.com and https://runphysics.com
- Docs: https://compilecad.com/docs/mcad/import-export and https://runphysics.com/docs/simulation/geometry
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 (each release converts to Apache 2.0 three years after its release date). See https://runmat.com/license.
