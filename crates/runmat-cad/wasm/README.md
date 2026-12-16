# runmat-cad-wasm

`runmat-cad-wasm` is the CompileCAD design runtime. It compiles `.part`, `.assembly` and `.drawing` files into the projection the Outline and Properties panels read and the display the model canvas draws, runs Evaluate commands, applies catalog edits as minimal text changes and exports STEP AP242. The CompileCAD desktop app and browser editor call it inside the geometry host (`runmat-geometry-wasm-host`); the design tools and the language server call its Rust modules directly.

This crate is part of RunMat's CAD layer; most users want CompileCAD (the desktop app or the browser) instead. Its API changes between releases and is not stable for outside use.

## Entry points

With the default `bindings` feature, these functions are exported through `wasm-bindgen`. Each takes and returns JSON text, and `files` maps workspace paths to file text.

| Function | Returns |
|---|---|
| `dependencies(path, text)` | The files `path` needs beyond itself |
| `compile(path, text, files, options)` | `{ projection?, display?, diagnostics }` for a part, assembly or drawing, including exploded views and motion studies for an assembly |
| `analyze(path, text, files, request)` | An Evaluate command's results table, such as mass properties or interference |
| `edit(path, text, files, request)` | The changed files and a summary, or a message with diagnostics |
| `export(path, text, files, request)` | The part or assembly as a STEP AP242 file |

Geometry comes from the kernel installed with `kernel::install`. The product installs the OCCT kernel; without one, a grid reference kernel stands in for tests. Every compile result names its kernel. Malformed input is reported as a diagnostic.

Rust callers that link this crate into another WebAssembly module set `default-features = false` and use the plain-Rust modules, such as `runtime`.

## Part of CompileCAD

CompileCAD models parts, assemblies, drawings and circuit boards as text files and runs the same runtime in the desktop app and the browser.

- Product: https://compilecad.com
- Docs: https://compilecad.com/docs/mcad/guides/model-a-part
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 (each release converts to Apache 2.0 three years after its release date). See https://runmat.com/license.
