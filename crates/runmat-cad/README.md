# runmat-cad

`runmat-cad` is the mechanical design layer of CompileCAD. It parses and prints `.part`, `.assembly` and `.drawing` files, builds the part, assembly and drawing models, resolves persistent names and references, plans regeneration and reports diagnostics with their root cause. It holds no geometry kernel: it drives one through the `runmat-geometry-kernel` traits, and reaches the sketch solver, unit authority and value evaluator through traits of its own. The CAD runtime (`runmat-cad-wasm`), the design tools (`runmat-design-tools`) and the language server use it directly.

This crate is part of RunMat's CAD layer; most users want CompileCAD (the desktop app or the browser) instead. Its API changes between releases and is not stable for outside use.

## What it contains

| Module | Contents |
|---|---|
| `syntax` | The `.part`, `.assembly` and `.drawing` front ends on the shared design grammar: parse, print, structured edits and the model projection |
| `model` | The part document: inputs, sketches, datums, features, outputs, regions, published values, materials and configurations |
| `assembly` | Product structure, variants, mates, patterns, fastener rules, representations, BOM and interference |
| `drawing` | Sheets, views by reference, associative annotations and tables |
| `refs`, `regen` | Persistent naming, the history contract kernels emit, dependency analysis and regeneration, with a grid test kernel |
| `diagnostics` | Root cause versus cascade, diagnostic codes and typed repairs |
| `pmi`, `step` | Semantic PMI (datums, GD&T, sizes, finishes), written into and read from STEP AP242 files |
| `config`, `props`, `dfm`, `evaluate` | Design tables, property schemas and check packs, design-for-manufacture checks, and Evaluate requests |
| `index` | The deterministic JSON projection the editors read |
| `metering` | The usage-metering seam for sketch solves, mate solves and regenerations |

The `schema` feature adds a JSON Schema for `index::FileState`.

## Part of CompileCAD

CompileCAD models parts, assemblies, drawings and circuit boards as text files, and shares one runtime, math substrate and sign-in with RunMat and RunPhysics.

- Product: https://compilecad.com
- Docs: https://compilecad.com/docs/mcad/files and the file format reference at https://runmat.com/docs/eml
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 (each release converts to Apache 2.0 three years after its release date). See https://runmat.com/license.
