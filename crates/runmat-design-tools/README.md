# runmat-design-tools

`runmat-design-tools` runs CompileCAD's design tools over `.part`, `.assembly`, `.drawing`, `.circuit`, `.circuit.layout` and `.module` files. Each tool is a deterministic function of its JSON input and the workspace files the caller passes in (path to text); no tool touches a file system, a network or a clock. The `runmat` CLI, the language server, the CAD geometry host and the servers that expose these tools to MCP clients and the in-app agent all call `call`.

| Tool | Returns |
|---|---|
| `design.check` | Diagnostics of the regenerated file (root causes, the features that failed because of each, source ranges) and the resolved inputs |
| `design.render` | A PNG of a named view or camera through the desktop renderer (`render` feature) |
| `design.inspect` | Named faces, regions, published values, inputs, features, mates, BOM, mass properties, components, nets and rooms |
| `design.drc`, `design.erc` | Rule violations with objects, location and source range |
| `design.import` | Circuit board projects and STEP files, as staged RunMat sources |
| `design.export` | STEP, STL, 3MF, glTF, DXF, DWG, PDF drawing sheets, board fabrication sets and netlists |
| `design.simulate` | A circuit's simulation results |
| `design.overview` | What a file is, its check state and the files linked to it |
| `design.propose_edit` | Source text or a catalog command, as a staged change with its diff and the diagnostics after it |
| `design.seat_part` | A component seated against another with a mate, as a staged change with the solved pose, interference and clearance |

This crate is part of RunMat's CAD layer; most users want CompileCAD, or the `runmat` CLI's `design` and `check` commands, instead. Its API changes between releases and is not stable for outside use.

## Features

- `occt`: regenerate on the OCCT kernel that the desktop app and browser use, so results match the desktop app and STEP export writes exact AP242. Without it, the tools regenerate on the grid test kernel.
- `render`: `design.render` through RunMat's plotting renderer, headless on wgpu.
- `m-values`: compute design values from `.m` functions in a native RunMat session.

## Example

```rust
use runmat_design_tools::{call, Files};
use serde_json::json;

let plate = "part plate {\n    sketch s on origin.xy {\n        c = circle(center = [0 mm, 0 mm], radius = 10 mm)\n    }\n    feature body = extrude(profile = sketch.s, distance = 3 mm)\n}\n";
let files: Files = [("/p/plate.part".to_owned(), plate.to_owned())].into();

let report = call("design.check", json!({ "path": "/p/plate.part" }), &files)?;
assert_eq!(report["errors"], 0);
```

`dependencies(path, text)` lists the files a design needs; the caller reads those, and theirs, before calling a tool.

## Part of CompileCAD

CompileCAD models parts, assemblies, drawings and circuit boards as text files, and the same tools answer the desktop app, the command line and the agent.

- Product: https://compilecad.com
- Docs: https://compilecad.com/docs/mcad/evaluate, https://compilecad.com/docs/ecad/circuit/rules-and-checks and https://compilecad.com/docs/mcad/import-export
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 (each release converts to Apache 2.0 three years after its release date). See https://runmat.com/license.
