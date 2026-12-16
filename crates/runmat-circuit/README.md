# runmat-circuit

`runmat-circuit` is the core library of CompileCAD's electrical CAD. It reads `.circuit` schematics and `.circuit.layout` boards, flattens hierarchy and extracts nets, runs the electrical rules check (ERC) and the incremental design rules check (DRC), fills copper pours, routes, and writes fabrication outputs. Board geometry is integer nanometers with exact polygon booleans, and every map is ordered, so the same input always gives the same output. The CompileCAD editors in the desktop app and the browser call its document runtime (`runtime`), and the design tools (`runmat-design-tools`) call it for checks, imports and exports.

This crate is part of RunMat's electrical CAD layer; most users want CompileCAD instead. Its API changes between releases and is not stable for outside use.

## What it contains

| Area | Modules |
|---|---|
| Logical design | `ir` (sheets, components, nets, buses, harnesses, multi-channel repetition, variants, net classes, differential pairs), `elab`, `erc`, `schematic`, `library` (part pool and IPC-7351 footprint generators), `simulation` (typed simulation sections) |
| Physical design | `layout` (outline, stackup, rigid-flex, placement, tracks, vias, zones, keepouts, rooms), `zone`, `drc`, `connectivity`, `route`, `router`, `autoroute` (fanout and a grid maze router), `impedance` and `high_speed` (controlled impedance, matched lengths), `eco` (schematic and board sync) |
| Interchange and outputs | `kicad` (KiCad 8, 9 and 10 board, footprint, schematic, symbol and rules files), `import` (projects from other PCB tools, with a report of what was carried and what was approximated), `fab` (Gerber X2 and job file, Excellon, ODB++, IPC-D-356A, BOM and pick-and-place per variant), `ipc2581` (IPC-2581 revision C), `netlists` (KiCad and EDIF 2.0.0) |
| Views and review | `display`, `board3d`, `review` (design-review suites with typed fixes) |
| Simulation hand-off | `fea`: the board as a layered source for RunPhysics studies, with named regions, a material per layer and a power map |

The `openapi` feature derives `utoipa` schemas for the part record that the server's part search returns.

## Part of CompileCAD

CompileCAD draws schematics and lays out boards as text files, next to the mechanical parts and assemblies they fit into. It shares one runtime, math substrate and sign-in with RunMat and RunPhysics.

- Product: https://compilecad.com/#electrical
- Docs: https://compilecad.com/docs/ecad/guides/draw-a-schematic, https://compilecad.com/docs/ecad/layout and https://compilecad.com/docs/ecad/fabrication
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 (each release converts to Apache 2.0 three years after its release date). See https://runmat.com/license.
