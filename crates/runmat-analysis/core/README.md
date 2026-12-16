# runmat-analysis-core

`runmat-analysis-core` defines the solver-independent model of a finite element analysis: materials and their assignment to regions, constraints, loads and other excitations, interfaces and connectors, initial conditions, signals, coordinate frames, studies, procedures, requested outputs and assessments. It also validates that model before any meshing or solving starts, for example that a physics family can run a requested procedure and that a procedure publishes a requested output quantity. The `.fea` compiler (`runmat-analysis-language`) produces these types, and the assembly and solve crates (`runmat-analysis-fea`, `runmat-analysis-execution`) consume them.

This crate is part of RunPhysics, RunMat's simulation product. Most users want RunPhysics itself, or the `runmat` command-line tool (`runmat check study.fea`, `runmat run study.fea`), instead. The API is internal to RunMat: it changes between releases without notice and is not stable for outside use.

## Capability table

The build script generates `ANALYSIS_IDENTITIES` from the capability ledger at `docs/simulation/ledger.json` in the repository. Each row names a physics family and procedure. A row with ledger status `release` runs in this release. A row with status `pending` is planned and carries its pending capability id, so `runmat check` reports it as not yet available instead of accepting it. The published [validation status](https://runphysics.com/docs/simulation/validation/status) page is generated from the same ledger.

## Features

- `tool-schema`: derives JSON Schema (through `schemars`) for the model types that tool and agent integrations exchange.

## Part of RunPhysics

RunPhysics runs finite element and multiphysics studies on exact CAD geometry. It shares one runtime, matrix and GPU math layer, parallel and distributed execution layer, and sign-in with RunMat and CompileCAD.

- Product: https://runphysics.com
- Docs: https://runphysics.com/docs/simulation
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 (each release converts to Apache 2.0 three years after its release date). See https://runmat.com/license.
