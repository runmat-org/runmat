# runmat-analysis-language

`runmat-analysis-language` compiles typed `.fea` study source into the canonical analysis model of `runmat-analysis-core`. `FeaCompiler` resolves geometry, mesh, material, model, study, execution and output declarations against a host, checks their types, units and references, and returns a checked program with diagnostics. The crate also answers the host requests that only `.fea` makes, such as geometry inspection and execution profiles. The general language machinery it builds on (module and function sources, the module graph, binding, the operation catalog and diagnostics) lives in `runmat-language` and is re-exported here. This crate runs no numerics, holds no runtime values and touches no filesystem.

This crate is part of RunPhysics, RunMat's simulation product. Most users want RunPhysics itself, or the `runmat` command-line tool (`runmat check study.fea`), instead. The API is internal to RunMat: it changes between releases without notice and is not stable for outside use.

The build script embeds the simulation reference pages from `docs/simulation` in the repository as `FEA_REFERENCE_DOCUMENTS`, together with the release status of every capability from the capability ledger (`docs/simulation/ledger.json`). The RunMat agent reads these to learn which features the binary runs and which are pending.

## Features

- `tool-schema`: derives JSON Schema for the types that tool and agent integrations exchange.

## Part of RunPhysics

RunPhysics runs finite element and multiphysics studies on exact CAD geometry. It shares one runtime, matrix and GPU math layer, parallel and distributed execution layer, and sign-in with RunMat and CompileCAD.

- Product: https://runphysics.com
- Docs: https://runphysics.com/docs/simulation/reference/declarations
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 (each release converts to Apache 2.0 three years after its release date). See https://runmat.com/license.
