# runmat-fea-source

`runmat-fea-source` holds the checked form of `.fea` study source that RunMat hosts share, and the bounded queries over it. It defines the check result for a source workspace (status, diagnostics, read-only previews of imported CAD), a source index that maps checked declarations and model and study members back to their source locations, paged browse queries fenced to one source revision, and text change sets with review and publication receipts. The RunMat runtime, the core session and the WebAssembly build use these types, so every RunMat host reads and edits `.fea` studies through the same checked data. The crate has no filesystem access, session, execution engine or mutable workspace state; compilation comes from `runmat-analysis-language`.

This crate is part of RunPhysics, RunMat's simulation product. Most users want RunPhysics itself, or the `runmat` command-line tool (`runmat check study.fea`), instead. The API is internal to RunMat: it changes between releases without notice and is not stable for outside use.

## Features

- `tool-schema`: derives JSON Schema for the query types that tool and agent integrations exchange.

## Part of RunPhysics

RunPhysics runs finite element and multiphysics studies on exact CAD geometry. It shares one runtime, matrix and GPU math layer, parallel and distributed execution layer, and sign-in with RunMat and CompileCAD.

- Product: https://runphysics.com
- Docs: https://runphysics.com/docs/simulation
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 (each release converts to Apache 2.0 three years after its release date). See https://runmat.com/license.
