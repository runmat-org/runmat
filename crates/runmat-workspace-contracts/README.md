# runmat-workspace-contracts

`runmat-workspace-contracts` defines the typed requests and results for reading a whole RunMat project at one revision and publishing a set of file changes atomically. It covers coherent captures (`WorkspaceCaptureRequest`, `WorkspaceSnapshot`), conditional multi-file publication (`WorkspacePublicationRequest`, `WorkspacePublicationOutcome`), byte and entry budgets derived from a run's admitted resources (`WorkspaceBudget`), and a paged streaming protocol for large remote workspaces. Storage providers decide arbitration and durability; callers never emulate a capture or publication with a series of ordinary reads and writes.

This crate is part of RunMat's filesystem layer (`runmat-filesystem`); most users want the `runmat` CLI or the `runmat` crate instead. Its API is not stable for outside use.

## Features

- `ts`: derives TypeScript bindings with `ts-rs`.
- `openapi`: derives OpenAPI schemas with `utoipa`.

The streaming protocol is described in [`docs/workspace-streaming.md`](https://github.com/runmat-org/runmat/blob/main/crates/runmat-workspace-contracts/docs/workspace-streaming.md).

## Part of RunMat

RunMat runs MATLAB-syntax code on your computer, in the browser and on clusters, against the same project files.

- Product page: https://runmat.com
- Docs: https://runmat.com/docs/runtime/fs
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 (each release converts to Apache 2.0 three years after its release date). See https://runmat.com/license.
