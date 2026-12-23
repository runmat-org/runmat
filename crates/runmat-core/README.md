# runmat-core

`runmat-core` is RunMat's session engine. A `RunMatSession` takes execution requests for MATLAB-syntax source, compiles them through the parser, HIR, MIR and bytecode pipeline, runs them on the VM or the adaptive JIT, and keeps the workspace, figures, output streams, warnings and telemetry between requests. It also checks sources without running them, runs project tests and build tasks, and prepares and runs `.fea` simulation studies. The same engine runs in the `runmat` CLI, RunMat Desktop and the browser build.

This crate is part of RunMat's execution layer; most users want the [`runmat`](https://crates.io/crates/runmat) CLI or the [`runmat` npm package](https://www.npmjs.com/package/runmat) instead. Its Rust API serves RunMat's own hosts and is not stable for outside use: types and signatures change between releases.

## Part of RunMat

RunMat runs MATLAB-syntax code on CPUs and GPUs, and the same session engine runs CompileCAD simulation studies.

- Product: https://runmat.com
- Docs: https://runmat.com/docs/runtime/session
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 with the RunMat Free Use grant. Each version converts to the Apache License 2.0 three years after it is first published. See https://runmat.com/license.
