# runmat-static-analysis

`runmat-static-analysis` checks MATLAB-syntax code without running it. `frontend::analyze_source` parses, lowers and analyzes one source and returns its diagnostics and resolution evidence; `lint_mir_analysis` runs the MIR analyses over an already lowered program. The crate also finds variables that grow inside loops, reads source-local suppression directives and complexity metrics, builds project check reports and reachability, and discovers tests for `runmat test`. The `runmat check` command and the RunMat language server report its results.

This crate is part of RunMat's compiler tooling; most users want `runmat check` in the [`runmat`](https://crates.io/crates/runmat) CLI instead. Its API is not stable for outside use: analysis domains and diagnostic codes change between releases.

## Part of RunMat

RunMat compiles and runs MATLAB-syntax code on CPUs and GPUs.

- Product: https://runmat.com
- Docs: https://runmat.com/docs/runtime/compiler/static-analysis
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 with the RunMat Free Use grant. Each version converts to the Apache License 2.0 three years after it is first published. See https://runmat.com/license.
