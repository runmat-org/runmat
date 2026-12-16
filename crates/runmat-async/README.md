# runmat-async

`runmat-async` defines `RuntimeError`, the error type that RunMat's runtime, builtins and hosts pass across execution and await points. A `RuntimeError` carries a message and optional MATLAB-style identifier, the builtin, task, phase and call frames where it happened, its failure origin, a GPU gather-retry policy and authored exception causes, and it renders source-annotated diagnostics through `miette` (`format_diagnostic`, `format_diagnostic_with_source`). Build one with `runtime_error(message)` and the `RuntimeErrorBuilder` methods (`with_identifier`, `with_builtin`, `with_call_frames`, ...). The crate also defines `InteractionKind`, the kinds of host input a script can wait for (a line, with or without echo, or a key press).

This crate is part of the RunMat runtime; most users want the `runmat` CLI or the `runmat` npm package instead. Its API is not stable for outside use.

## Part of RunMat

RunMat runs MATLAB-syntax code on CPUs and GPUs, natively and in the browser.

- Product page: https://runmat.com
- Docs: https://runmat.com/docs/runtime/execution/async
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 (each release converts to Apache 2.0 three years after its release date). See https://runmat.com/license.
