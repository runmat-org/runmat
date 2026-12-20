# runmat-gc-api

`runmat-gc-api` holds the small set of garbage-collector types that RunMat crates use without depending on the collector itself: the opaque `GcHandle`, the `GcRoot` trait and root statistics, the `Trace` and `Tracer` traits for values that contain handles, and safepoint polls. The parser, HIR and MIR passes, code generation and artifact decoding call `safepoint_poll()` inside long loops; `runmat-gc` installs the handler with `install_safepoint_handler` and sets the stop request when a collection needs other threads to stop. A poll costs one atomic load while no stop is requested.

`GcHandle` is deliberately neither `Send` nor `Sync` and cannot be dereferenced; the crate's compile-fail doctests check this.

This crate is part of the RunMat runtime; most users want the `runmat` CLI or the `runmat` npm package instead. Its API is not stable for outside use.

## Part of RunMat

RunMat runs MATLAB-syntax code on CPUs and GPUs. See `runmat-gc` for the collector that implements these interfaces.

- Product page: https://runmat.com
- Docs: https://runmat.com/docs/runtime/gc
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 (each release converts to Apache 2.0 three years after its release date). See https://runmat.com/license.
