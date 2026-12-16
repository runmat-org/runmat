# runmat-telemetry

`runmat-telemetry` defines the shape of RunMat's product telemetry events: the `runtime.run.started` and `runtime.run.finished` event names, the `RuntimeTelemetryEnvelope` that carries session, platform, release and run-kind fields, and the start and finish payloads. A finish payload can report duration, success, JIT and acceleration use, failure stage and code, execution counters, and a GPU provider snapshot with dispatch counts, transfer bytes and fusion cache hits. `serialize_envelope` renders an envelope as JSON. The `runmat` CLI, `runmat-core` and the WebAssembly build use these types.

This crate defines types only; it does not send anything. Product telemetry is separate from the user-owned OpenTelemetry export in `runmat-logging`, and changing one setting never changes the other.

This crate is part of the RunMat runtime; most users want the `runmat` CLI or the `runmat` npm package instead. Its API is not stable for outside use.

## Part of RunMat

RunMat runs MATLAB-syntax code on CPUs and GPUs.

- Product page: https://runmat.com
- Docs: https://runmat.com/docs/runtime/development/telemetry
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 (each release converts to Apache 2.0 three years after its release date). See https://runmat.com/license.
