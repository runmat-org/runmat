# runmat-execution-transport-native

`runmat-execution-transport-native` moves remote-execution traffic between a RunMat client, cluster drivers and worker nodes. It provides QUIC connections and an opaque WebSocket relay route, bounded framing, application-level frame encryption bound to the run, session and direction, replay protection and flow control, reconnect policy, heartbeats, lease fencing, route and session state, and resumable, verified transfer of opaque objects.

This crate is part of RunMat's execution layer; most users want the `runmat` CLI instead. `runmat-execution-runner-native` and `runmat-node-agent` use it for `--cluster` runs and execution nodes. Its API is not stable for outside use.

The crate does not schedule work, apply Server policy or handle MATLAB values.

## Part of RunMat

RunMat runs MATLAB-syntax code on CPUs, GPUs and clusters. RunMat, CompileCAD and RunPhysics share this execution layer, along with one runtime, matrix and GPU math substrate, and sign-in.

- Product page: https://runmat.com/runtime/parallel
- Docs: https://runmat.com/docs/runtime/execution/remote
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 (each release converts to Apache 2.0 three years after its release date). See https://runmat.com/license.
