# runmat-process-host

`runmat-process-host` starts, supervises and cleans up the child processes that RunMat uses for workers, test isolation and helper hosts. It owns command and environment policy, child process-tree lifecycle, bounded stderr capture, bounded length-prefixed frames, stdio and local endpoint descriptors, handshake constraints, hidden host-mode recognition and portable shared-memory descriptors. It also hands a URL to the platform's default handler (LaunchServices on macOS, the shell association on Windows, the XDG desktop portal on Linux).

This crate is part of RunMat's execution layer; most users want the `runmat` CLI instead. Its API serves other RunMat crates and is not stable for outside use.

The crate has no MATLAB, testing, scheduling, package, job or Server semantics. Local process hosting has no TCP endpoint; network transports live in `runmat-execution-transport-native` and require their own authentication.

## Features

- `desktop-portal`: adds the Linux XDG desktop-portal OpenURI client over D-Bus (`zbus`), used by the `runmat` CLI to open URLs.
- `private-session-bus-fixture`: adds a checked connection to an explicitly selected Linux session bus, for tests.

## Part of RunMat

RunMat runs MATLAB-syntax code on CPUs, GPUs and clusters.

- Product page: https://runmat.com/runtime/parallel
- Docs: https://runmat.com/docs/runtime/execution
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 (each release converts to Apache 2.0 three years after its release date). See https://runmat.com/license.
