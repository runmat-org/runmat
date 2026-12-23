# runmat-test

`runmat-test` defines what a RunMat test run is, independent of where it runs. It provides stable test identities, discovery descriptors, immutable plans, fixture lifecycle and teardown semantics, qualification records, deterministic events and replay, canonical results and attempts, coverage records, bounded execution-context commands, executor ports and the versioned worker protocol. `runmat test`, `runtests`, Desktop and browser workers all build on these types.

This crate is part of RunMat's test runner; most users want `runmat test` in the `runmat` CLI instead. Its API is not stable for outside use.

The crate has no dependency on RunMat Core, the VM, runtime builtins, the CLI, operating-system process APIs, filesystems, browser APIs, JavaScript, Desktop or RunMat Server. Host executors and coordinators implement its ports.

## Part of RunMat

RunMat runs MATLAB-syntax code on CPUs and GPUs and runs MATLAB-style tests locally, in CI, in the browser and on clusters.

- Product page: https://runmat.com/runtime/ci
- Docs: https://runmat.com/docs/runtime/getting-started/cli#test-projects
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 (each release converts to Apache 2.0 three years after its release date). See https://runmat.com/license.
