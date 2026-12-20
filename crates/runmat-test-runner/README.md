# runmat-test-runner

`runmat-test-runner` runs immutable RunMat test plans and reports their results. Its `Coordinator` owns scheduling, isolation selection, cancellation and timeout escalation, crash classification, event sequencing, retries and coverage collection, and fans results out to human, JSON, JUnit and TAP reporters. Hosts supply workers, clocks and storage through ports.

This crate is part of RunMat's test runner; most users want `runmat test` in the `runmat` CLI instead. Its API is not stable for outside use.

The crate contains no process, signal, filesystem, JavaScript Worker, DOM or IndexedDB implementation. `runmat-test-runner-native` supplies the native host adapters, and the browser host supplies Web Worker adapters.

## Part of RunMat

RunMat runs MATLAB-syntax code on CPUs and GPUs and runs MATLAB-style tests locally, in CI, in the browser and on clusters.

- Product page: https://runmat.com/runtime/ci
- Docs: https://runmat.com/docs/runtime/getting-started/cli#test-projects
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 (each release converts to Apache 2.0 three years after its release date). See https://runmat.com/license.
