# runmat-test-runner-execution

`runmat-test-runner-execution` connects RunMat's test coordinator to its portable execution scheduler, so test attempts run on the same pools, workers and clusters as other RunMat work. `ExecutionWorkerBackend` maps one exact test attempt onto the scheduler without either side taking on the other's semantics.

This crate is part of RunMat's test runner; most users want `runmat test` in the `runmat` CLI instead. Its API is not stable for outside use.

`runmat-test` and `runmat-test-runner` remain responsible for discovery, fixture lifecycle, retries, cancellation policy, events, results, artifacts, reporters and coverage. `runmat-execution-runner` remains responsible for execution scopes, pools, resource admission, attempts, worker fencing and result commit.

The same adapter wraps native process and session backends and browser Web Worker backends. `TestAttemptWorkload` is the encrypted remote payload: it binds the complete immutable plan and frozen source snapshot to the exact `ProgramRevision`, selected `TestId` and attempt number. Remote results return the canonical `WorkerExecution`, so ordering, reporting, artifacts and coverage match local execution, for example under `runmat test --cluster`.

## Part of RunMat

RunMat runs MATLAB-syntax code on CPUs and GPUs and runs MATLAB-style tests locally, in CI, in the browser and on clusters.

- Product page: https://runmat.com/runtime/ci
- Docs: https://runmat.com/docs/runtime/getting-started/cli#test-projects
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 (each release converts to Apache 2.0 three years after its release date). See https://runmat.com/license.
