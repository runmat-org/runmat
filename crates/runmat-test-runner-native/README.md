# runmat-test-runner-native

`runmat-test-runner-native` runs RunMat tests in native operating-system processes for `runmat test`. It supplies the native host adapters for `runmat-test-runner`: process creation and cleanup, bounded pipe transport, filesystem report and artifact storage, native clocks and cancellation, telemetry forwarding, and a receiver that runs tests inside compiled native executables.

This crate is part of RunMat's test runner; most users want `runmat test` in the `runmat` CLI instead. Its API is not stable for outside use.

Test selection, lifecycle, retries, result semantics, report formatting and exit policy stay in the portable and product-layer crates.

## The `native_paired` example

`native_paired` is a host integration witness for compiled tests. From one frozen source it discovers three test procedures (a passing check, an assertion failure and a language error), compiles the application and test executables, runs the application, then runs each test through the framed target-test receiver and checks the outcome:

```sh
cargo run -p runmat-test-runner-native --example native_paired -- \
  /absolute/pack.json /absolute/components /absolute/host-admission.json \
  /absolute/existing-empty-output-directory
```

Supply a matching target-built runtime pack, its complete selected components, and an independently issued host admission that includes the qualified toolchain and sysroot trees and dependency locators. The example does not generate qualification or copy permissions from the pack. A missing or stale input is an error, and existing outputs are never overwritten. The example also has `--issue-installation`, `--reopen` and `--validate-receipt` modes; run it without arguments to print their usage.

The witness checks one local host. It does not qualify deterministic services, and Linux and Windows execution need their own matching qualification.

## Part of RunMat

RunMat runs MATLAB-syntax code on CPUs and GPUs and runs MATLAB-style tests locally, in CI, in the browser and on clusters.

- Product page: https://runmat.com/runtime/ci
- Docs: https://runmat.com/docs/runtime/getting-started/cli#test-projects
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 (each release converts to Apache 2.0 three years after its release date). See https://runmat.com/license.
