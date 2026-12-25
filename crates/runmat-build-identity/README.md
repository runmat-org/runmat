# runmat-build-identity

`runmat-build-identity` lets a crate know exactly how it was built. Call `emit_configuration()` from the crate's build script; it hashes the compiler version (`rustc --version`), target, host, profile, optimization level, debug setting, encoded `RUSTFLAGS`, package name and version, and every enabled `CARGO_FEATURE_*` and `CARGO_CFG_*` value into a SHA-256 digest, and sets it as the `RUNMAT_BUILD_CONFIGURATION` environment variable for the crate's compilation. The digest does not depend on the order of the inputs. RunMat crates that cache build artifacts read the value with `env!("RUNMAT_BUILD_CONFIGURATION")` and combine it with their source and schema identities, so a cached artifact is reused only by a build with the same configuration.

This crate is part of RunMat's build tooling; most users want the `runmat` CLI or the `runmat` npm package instead. Its API is not stable for outside use.

## Usage

```toml
[build-dependencies]
runmat-build-identity = "0.7"
```

```rust,ignore
// build.rs
fn main() {
    runmat_build_identity::emit_configuration();
}
```

```rust,ignore
// src/lib.rs
pub const BUILD_CONFIGURATION: &str = env!("RUNMAT_BUILD_CONFIGURATION");
```

## Part of RunMat

RunMat runs MATLAB-syntax code on CPUs and GPUs.

- Product page: https://runmat.com
- Docs: https://runmat.com/docs/runtime/development/build-system
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 (each release converts to Apache 2.0 three years after its release date). See https://runmat.com/license.
