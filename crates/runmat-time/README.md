# runmat-time

`runmat-time` gives RunMat crates one clock API that builds for native targets and for browser WebAssembly. On `wasm32-unknown-unknown` it reads the wall clock from `Date.now()` and re-exports `instant::Instant`; on every other target it uses the standard library. It also provides `IanaTimeZone`, an exact time-zone identity resolved from an IANA database compiled into the crate at build time, so resolving a name does not open a file or consult the host.

This crate is part of the RunMat runtime; most users want the `runmat` CLI or the `runmat` npm package instead. Its API is not stable for outside use.

## Usage

```rust
use runmat_time::{unix_timestamp_ms, Instant, IanaTimeZone};

let started = Instant::now();
println!("ms since epoch: {}", unix_timestamp_ms());

let zone = IanaTimeZone::find("America/New_York").expect("bundled zone");
assert_eq!(zone.name(), "America/New_York");
println!("took {:?}", started.elapsed());
```

Other helpers: `system_time_now`, `duration_since_epoch`, `unix_timestamp_us`, `unix_timestamp_ns`, `duration_ns_saturating`, `IanaTimeZone::rules` (a `jiff` time zone) and `IanaTimeZone::browser_default`.

## Part of RunMat

RunMat runs MATLAB-syntax code natively and in the browser through its WebAssembly build.

- Product page: https://runmat.com
- Docs: https://runmat.com/docs/runtime/wasm
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 (each release converts to Apache 2.0 three years after its release date). See https://runmat.com/license.
