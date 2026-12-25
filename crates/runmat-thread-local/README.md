# runmat-thread-local

`runmat-thread-local` provides `runmat_thread_local!`, a drop-in for `std::thread_local!` that also builds for single-threaded WebAssembly. On native targets the macro expands to `thread_local!`. On `wasm32` it declares a static `WasmTlsCell` that initializes lazily and offers the same `with` and `try_with` methods. Building for `wasm32` with the `atomics` target feature is a compile error, because the wasm cell assumes one thread.

This crate is part of the RunMat runtime; most users want the `runmat` CLI or the `runmat` npm package instead. Its API is not stable for outside use.

## Usage

```rust
use std::cell::Cell;

runmat_thread_local::runmat_thread_local! {
    static COUNTER: Cell<u32> = const { Cell::new(0) };
}

COUNTER.with(|c| c.set(c.get() + 1));
assert_eq!(COUNTER.with(Cell::get), 1);
```

## Part of RunMat

RunMat runs MATLAB-syntax code natively and in the browser through its WebAssembly build.

- Product page: https://runmat.com
- Docs: https://runmat.com/docs/runtime/wasm
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 (each release converts to Apache 2.0 three years after its release date). See https://runmat.com/license.
