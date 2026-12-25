# runmat-extension-abi

`runmat-extension-abi` defines the versioned C ABI between RunMat and native extensions: libraries written in C, C++ or Rust that RunMat loads and calls. An extension exports `runmat_extension_query_v1`, which receives the host's ABI version and fills a vtable. The crate has no dependencies, so an extension written in Rust can depend on it without pulling in the RunMat runtime. The current ABI version is 1.1.

This crate is part of RunMat's interop layer. Extension authors use it directly; RunMat users who only call existing extensions do not need it. ABI 1.x keeps its layout stable within the major version, while the Rust helper API around it may still change between RunMat releases.

The crate contains opaque handles, value views, capability negotiation, invocation records, and host/extension vtables. The checked-in header at `include/runmat_extension.h` is the C-facing form of the same contract.

The crate deliberately has no dependency on `runmat-value`, the VM, JIT/AOT internals, runtime services, or adapter implementations. MEX, native FFI, Java, and future language adapters compose this ABI through the runtime-owned foreign subsystem rather than exposing Rust layouts.

ABI 1.1 adds explicit buffer leases. `borrow_buffer_lease` returns a read-only view plus a generation-fenced handle; the data and shape pointers remain valid until the matching `release_buffer` succeeds, independently of the source value handle. The original 1.0 `borrow_buffer` slot is retained in place for layout compatibility and hosts may leave it unset. New zero-copy consumers should require ABI 1.1 and the `BUFFER_LEASES` capability.

Value inspection, retain/release, and lease creation run on the originating runtime thread. A host returns `RUNMAT_STATUS_AFFINITY_VIOLATION` instead of exposing thread-affine runtime or garbage-collected state to an extension worker. Once created, a read-only lease contains an independent storage owner; RunMat's native host permits `release_buffer` from a worker thread. Extensions must stop their callbacks and worker access before host shutdown.

## Capability negotiation

A host and an extension agree on a version and on capabilities before any call. The host's version must have the same major version and at least the extension's minor version, and the host must offer every capability the extension requires; the negotiated set is what both sides support.

```rust
use runmat_extension_abi::{
    negotiate_extension, RunMatAbiVersion, RunMatExtensionCapabilities as Caps,
    RUNMAT_EXTENSION_ABI_VERSION,
};

let negotiated = negotiate_extension(
    RUNMAT_EXTENSION_ABI_VERSION,                          // host version
    Caps::INVOKE | Caps::READ_VALUE | Caps::BUFFER_LEASES, // host offers
    RunMatAbiVersion { major: 1, minor: 1 },               // extension built against
    Caps::BUFFER_LEASES,                                   // extension requires
    Caps::INVOKE | Caps::BUFFER_LEASES,                    // extension provides
)
.expect("compatible host");
assert!(negotiated.capabilities.contains(Caps::BUFFER_LEASES));
```

C and C++ extensions include `include/runmat_extension.h`; `RUNMAT_EXTENSION_HEADER` and `generated_header()` return the same text from Rust.

## Part of RunMat

RunMat runs MATLAB-syntax code on CPUs and GPUs and calls into Python, Java, C, C++, Fortran and MEX code. MEX, native FFI and Java support build on this ABI.

- Product page: https://runmat.com/runtime/interop
- Docs: https://runmat.com/docs/runtime/development/extensions
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 (each release converts to Apache 2.0 three years after its release date). See https://runmat.com/license.
