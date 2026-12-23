# runmat-value

`runmat-value` defines `Value`, the single live value type every RunMat executor works with, and its storage: numeric scalars and typed integers, dense, sparse, complex, logical, character, string and symbolic arrays, cells, structs, objects, function handles and closures, exceptions, and GPU tensor handles. It also implements value display and the traversal the garbage collector uses to find references.

This crate is part of RunMat's runtime; most users want the [`runmat`](https://crates.io/crates/runmat) CLI or [`runmat-core`](https://crates.io/crates/runmat-core) instead. Its API is not stable for outside use, and the in-memory representation is not an ABI.

## Design

The crate is organized by value domain:

- `numeric/` owns exact scalar, dtype, integer, storage, and typed-view contracts;
- `array/` owns dense, sparse, complex, logical, character, string, and symbolic arrays;
- `aggregate/`, `object/`, and `callable/` own recursive live payloads;
- `symbolic/` owns intrinsic symbolic expression representation;
- `value.rs`, `exception.rs`, and `trace.rs` compose the live sum type, error payload, and GC traversal;
- `display.rs` formats values for the console.

Public APIs expose typed storage and explicit materialization boundaries; private representation is not an ABI. The crate depends only on lightweight handle and API crates, never on builtin catalogs, static analysis, HIR/MIR/VM, session state, runtime services, provider implementations, or host facilities. `Display` for `Value` stays in this crate because Rust's orphan rules require the implementation beside the type.

## Part of RunMat

RunMat compiles and runs MATLAB-syntax code on CPUs and GPUs.

- Product: https://runmat.com
- Docs: https://runmat.com/docs/runtime/values
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 with the RunMat Free Use grant. Each version converts to the Apache License 2.0 three years after it is first published. See https://runmat.com/license.
