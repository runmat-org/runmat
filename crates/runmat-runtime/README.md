# runmat-runtime

`runmat-runtime` implements RunMat's built-in functions and the language semantics that every executor shares. The `builtins` module covers arrays, math and linear algebra, statistics, strings, cells, structs, tables, dates and durations, file and network I/O, images, signal processing, control, finance, deep learning, plotting, parallel computing, geometry, meshing and FEA. The crate also owns indexing, call dispatch, argument validation, objects and classes, workspaces, warnings and errors, so the bytecode VM, the JIT's native code and the browser build behave the same way.

Optional features link platform BLAS/LAPACK (`blas-lapack`: Accelerate on macOS, OpenBLAS elsewhere), plotting (`plot-core`, `gui`, `plot-web`) and OpenCascade CAD import (`occt-native`, `occt-wasm-host`).

This crate is part of RunMat's runtime; most users want the [`runmat`](https://crates.io/crates/runmat) CLI or the [`runmat` npm package](https://www.npmjs.com/package/runmat) instead. Its API is not stable for outside use.

## Part of RunMat

RunMat runs MATLAB-syntax code on CPUs and GPUs. The same runtime runs the MATLAB-syntax functions that CompileCAD models and simulation studies call.

- Product: https://runmat.com/math
- Docs: https://runmat.com/docs/reference/builtins
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 with the RunMat Free Use grant. Each version converts to the Apache License 2.0 three years after it is first published. See https://runmat.com/license.

Third-party license notices for bundled components are in the crate's `licenses/` folder.
