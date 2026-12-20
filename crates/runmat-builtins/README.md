# runmat-builtins

`runmat-builtins` is the catalog of RunMat's built-in functions. For each builtin family it declares the identity, call signatures, errors, type and shape inference rules, CPU/GPU placement, documentation, examples and verification evidence, and it provides lookups such as `builtin_function_by_name` and `builtin_descriptor_by_name`. The parser, compiler, language server, package tools and browser build read builtin contracts from this crate without linking the runtime or its native backends; the implementations live in `runmat-runtime` and register against this catalog. The `export_builtin_documentation` binary and the `documentation_export` module produce the function reference.

This crate is part of RunMat's runtime; most users want the [`runmat`](https://crates.io/crates/runmat) CLI instead. Its API is not stable for outside use.

## Part of RunMat

RunMat runs MATLAB-syntax code with a large library of math, data, plotting and engineering functions on CPUs and GPUs.

- Product: https://runmat.com/math
- Docs: https://runmat.com/docs/reference/builtins
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 with the RunMat Free Use grant. Each version converts to the Apache License 2.0 three years after it is first published. See https://runmat.com/license.
