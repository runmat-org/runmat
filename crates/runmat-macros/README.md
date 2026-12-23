# runmat-macros

`runmat-macros` provides the procedural macros that RunMat's runtime uses to declare built-in functions and constants. `#[runtime_builtin(...)]` registers a Rust function as a builtin in the `runmat-builtins` inventory, with its name, descriptor, extensions and execution requirements. `#[runtime_constant]` and `register_constant!` register named constants, and `#[register_gpu_spec]` and `#[register_fusion_spec]` attach GPU and kernel-fusion specifications to a builtin.

This crate is part of RunMat's runtime; most users want the [`runmat`](https://crates.io/crates/runmat) CLI instead. The macros are written for builtins inside the RunMat repository, and their attribute syntax is not stable for outside use.

## Part of RunMat

RunMat runs MATLAB-syntax code on CPUs and GPUs.

- Product: https://runmat.com
- Docs: https://runmat.com/docs/runtime/builtins/authoring
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 with the RunMat Free Use grant. Each version converts to the Apache License 2.0 three years after it is first published. See https://runmat.com/license.
