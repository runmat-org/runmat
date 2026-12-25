# runmat-mir

`runmat-mir` defines RunMat's mid-level intermediate representation (MIR) and the analyses that run on it. A `MirAssembly` holds one `MirBody` per function: a control-flow graph of basic blocks whose statements and terminators work on places, operands and rvalues. With the default `compiler` feature, `lowering::lower_assembly` builds MIR from a `runmat_hir::HirAssembly`, and `analysis::analyze_assembly` runs dataflow, type and shape inference, reachability, operation contracts, GPU fusion staging and `parfor`/`spmd` spawn-safety checks, returning facts and diagnostics. The bytecode compiler, the JIT and the static analyzer consume these results.

This crate is part of RunMat's compiler; most users want the [`runmat`](https://crates.io/crates/runmat) CLI instead. Its API is not stable for outside use: MIR shapes and analysis facts change between releases.

## Part of RunMat

RunMat compiles and runs MATLAB-syntax code on CPUs and GPUs.

- Product: https://runmat.com
- Docs: https://runmat.com/docs/runtime/compiler/mir
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 with the RunMat Free Use grant. Each version converts to the Apache License 2.0 three years after it is first published. See https://runmat.com/license.
