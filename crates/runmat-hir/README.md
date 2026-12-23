# runmat-hir

`runmat-hir` lowers a parsed RunMat program into the high-level intermediate representation (HIR). `lower` takes a `runmat_parser::Program` and a `LoweringContext` and returns a `HirAssembly`: tables of modules, functions, classes, semantic bindings and entrypoints, with names resolved to bindings, builtins, class members or run-time lookups. Lowering failures come back as `HirError`; the crate also defines `HirDiagnostic`, the source-located diagnostic that later analysis passes report.

This crate is part of RunMat's compiler; most users want the [`runmat`](https://crates.io/crates/runmat) CLI instead. Its API is not stable for outside use: HIR node and table shapes change between releases.

## Example

```rust
use runmat_hir::{lower, LoweringContext};
use runmat_parser::parse;

let ast = parse("x = 1; y = x + 2;").unwrap();
let result = lower(&ast, &LoweringContext::empty()).unwrap();
for binding in &result.assembly.bindings {
    println!("{}", binding.name.0);
}
```

## Part of RunMat

RunMat compiles and runs MATLAB-syntax code on CPUs and GPUs.

- Product: https://runmat.com
- Docs: https://runmat.com/docs/runtime/compiler/hir
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 with the RunMat Free Use grant. Each version converts to the Apache License 2.0 three years after it is first published. See https://runmat.com/license.
