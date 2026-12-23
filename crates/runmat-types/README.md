# runmat-types

`runmat-types` holds the vocabulary that RunMat's compiler, runtime, language server, native products and WebAssembly build share: stable identities, function and class declarations, static value facts, operation contracts, schema versions, and physical units and quantities. It depends only on `serde`, `serde_json` and `thiserror` (and `schemars` with the `tool-schema` feature), so any RunMat crate can use it without pulling in the runtime.

This crate is part of RunMat's runtime; most users want the [`runmat`](https://crates.io/crates/runmat) CLI or [`runmat-core`](https://crates.io/crates/runmat-core) instead. Its API is not stable for outside use.

## Example

The `physical` module parses unit expressions and converts values through canonical SI units:

```rust
use runmat_types::physical::parse_unit_expression;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mm = parse_unit_expression("mm").map_err(|e| e.to_string())?;
    let inch = parse_unit_expression("in").map_err(|e| e.to_string())?;
    assert_eq!(mm.dimension(), inch.dimension());

    let inches = inch.from_canonical(mm.to_canonical(254.0)?)?;
    println!("{inches}"); // 10, within floating-point rounding
    Ok(())
}
```

## Design

`runmat-types` never owns or imports live runtime values, executable builtin bindings, compiler control-flow state, provider implementations, session registries, filesystem/network/process facilities, or host services. HIR, MIR, runtime adapters, LSP, native products, and WASM consume the same serializable contracts from this crate.

Modules are organized by domain rather than collected into a single authority file. Public facades compose focused identity, declaration, fact, contract, rule, symbolic, source, version, codec and physical-unit modules.

Function argument sizes, defaults, and validator declarations are part of the dependency-neutral declaration vocabulary. HIR attaches them to semantic bindings, bytecode attaches them to VM slots, and Native IR attaches them to native locals; none of those layers defines a second validator enum or default-value representation.

## Part of RunMat

RunMat compiles and runs MATLAB-syntax code on CPUs and GPUs. The same types describe units and materials in CompileCAD models and simulation studies.

- Product: https://runmat.com
- Docs: https://runmat.com/docs/runtime/values
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 with the RunMat Free Use grant. Each version converts to the Apache License 2.0 three years after it is first published. See https://runmat.com/license.
