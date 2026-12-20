# runmat-language

`runmat-language` parses, formats and edits files in Engineering Model Language (EML): parts (`.part`), assemblies (`.assembly`), drawings (`.drawing`), circuits (`.circuit`, `.circuit.layout`), shared modules (`.module`) and simulation studies (`.fea`). It provides the lexer, a lossless syntax tree that keeps comments and spacing, syntax diagnostics, the canonical formatter, a document engine and structured edits, and the shared meaning layer for imports, bindings and module graphs. It also ships the TextMate grammars that the docs, the website and the language server use to color these files. The CAD, circuit and `.fea` compilers build on this crate; it depends on none of them.

This crate is part of RunMat's language layer; most users want `runmat check` and `runmat fmt` in the [`runmat`](https://crates.io/crates/runmat) CLI instead. Its API is not stable for outside use: syntax node kinds and diagnostics change as the language grows.

## Example

```rust
use runmat_language::{format_source, parse_source, Dialect, FeaFormatOptions};

let text = "part standoff {\nsketch s on origin.xy {\nc = circle(center = [0 mm, 0 mm], radius = 3 mm)\n}\n}\n";
let dialect = Dialect::for_path("standoff.part").expect("a known file kind");

let syntax = parse_source(dialect, text);
for diagnostic in &syntax.diagnostics {
    println!("{}", diagnostic.message);
}

let formatted = format_source(dialect, text, FeaFormatOptions::default());
print!("{}", formatted.source);
```

## Part of RunMat

EML is the text format behind CompileCAD parts, assemblies, drawings and circuits, and RunPhysics simulation studies. All three products share one runtime, GPU math, parallel execution and sign-in.

- Product: https://runmat.com, with [CompileCAD](https://compilecad.com) for CAD and circuit design and [RunPhysics](https://runphysics.com) for simulation
- Docs: https://runmat.com/docs/eml
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 with the RunMat Free Use grant. Each version converts to the Apache License 2.0 three years after it is first published. See https://runmat.com/license.
