# runmat-parser

`runmat-parser` parses MATLAB-syntax source into an abstract syntax tree (`Program`, `Stmt`, `Expr`). It covers scripts with sections, functions with `arguments` blocks, `classdef` files, command syntax, cell and struct indexing, `parfor` and `spmd`, and imports. `ParserOptions` selects a language mode (`CompatMode::Matlab`, `RunMat` or `Strict`). The crate also parses the text forms of `dbstop` and `buildtool` commands, and its `fea` module re-exports the `.fea` syntax from `runmat-language`.

This crate is part of RunMat's compiler front end; most users want the [`runmat`](https://crates.io/crates/runmat) CLI instead. Its API is not stable for outside use: AST node shapes change as the language grows.

## Example

```rust
use runmat_parser::{parse, parse_with_options, CompatMode, ParserOptions, Stmt, SyntaxError};

fn main() -> Result<(), SyntaxError> {
    let program = parse("x = 1; plot 1 2 3")?;
    assert_eq!(program.body.len(), 2);
    assert!(matches!(&program.body[0], Stmt::Assign(name, ..) if name == "x"));

    let options = ParserOptions::new(CompatMode::Strict);
    let _strict = parse_with_options("y = x'", options)?;
    Ok(())
}
```

## Part of RunMat

RunMat compiles and runs MATLAB-syntax code on CPUs and GPUs.

- Product: https://runmat.com
- Docs: https://runmat.com/docs/runtime/compiler/lexer-and-parser
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 with the RunMat Free Use grant. Each version converts to the Apache License 2.0 three years after it is first published. See https://runmat.com/license.
