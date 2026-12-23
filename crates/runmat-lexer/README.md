# runmat-lexer

`runmat-lexer` turns MATLAB-syntax source text into tokens. It handles keywords, identifiers, numeric and typed integer literals, character and string literals, the transpose/quote ambiguity, comments and line continuations, command syntax, namespaces and `classdef` tokens. It is built on [logos](https://crates.io/crates/logos). The `fea` module re-exports the `.fea` token stream from `runmat-language`.

This crate is part of RunMat's compiler front end; most users want the [`runmat`](https://crates.io/crates/runmat) CLI instead. Its API is not stable for outside use: token variants change as the language grows.

## Example

```rust
use runmat_lexer::{tokenize, tokenize_detailed, Token};

let tokens = tokenize("foo bar123 42 3.14");
assert_eq!(tokens, vec![Token::Ident, Token::Ident, Token::Integer, Token::Float]);

// Byte offsets and source text for each token
for t in tokenize_detailed("x = 'hi';") {
    println!("{:?} {:?} {}..{}", t.token, t.lexeme, t.start, t.end);
}
```

## Part of RunMat

RunMat compiles and runs MATLAB-syntax code on CPUs and GPUs.

- Product: https://runmat.com
- Docs: https://runmat.com/docs/runtime/compiler/lexer-and-parser
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 with the RunMat Free Use grant. Each version converts to the Apache License 2.0 three years after it is first published. See https://runmat.com/license.
