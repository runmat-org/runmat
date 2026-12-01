//! Public FEA syntax entrypoint, shared with frontend-free FEA consumers.

pub use runmat_language::*;

#[cfg(test)]
mod tests {
    use std::any::TypeId;

    #[test]
    fn public_fea_entrypoints_share_the_canonical_syntax_types() {
        assert_eq!(
            TypeId::of::<super::FeaSyntaxModule>(),
            TypeId::of::<runmat_language::FeaSyntaxModule>()
        );
        assert_eq!(
            TypeId::of::<runmat_lexer::fea::FeaTokenStream>(),
            TypeId::of::<runmat_language::lexical::FeaTokenStream>()
        );
    }
}
