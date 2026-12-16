use super::*;
use runmat_types::standard;

#[test]
fn parser_preserves_custom_identity_and_public_category_aliases() {
    assert_eq!(
        IsaTypeDesignator::parse(" NUMERIC "),
        Some(IsaTypeDesignator::Numeric)
    );
    assert!(IsaTypeDesignator::parse(" listener ")
        .is_some_and(|type_name| type_name.concrete_is(standard::EVENT_LISTENER)));
    assert_eq!(
        IsaTypeDesignator::parse("Pkg.Widget").and_then(|type_name| type_name.concrete().cloned()),
        ClassIdentity::new("Pkg.Widget").ok()
    );
    assert!(IsaTypeDesignator::parse(" ").is_none());
    assert!(IsaTypeDesignator::parse("Pkg..Widget").is_none());
}
