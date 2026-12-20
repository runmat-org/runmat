use super::*;

#[test]
fn ownership_wrapper_retains_original_segments_without_allocating_an_arc_for_owned_calls() {
    let owned = CallableIdentity::DynamicName(SymbolName("plain".into()));
    let CallableIdentity::DynamicName(name) = &owned else {
        unreachable!()
    };
    let original_name = name.0.as_ptr();
    let owned: CallableIdentityOwner = owned.into();
    let CallableIdentityOwner::Owned(CallableIdentity::DynamicName(name)) = &owned else {
        panic!("owned call allocated a retained identity")
    };
    assert_eq!(name.0.as_ptr(), original_name);

    let original = std::sync::Arc::new(external_qualified_identity("pkg.Point", "origin"));
    let CallableIdentity::ExternalName(name) = original.as_ref() else {
        unreachable!()
    };
    let segments = name.0.as_ptr();
    let owner = CallableIdentityOwner::from(std::sync::Arc::clone(&original));
    let retained = owner.clone();
    let CallableIdentityOwner::Retained(retained) = retained else {
        panic!("retained source was copied")
    };
    assert!(std::sync::Arc::ptr_eq(&original, &retained));
    let CallableIdentity::ExternalName(name) = owner.as_identity() else {
        unreachable!()
    };
    assert_eq!(name.0.as_ptr(), segments);
    assert_eq!(std::sync::Arc::strong_count(&original), 3);
    drop(retained);
    drop(owner);
    assert_eq!(std::sync::Arc::strong_count(&original), 1);
}

#[test]
fn qualified_identity_preserves_valid_segments() {
    let CallableIdentity::ExternalName(QualifiedName(segments)) =
        external_qualified_identity("pkg.Point", "origin")
    else {
        panic!("expected external name");
    };
    assert_eq!(
        segments,
        vec![
            SymbolName("pkg".into()),
            SymbolName("Point".into()),
            SymbolName("origin".into())
        ]
    );
}

#[test]
fn malformed_base_remains_one_lossless_segment() {
    let CallableIdentity::ExternalName(QualifiedName(segments)) =
        external_qualified_identity("pkg..Point", "origin")
    else {
        panic!("expected external name");
    };
    assert_eq!(
        segments,
        vec![SymbolName("pkg..Point".into()), SymbolName("origin".into())]
    );
}
