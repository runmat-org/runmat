use super::*;

#[test]
fn reserved_roles_are_case_insensitive_but_structure_fields_keep_spelling() {
    assert!(matches!(
        PointerMember::parse("vAlUe".into()),
        PointerMember::Value
    ));
    assert!(matches!(
        PointerMember::parse("dataTYPE".into()),
        PointerMember::DataType
    ));
    assert!(
        matches!(PointerMember::parse("Left".into()), PointerMember::Field(name) if name == "Left")
    );
    assert!(matches!(
        PointerMethod::parse("isNULL"),
        Some(PointerMethod::IsNull)
    ));
    assert!(PointerMethod::parse("unknown").is_none());
    let mut identity = super::super::pointer_view::pointer_type_identity(POINTER_TYPE_NAME.into());
    assert_eq!(
        declared_pointer_method(&identity, "setDataType"),
        Some(PointerMethod::SetDataType)
    );
    assert!(declared_pointer_method(&identity, "Value").is_none());
    identity.name = "lib.fixture_record".into();
    assert!(declared_pointer_method(&identity, "setdatatype").is_none());
    identity.name = POINTER_TYPE_NAME.into();
    identity.version += 1;
    assert!(declared_pointer_method(&identity, "setdatatype").is_none());
    identity.version = POINTER_TYPE_VERSION;
    identity.family = "another-adapter".into();
    assert!(declared_pointer_method(&identity, "setdatatype").is_none());
}
