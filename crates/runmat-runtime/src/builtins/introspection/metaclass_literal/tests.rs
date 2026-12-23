use super::*;

#[test]
fn unknown_class_is_an_empty_meta_class_array() {
    let value = futures::executor::block_on(metaclass_literal_builtin(
        "NoSuchClassForMetaclassLiteral".into(),
    ))
    .expect("empty meta.class");
    let Value::ObjectArray(array) = value else {
        panic!("expected an empty meta.class array, got {value:?}");
    };
    assert_eq!(array.class_name().display_name(), "meta.class");
    assert_eq!(array.shape(), &[0, 0]);
}

#[test]
fn fundamental_class_is_a_class_reference() {
    for name in ["double", "handle", "cell"] {
        let value = futures::executor::block_on(metaclass_literal_builtin(name.into()))
            .expect("meta.class");
        assert!(matches!(value, Value::ClassRef(_)), "{name}: {value:?}");
    }
}
