use super::*;
use runmat_value::{CellArray, CharArray, StringArray};

#[test]
fn controls_reject_character_pages_but_keep_scalar_padding_semantics() {
    let page = Value::CharArray(
        CharArray::from_unicode_scalars_with_shape(vec!['a', 'b'], vec![1, 1, 2]).expect("page"),
    );
    assert!(scalar_text(&page, "setpref", "group").is_err());
    assert!(preference_names(&page, "setpref").is_err());
    let cell = Value::Cell(CellArray::new(vec![page], 1, 1).expect("cell"));
    assert!(preference_names(&cell, "setpref").is_err());

    let trailing_singletons = Value::CharArray(
        CharArray::from_unicode_scalars_with_shape(vec!['a', 'b', ' '], vec![1, 3, 1])
            .expect("row"),
    );
    assert_eq!(
        scalar_text(&trailing_singletons, "setpref", "group").unwrap(),
        "ab"
    );
}

#[test]
fn singleton_string_array_is_scalar_and_multiple_strings_keep_shape() {
    let scalar =
        Value::StringArray(StringArray::new(vec!["one".into()], vec![1, 1, 1]).expect("scalar"));
    assert!(matches!(
        preference_names(&scalar, "getpref").unwrap(),
        PreferenceNames::Scalar(name) if name == "one"
    ));
    let multiple = Value::StringArray(
        StringArray::new(vec!["a".into(), "b".into()], vec![1, 1, 2]).expect("pages"),
    );
    assert!(matches!(
        preference_names(&multiple, "getpref").unwrap(),
        PreferenceNames::Array { shape, .. } if shape == [1, 1, 2]
    ));
}
