use super::*;
use runmat_value::{CharArray, StringArray};

#[test]
fn decodes_each_scalar_text_representation_without_applying_name_policy() {
    assert_eq!(decode(&Value::from("field")).unwrap(), "field");
    assert_eq!(
        decode(&Value::CharArray(CharArray::new_row("field"))).unwrap(),
        "field"
    );
    let string = StringArray::new(vec!["field".into()], vec![1, 1]).unwrap();
    assert_eq!(decode(&Value::StringArray(string)).unwrap(), "field");
    assert_eq!(decode(&Value::from("")).unwrap(), "");
}

#[test]
fn rejects_collection_and_nontext_representations() {
    let strings = StringArray::new(vec!["a".into(), "b".into()], vec![1, 2]).unwrap();
    assert_eq!(
        decode(&Value::StringArray(strings)),
        Err(ExpectedScalarFieldName::Type)
    );
    assert_eq!(decode(&Value::Num(1.0)), Err(ExpectedScalarFieldName::Type));
}
