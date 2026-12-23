use super::*;

#[test]
fn categorical_mat_restore_preserves_undefined_and_rejects_out_of_range_code() {
    let restore = |number, class| {
        let mut fields = runmat_value::UnboundedStructValueBuilder::new();
        fields.insert("Codes", Value::Num(number));
        fields.insert("Categories", Value::CharArray(CharArray::new_row("sample")));
        fields.insert("Ordinal", Value::Bool(true));
        restore_categorical_mat(None, &fields.finish(), class)
    };
    let restored = restore(f64::NAN, CATEGORICAL_CLASS).unwrap();
    let Value::Object(object) = restored.value() else {
        panic!("restored categorical")
    };
    assert_eq!(categorical_categories(object).unwrap(), ["sample"]);
    assert_eq!(categorical_observation_labels(object).unwrap(), [None]);
    assert_eq!(object.property("Protected"), Some(&Value::Bool(true)));
    assert!(restore(2.0, CATEGORICAL_CLASS).is_err());
    let Err(error) = restore(f64::NAN, NOMINAL_CLASS) else {
        panic!("nominal must reject an ordinal dictionary");
    };
    assert!(error.message().contains("saved levels cannot be ordinal"));
}
