use super::*;
use arrow_array::Int8Array;

#[test]
fn external_ordered_categories_require_a_consistent_dictionary() {
    let dictionary = |labels: &[&str], key| {
        DictionaryArray::<Int8Type>::try_new(
            Int8Array::from(vec![key]),
            Arc::new(ArrowStrings::from_iter_values(labels.iter().copied())),
        )
        .unwrap()
    };
    let first = dictionary(&["early", "late"], Some(0));
    let field = Field::new("stage", first.data_type().clone(), true).with_dict_is_ordered(true);
    let mut column = CategoryColumn::new(&field).unwrap();
    column.append(&first, &DataType::Int8).unwrap();
    column
        .append(&dictionary(&["late"], Some(0)), &DataType::Int8)
        .unwrap();
    column
        .append(&dictionary(&[], None), &DataType::Int8)
        .unwrap();
    assert!(column
        .append(&dictionary(&["late", "early"], Some(0)), &DataType::Int8)
        .is_err());
    let decoded = column.finish(None).unwrap();
    let Value::Object(decoded) = decoded else {
        panic!("expected categorical");
    };
    let decoded = categorical_label_view(&decoded).unwrap();
    assert!(decoded.is_ordinal());
    assert_eq!(
        [0, 1, 2].map(|row| decoded.observation_label_at(row).unwrap()),
        [Some("early"), Some("late"), None],
    );
}
