use super::*;
use runmat_value::IntegerStorage;

fn integer_storages(values: &[u64]) -> Vec<IntegerStorage> {
    vec![
        IntegerStorage::I8(values.iter().map(|&value| value as i8).collect()),
        IntegerStorage::I16(values.iter().map(|&value| value as i16).collect()),
        IntegerStorage::I32(values.iter().map(|&value| value as i32).collect()),
        IntegerStorage::I64(values.iter().map(|&value| value as i64).collect()),
        IntegerStorage::U8(values.iter().map(|&value| value as u8).collect()),
        IntegerStorage::U16(values.iter().map(|&value| value as u16).collect()),
        IntegerStorage::U32(values.iter().map(|&value| value as u32).collect()),
        IntegerStorage::U64(values.to_vec()),
    ]
}

#[test]
fn categorical_metadata_preserves_every_integer_class() {
    for storage in integer_storages(&[2]) {
        let values = Tensor::new_integer(storage.clone(), vec![1, 1]).unwrap();
        assert_eq!(
            categorical_labels(&Value::Tensor(values)).unwrap(),
            vec!["2"]
        );

        let codes = Tensor::new_integer(storage, vec![1, 1]).unwrap();
        let mut object =
            runmat_value::UnboundedObjectBuilder::with_property_capacity(CATEGORICAL_CLASS, 2);
        object.insert("Codes".to_string(), Value::Tensor(codes));
        object.insert(
            "Categories".to_string(),
            Value::StringArray(
                StringArray::new(vec!["one".into(), "two".into()], vec![1, 2]).unwrap(),
            ),
        );
        let object = object.finish();
        assert_eq!(categorical_object_labels(&object).unwrap(), vec!["two"]);
        assert!(matches!(
            categorical_compare(
                &Value::Object(object),
                &Value::String("two".to_string().into()),
                CategoricalComparison::Eq,
            )
            .unwrap()
            .unwrap(),
            Value::Bool(true)
        ));
    }
}

#[test]
fn categorical_metadata_reads_native_single_values_and_codes() {
    let values = Tensor::from_f32(vec![1.25, f32::NAN], vec![1, 2]).unwrap();
    assert_eq!(
        categorical_labels(&Value::Tensor(values)).unwrap(),
        vec!["1.25".into(), runmat_value::StringElement::Missing]
    );

    let codes = Tensor::from_f32(vec![2.0, f32::NAN, 1.5], vec![1, 3]).unwrap();
    let mut object =
        runmat_value::UnboundedObjectBuilder::with_property_capacity(CATEGORICAL_CLASS, 2);
    object.insert("Codes".to_string(), Value::Tensor(codes));
    object.insert(
        "Categories".to_string(),
        Value::StringArray(StringArray::new(vec!["one".into(), "two".into()], vec![1, 2]).unwrap()),
    );
    let object = object.finish();
    assert_eq!(
        categorical_object_labels(&object).unwrap(),
        vec!["two", "", ""]
    );
}
#[test]
fn empty_cell_geometry_and_categorical_copy_preserve_codes_and_metadata() {
    use crate::call::FunctionArgumentView;
    let Value::Object(empty) =
        categorical_from_args(FunctionArgumentView::from_slice(&[])).unwrap()
    else {
        panic!("categorical")
    };
    let Value::Tensor(codes) = &empty.properties()["Codes"] else {
        panic!("codes")
    };
    assert_eq!(codes.shape(), &[0, 0]);
    let source = Value::Cell(
        CellArray::new_with_shape(
            ["a", "b", "c", "d", "e", "f", "g", "h"]
                .into_iter()
                .map(Value::from)
                .collect(),
            vec![2, 2, 2],
        )
        .unwrap(),
    );
    let names = Value::StringArray(
        StringArray::new(
            ["a", "b", "c", "d", "e", "f", "g", "h", "unused"]
                .into_iter()
                .map(String::from)
                .collect(),
            vec![1, 9],
        )
        .unwrap(),
    );
    let args = [source, names, Value::from("Ordinal"), Value::Bool(true)];
    let original = categorical_from_args(FunctionArgumentView::from_slice(&args)).unwrap();
    let Value::Object(object) = &original else {
        panic!("categorical")
    };
    let Value::Tensor(codes) = &object.properties()["Codes"] else {
        panic!("codes")
    };
    assert_eq!(codes.shape(), &[2, 2, 2]);
    assert_eq!(
        codes.materialize_f64(),
        vec![1., 3., 2., 4., 5., 7., 6., 8.]
    );
    let copy = categorical_from_args(FunctionArgumentView::from_slice(std::slice::from_ref(
        &original,
    )))
    .unwrap();
    assert_eq!(copy, original);
}
