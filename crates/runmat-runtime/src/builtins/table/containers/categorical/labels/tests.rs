use super::*;
use runmat_value::IntegerStorage;

#[test]
fn borrowed_labels_match_owned_labels_for_integer_and_undefined_codes() {
    let codes = Tensor::from_f32(vec![2.0, f32::NAN, 1.5], vec![1, 3]).unwrap();
    let mut object =
        runmat_value::UnboundedObjectBuilder::with_property_capacity(CATEGORICAL_CLASS, 2);
    object.insert("Codes".into(), Value::Tensor(codes));
    object.insert(
        "Categories".into(),
        Value::StringArray(StringArray::new(vec!["one".into(), "two".into()], vec![1, 2]).unwrap()),
    );
    let mut object = object.finish();
    let view = categorical_label_view(&object).unwrap();
    let borrowed = (0..view.len())
        .map(|index| view.label_at(index).unwrap().to_owned())
        .collect::<Vec<_>>();
    assert_eq!(borrowed, categorical_object_labels(&object).unwrap());
    assert_eq!(borrowed, ["two", "", ""]);
    assert_eq!(view.shape(), [1, 3]);
    assert!(!view.is_ordinal());
    assert!(
        futures::executor::block_on(view.observation_mask(None, None)).is_err(),
        "fractional nonmissing codes must not become undefined"
    );

    object
        .try_replace_property_unique(
            "Codes",
            Value::Tensor(Tensor::new_integer(IntegerStorage::U64(vec![2]), vec![1, 1]).unwrap()),
        )
        .expect("detached fixture has a unique property generation");
    assert_eq!(
        categorical_label_view(&object)
            .unwrap()
            .label_at(0)
            .unwrap(),
        "two"
    );
    let view = categorical_label_view(&object).unwrap();
    let dictionary = futures::executor::block_on(view.checked_dictionary(None)).unwrap();
    assert_eq!(
        dictionary
            .iter()
            .map(|label| label.as_str().unwrap())
            .collect::<Vec<_>>(),
        ["one", "two"]
    );
    let selected = futures::executor::block_on(view.observation_mask(None, Some("two"))).unwrap();
    assert!(
        matches!(selected.value(), Value::LogicalArray(mask) if mask.data.as_slice() == [1] && mask.shape.as_slice() == [1,1])
    );
    assert!(futures::executor::block_on(
        view.with_reduced_codes(None, Tensor::new(vec![3.], vec![1, 1]).unwrap())
    )
    .is_err());
    assert_eq!(
        view.observation_label_at(0).unwrap(),
        Some("two"),
        "failed replacement must leave the source generation unchanged"
    );
}

#[test]
fn observation_view_distinguishes_undefined_from_invalid_nonmissing_code() {
    let codes = Tensor::new(vec![f64::NAN, 2.0, 3.0], vec![3, 1]).unwrap();
    let mut object =
        runmat_value::UnboundedObjectBuilder::with_property_capacity(CATEGORICAL_CLASS, 2);
    object.insert("Codes".into(), Value::Tensor(codes));
    object.insert(
        "Categories".into(),
        Value::StringArray(StringArray::new(vec!["one".into(), "two".into()], vec![2, 1]).unwrap()),
    );
    let mut object = object.finish();
    let view = categorical_label_view(&object).unwrap();
    assert_eq!(view.observation_label_at(0).unwrap(), None);
    assert_eq!(view.observation_label_at(1).unwrap(), Some("two"));
    assert!(view.observation_label_at(2).is_err());
    assert!(categorical_observation_labels(&object).is_err());
    assert!(futures::executor::block_on(view.observation_mask(None, None)).is_err());
    for labels in [
        vec!["same".into(), "same".into()],
        vec![runmat_value::StringElement::Missing, "two".into()],
        vec!["".into(), "two".into()],
    ] {
        object
            .try_replace_property_unique(
                "Categories",
                Value::StringArray(
                    StringArray::from_elements_unbounded(labels, vec![1, 2]).unwrap(),
                ),
            )
            .expect("detached fixture");
        let view = categorical_label_view(&object).unwrap();
        assert!(futures::executor::block_on(view.checked_dictionary(None)).is_err());
    }
}
