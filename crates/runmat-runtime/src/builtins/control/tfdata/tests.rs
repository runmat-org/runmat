use super::*;
use futures::executor::block_on;

#[test]
fn vector_selector_preflights_known_non_siso_ports() {
    let mut model = ObjectInstance::new(SS_CLASS.to_owned());
    let matrix = |shape: Vec<usize>| {
        Value::Tensor(Tensor::new(vec![0.0; shape.iter().product()], shape).unwrap())
    };
    model.replace_property_unbounded("B".into(), matrix(vec![2, 1]));
    model.replace_property_unbounded("C".into(), matrix(vec![1, 2]));
    assert!(!definitely_non_siso_ss(&model));

    model.replace_property_unbounded("B".into(), matrix(vec![2, 2]));
    assert!(definitely_non_siso_ss(&model));
    model.replace_property_unbounded("B".into(), matrix(vec![2, 1]));
    model.replace_property_unbounded("C".into(), matrix(vec![2, 2]));
    assert!(definitely_non_siso_ss(&model));
    model.replace_property_unbounded("C".into(), matrix(vec![0, 2]));
    assert!(definitely_non_siso_ss(&model));
    model.replace_property_unbounded("C".into(), matrix(vec![1, 0]));
    model.replace_property_unbounded("B".into(), matrix(vec![0, 0]));
    assert!(definitely_non_siso_ss(&model));
}

#[test]
fn model_array_indices_follow_column_major_order() {
    let objects = (0..4)
        .map(|_| ObjectInstance::new(TF_CLASS.to_owned()))
        .collect();
    let array = ObjectArray::from_objects(TF_CLASS.to_owned(), objects, vec![2, 2]).unwrap();
    assert_eq!(
        block_on(model_array_index(
            &array,
            crate::call::FunctionArgumentView::from_slice(&[Value::Num(3.0)])
        ))
        .unwrap(),
        2
    );
    assert_eq!(
        block_on(model_array_index(
            &array,
            crate::call::FunctionArgumentView::from_slice(&[Value::Num(2.0), Value::Num(1.0)])
        ))
        .unwrap(),
        1
    );
    assert_eq!(
        block_on(model_array_index(
            &array,
            crate::call::FunctionArgumentView::from_slice(&[Value::Num(1.0), Value::Num(2.0)])
        ))
        .unwrap(),
        2
    );
}

#[test]
fn empty_tf_array_retains_coefficient_grid_extent_only() {
    let array = ObjectArray::empty(TF_CLASS.to_owned(), vec![0, 2]).unwrap();
    let Value::Cell(numerators) = block_on(model_array_data(array, 1, None)).unwrap() else {
        panic!("tfdata must return an empty coefficient cell grid")
    };
    assert_eq!(numerators.shape, vec![1, 1, 0, 2]);
    let array = ObjectArray::empty(TF_CLASS.to_owned(), vec![0, 2]).unwrap();
    assert!(block_on(model_array_data(array, 3, None)).is_err());
}
