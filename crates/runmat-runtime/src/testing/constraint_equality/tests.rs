use super::*;
use runmat_value::IntegerStorage;

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn numeric_constraint_equality_uses_exact_low_rank_shape() {
    for shape in [Vec::new(), vec![2]] {
        let count = shape.iter().product::<usize>();
        let input = Value::Tensor(
            Tensor::new_integer(IntegerStorage::U64(vec![u64::MAX; count]), shape.clone()).unwrap(),
        );
        let row = Value::Tensor(
            Tensor::new_integer(IntegerStorage::U64(vec![u64::MAX; count]), vec![1, count])
                .unwrap(),
        );
        assert!(constraint_values_equal(&input, &input));
        assert!(!constraint_values_equal(&input, &row));
    }
}

#[test]
fn wide_integers_are_compared_without_floating_conversion() {
    let first = Value::Int(IntValue::U64(9_007_199_254_740_992));
    let next = Value::Int(IntValue::U64(9_007_199_254_740_993));
    assert!(!constraint_values_equal(&first, &next));
    assert!(constraint_values_equal(&next, &next));
    let tensor = Value::Tensor(
        Tensor::new_integer(IntegerStorage::U64(vec![9_007_199_254_740_993]), vec![1, 1]).unwrap(),
    );
    assert!(constraint_values_equal(&next, &tensor));
    assert!(!constraint_values_equal(&first, &tensor));
}

#[test]
fn numerical_classes_and_shapes_must_match() {
    let single = Value::Tensor(Tensor::from_f32(vec![1.0], vec![1, 1]).unwrap());
    let double = Value::Num(1.0);
    assert!(!constraint_values_equal(&single, &double));
    assert!(!constraint_values_equal(
        &Value::Int(IntValue::U64(1)),
        &double
    ));
    let row = Value::Tensor(Tensor::new(vec![1.0, 2.0], vec![1, 2]).unwrap());
    let column = Value::Tensor(Tensor::new(vec![1.0, 2.0], vec![2, 1]).unwrap());
    assert!(!constraint_values_equal(&row, &column));
}

#[test]
fn equal_class_nans_match_in_real_arrays() {
    let scalar = Value::Num(f64::NAN);
    let tensor = Value::Tensor(Tensor::new(vec![f64::NAN], vec![1, 1]).unwrap());
    assert!(constraint_values_equal(&scalar, &tensor));
}
