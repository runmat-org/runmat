use super::*;
use runmat_value::{ComplexTensor, IntegerStorage, Tensor};

#[test]
fn singleton_keeps_full_uniform_array_shape() {
    let result = futures::executor::block_on(uniform(
        RootedValue::new(Value::Num(3.0)).unwrap(),
        &[1, 1, 1],
        crate::call::FunctionArgumentView::from_slice(&[]),
    ))
    .unwrap();
    let Value::Tensor(value) = result.value() else {
        panic!("uniform numeric array")
    };
    assert_eq!(value.shape(), &[1, 1, 1]);
    assert_eq!(
        value.numeric_value_at(0),
        Some(runmat_value::NumericScalar::F64(3.0))
    );
}

#[test]
fn normalization_preserves_wide_integer_and_complex_single() {
    let storage = IntegerStorage::U64(vec![9_007_199_254_740_993, u64::MAX]);
    let input = Value::Tensor(Tensor::new_integer(storage.clone(), vec![1, 2]).unwrap());
    let result = futures::executor::block_on(uniform(
        RootedValue::new(input).unwrap(),
        &[2, 1],
        crate::call::FunctionArgumentView::from_slice(&[]),
    ))
    .unwrap();
    let Value::Tensor(value) = result.value() else {
        panic!("integer array")
    };
    assert_eq!(value.integer_storage(), Some(&storage));
    assert_eq!(value.shape(), &[2, 1]);
    let input =
        Value::ComplexTensor(ComplexTensor::from_f32(vec![(1.0, 2.0)], vec![1, 1]).unwrap());
    let result = futures::executor::block_on(uniform(
        RootedValue::new(input).unwrap(),
        &[1, 1, 1],
        crate::call::FunctionArgumentView::from_slice(&[]),
    ))
    .unwrap();
    let Value::ComplexTensor(value) = result.value() else {
        panic!("complex array")
    };
    assert_eq!(value.numeric_dtype(), runmat_value::NumericDType::F32);
    assert_eq!(value.shape(), &[1, 1, 1]);
}
