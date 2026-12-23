use super::*;
use runmat_value::{IntegerStorage, NumericStorage};

#[test]
fn select_rows_preserves_native_single_storage() {
    let value = Value::Tensor(Tensor::from_f32(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]).unwrap());

    let Value::Tensor(selected) = select_rows(&value, &[1, 0]).unwrap() else {
        panic!("expected tensor row selection");
    };
    assert_eq!(
        selected.into_numeric_storage().unwrap(),
        NumericStorage::F32(vec![2.0, 1.0, 4.0, 3.0])
    );
}

#[test]
fn select_rows_preserves_exact_integer_storage() {
    let large = 9_007_199_254_740_993_u64;
    let value = Value::Tensor(
        Tensor::new_integer(IntegerStorage::U64(vec![large, u64::MAX, 7, 0]), vec![2, 2]).unwrap(),
    );

    let selected = select_rows(&value, &[1, 0]).unwrap();
    let Value::Tensor(selected) = selected else {
        panic!("expected tensor row selection");
    };
    assert_eq!(
        selected.integer_storage(),
        Some(&IntegerStorage::U64(vec![u64::MAX, large, 0, 7]))
    );
}

#[test]
fn select_rows_preserves_exact_complex_integer_storage() {
    let large = 9_007_199_254_740_993_i64;
    let value = Value::ComplexTensor(
        ComplexTensor::new_integer(
            runmat_value::IntegerComplexStorage::new(
                IntegerStorage::I64(vec![large, i64::MIN]),
                IntegerStorage::I64(vec![0, 7]),
            )
            .unwrap(),
            vec![2, 1],
        )
        .unwrap(),
    );

    let selected = select_rows(&value, &[1, 0]).unwrap();
    let Value::ComplexTensor(selected) = selected else {
        panic!("expected complex tensor row selection");
    };
    assert_eq!(
        selected.integer_storage().cloned(),
        Some(
            runmat_value::IntegerComplexStorage::new(
                IntegerStorage::I64(vec![i64::MIN, large]),
                IntegerStorage::I64(vec![7, 0]),
            )
            .unwrap(),
        )
    );
}

#[test]
fn assign_rows_preserves_exact_integer_source_and_target_storage() {
    let large = 9_007_199_254_740_993_u64;
    let current =
        Value::Tensor(Tensor::new_integer(IntegerStorage::U64(vec![0, 1]), vec![2, 1]).unwrap());
    let rhs =
        Value::Tensor(Tensor::new_integer(IntegerStorage::U64(vec![large]), vec![1, 1]).unwrap());

    let Value::Tensor(result) = assign_rows(current, &[1], rhs).unwrap() else {
        panic!("expected tensor result");
    };
    assert_eq!(
        result.integer_storage(),
        Some(&IntegerStorage::U64(vec![0, large]))
    );
}

#[test]
fn assign_rows_converts_floating_source_into_target_integer_class() {
    let current =
        Value::Tensor(Tensor::new_integer(IntegerStorage::I8(vec![0, 0]), vec![2, 1]).unwrap());
    let rhs = Value::Tensor(Tensor::new_2d(vec![200.6], 1, 1).unwrap());

    let Value::Tensor(result) = assign_rows(current, &[0], rhs).unwrap() else {
        panic!("expected tensor result");
    };
    assert_eq!(
        result.integer_storage(),
        Some(&IntegerStorage::I8(vec![i8::MAX, 0]))
    );
}

#[test]
fn assign_rows_preserves_native_single_target_storage() {
    let current = Value::Tensor(Tensor::from_f32(vec![0.0, 2.0], vec![2, 1]).unwrap());
    let rhs = Value::Tensor(Tensor::new(vec![1.25], vec![1, 1]).unwrap());

    let Value::Tensor(result) = assign_rows(current, &[0], rhs).unwrap() else {
        panic!("expected tensor result");
    };
    assert_eq!(
        result.into_numeric_storage().expect("single storage"),
        runmat_value::NumericStorage::F32(vec![1.25, 2.0])
    );
}

#[test]
fn concatenate_numeric_columns_preserves_same_class_exact_integers() {
    let large = 9_007_199_254_740_993_u64;
    let first = Value::Tensor(
        Tensor::new_integer(IntegerStorage::U64(vec![large, u64::MAX]), vec![2, 1]).unwrap(),
    );
    let second = Value::Tensor(
        Tensor::new_integer(IntegerStorage::U64(vec![7, 0, 9, 2]), vec![2, 2]).unwrap(),
    );

    let Value::Tensor(result) = concatenate_numeric_columns(&[&first, &second]).unwrap() else {
        panic!("expected tensor result");
    };
    assert_eq!(result.shape(), &[2, 3]);
    assert_eq!(
        result.integer_storage(),
        Some(&IntegerStorage::U64(vec![large, u64::MAX, 7, 0, 9, 2]))
    );
}

#[test]
fn concatenate_numeric_columns_uses_single_for_mixed_single_and_double() {
    let double = Value::Tensor(Tensor::new(vec![1.5, 2.5], vec![2, 1]).unwrap());
    let single = Value::Tensor(Tensor::from_f32(vec![3.25, 4.25], vec![2, 1]).unwrap());

    let Value::Tensor(result) =
        concatenate_numeric_columns(&[&double, &single]).expect("mixed floating columns")
    else {
        panic!("expected tensor result");
    };
    assert_eq!(result.shape(), &[2, 2]);
    assert_eq!(
        result.into_numeric_storage().expect("single storage"),
        NumericStorage::F32(vec![1.5, 2.5, 3.25, 4.25])
    );
}

#[test]
fn concatenate_numeric_columns_uses_leftmost_integer_class_for_mixed_inputs() {
    let first = Value::Tensor(
        Tensor::new_integer(IntegerStorage::I8(vec![12, i8::MIN]), vec![2, 1])
            .expect("left integer column"),
    );
    let second = Value::Tensor(
        Tensor::new_integer(IntegerStorage::U64(vec![u64::MAX, 7]), vec![2, 1])
            .expect("wide unsigned column"),
    );
    let third = Value::Tensor(Tensor::new(vec![3.5, -300.0], vec![2, 1]).expect("double column"));

    let Value::Tensor(result) =
        concatenate_numeric_columns(&[&first, &second, &third]).expect("mixed integer columns")
    else {
        panic!("expected exact integer tensor result");
    };
    assert_eq!(result.shape(), &[2, 3]);
    assert_eq!(
        result.integer_storage(),
        Some(&IntegerStorage::I8(vec![
            12,
            i8::MIN,
            i8::MAX,
            7,
            4,
            i8::MIN
        ]))
    );
}
