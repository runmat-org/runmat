use super::{host_real_scalar, is_scalar_shape};
use runmat_value::{NumericStorage, Tensor, Value};

#[test]
fn integer_storage_does_not_enter_the_floating_scalar_path() {
    let integer = Tensor::from_numeric_storage(NumericStorage::U64(vec![u64::MAX]), vec![1, 1])
        .expect("integer scalar");
    assert_eq!(host_real_scalar(&Value::Tensor(integer)), None);

    let floating = Tensor::new(vec![3.5], vec![1, 1]).expect("floating scalar");
    assert_eq!(host_real_scalar(&Value::Tensor(floating)), Some(3.5));
}

#[test]
fn recognizes_provider_scalar_shapes() {
    assert!(is_scalar_shape(&[]));
    assert!(is_scalar_shape(&[1, 1, 1]));
    assert!(!is_scalar_shape(&[0, 1]));
    assert!(!is_scalar_shape(&[usize::MAX, 2]));
    assert!(!is_scalar_shape(&[1, 2]));
}
