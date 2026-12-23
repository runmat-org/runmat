use super::*;
use runmat_value::IntegerStorage;

#[test]
fn limits_read_typed_integer_storage() {
    let value = Value::Tensor(
        Tensor::new_integer(IntegerStorage::U64(vec![10, 20]), vec![1, 2]).expect("limits"),
    );

    assert_eq!(
        limits_from_value(&value, "xlim").expect("limits"),
        (10.0, 20.0)
    );
}
