use super::*;

#[test]
fn row_major_elements_fill_column_major_storage() {
    let value = default_matrix_value(
        2,
        2,
        vec![
            Value::Num(1.0),
            Value::Num(2.0),
            Value::Num(3.0),
            Value::Num(4.0),
        ],
    )
    .expect("matrix");
    let Value::Tensor(tensor) = value else {
        panic!("expected a double array");
    };
    assert_eq!(tensor.shape(), &[2, 2]);
    assert_eq!(tensor.as_f64_slice(), Some(&[1.0, 3.0, 2.0, 4.0][..]));
}

#[test]
fn empty_default_is_a_double_array() {
    let value = default_matrix_value(0, 0, Vec::new()).expect("empty");
    assert!(matches!(value, Value::Tensor(tensor) if tensor.shape() == [0, 0]));
}
