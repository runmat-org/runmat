use runmat_value::{Tensor, Value};

#[test]
fn values_read_as_size_and_class_and_other_types_as_debug() {
    let tensor = Value::Tensor(Tensor::new(vec![1.0, 2.0, 3.0], vec![1, 3]).unwrap());
    assert_eq!(crate::value_text!(tensor), "1x3 double");
    let by_ref = &tensor;
    assert_eq!(crate::value_text!(by_ref), "1x3 double");
    assert_eq!(crate::value_text!(Value::Num(2.0)), "1x1 double");
    let shape = vec![2usize, 3];
    assert_eq!(crate::value_text!(shape), "[2, 3]");
}
