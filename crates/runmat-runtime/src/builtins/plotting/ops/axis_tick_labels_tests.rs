use super::*;
use runmat_value::{IntegerStorage, Tensor};

#[test]
fn tick_label_parser_accepts_empty_typed_integer_tensor_without_mirror() {
    let empty = Tensor::new_integer(IntegerStorage::U16(Vec::new()), vec![0, 0]).expect("empty");

    assert_eq!(
        labels_from_value(&Value::Tensor(empty), "xticklabels").expect("labels"),
        Vec::<String>::new()
    );
}
