use super::*;
use runmat_value::{IntegerStorage, Tensor};

#[test]
fn handles_read_typed_integer_storage() {
    let value = Value::Tensor(
        Tensor::new_integer(IntegerStorage::U32(vec![1, 2]), vec![1, 2]).expect("handles"),
    );

    let handles = handles_from_value(&value, "figure").expect("handles");

    assert_eq!(handles, vec![FigureHandle::from(1), FigureHandle::from(2)]);
}

#[test]
fn handles_read_all_integer_storage_classes_with_poisoned_f64_mirrors() {
    let storages = [
        IntegerStorage::I8(vec![1]),
        IntegerStorage::I16(vec![1]),
        IntegerStorage::I32(vec![1]),
        IntegerStorage::I64(vec![1]),
        IntegerStorage::U8(vec![1]),
        IntegerStorage::U16(vec![1]),
        IntegerStorage::U32(vec![1]),
        IntegerStorage::U64(vec![1]),
    ];

    for storage in storages {
        let tensor = Tensor::new_integer(storage, vec![1, 1]).expect("handle");
        assert_eq!(
            handles_from_value(&Value::Tensor(tensor), "figure").expect("handle"),
            vec![FigureHandle::from(1)]
        );
    }
}

#[test]
fn numeric_handle_scalar_reads_all_integer_storage_classes_with_poisoned_f64_mirrors() {
    let storages = [
        IntegerStorage::I8(vec![1]),
        IntegerStorage::I16(vec![1]),
        IntegerStorage::I32(vec![1]),
        IntegerStorage::I64(vec![1]),
        IntegerStorage::U8(vec![1]),
        IntegerStorage::U16(vec![1]),
        IntegerStorage::U32(vec![1]),
        IntegerStorage::U64(vec![1]),
    ];

    for storage in storages {
        let tensor = Tensor::new_integer(storage, vec![1, 1]).expect("handle");
        assert_eq!(numeric_handle_scalar(&Value::Tensor(tensor)), Some(1.0));
    }
}

#[test]
fn handle_parser_rejects_unrepresentable_float_before_cast() {
    assert!(handle_from_scalar((u32::MAX as f64) + 1.0, "figure").is_err());
    assert!(handle_from_scalar(1.5, "figure").is_err());
}
