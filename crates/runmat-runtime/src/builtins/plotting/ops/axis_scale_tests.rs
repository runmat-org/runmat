use super::*;
use runmat_value::{IntegerStorage, Tensor};

fn poisoned_scalar(storage: IntegerStorage) -> Value {
    let tensor = Tensor::new_integer(storage, vec![1, 1]).unwrap();
    Value::Tensor(tensor)
}

#[test]
fn axis_scale_numeric_scalar_reads_typed_integer_storage_exactly() {
    let tensor = Tensor::new_integer(IntegerStorage::I16(vec![12]), vec![1, 1]).unwrap();

    assert_eq!(numeric_scalar(&Value::Tensor(tensor)), Some(12.0));
}

#[test]
fn axis_scale_handle_parser_reads_all_integer_storages_without_mirrors() {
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
        let values = vec![poisoned_scalar(storage)];
        let args = crate::call::BuiltinArguments::from_borrowed(&values, None).unwrap();
        let err = split_optional_axes_target("xscale", args)
            .expect_err("unregistered axes handle must be rejected");
        assert!(err.message().contains("expected axes handle"));
    }
}
