use super::*;
use runmat_value::{IntegerStorage, Tensor};

fn integer_storages(values: &[u64]) -> Vec<IntegerStorage> {
    vec![
        IntegerStorage::I8(values.iter().map(|&value| value as i8).collect()),
        IntegerStorage::I16(values.iter().map(|&value| value as i16).collect()),
        IntegerStorage::I32(values.iter().map(|&value| value as i32).collect()),
        IntegerStorage::I64(values.iter().map(|&value| value as i64).collect()),
        IntegerStorage::U8(values.iter().map(|&value| value as u8).collect()),
        IntegerStorage::U16(values.iter().map(|&value| value as u16).collect()),
        IntegerStorage::U32(values.iter().map(|&value| value as u32).collect()),
        IntegerStorage::U64(values.to_vec()),
    ]
}

#[test]
fn table_usize_parsers_read_typed_integer_storage_exactly() {
    let exact = (1_u64 << 53) + 1;
    let count = Tensor::new_integer(IntegerStorage::U64(vec![exact]), vec![1, 1]).expect("count");

    let parsed = nonnegative_usize(&Value::Tensor(count), "head row count");
    if usize::BITS == 64 {
        assert_eq!(parsed.unwrap(), exact as usize);
    } else {
        assert!(parsed.is_err());
    }

    let negative = Tensor::new_integer(IntegerStorage::I16(vec![-1]), vec![1, 1]).expect("count");
    assert!(nonnegative_usize(&Value::Tensor(negative), "head row count").is_err());
}

#[test]
fn table_usize_parsers_ignore_poisoned_mirrors_for_every_integer_class() {
    for storage in integer_storages(&[2]) {
        let count = Tensor::new_integer(storage, vec![1, 1]).expect("count");
        assert_eq!(
            nonnegative_usize(&Value::Tensor(count), "count").unwrap(),
            2
        );
    }
}

#[test]
fn option_empty_check_uses_typed_integer_storage_length() {
    let scalar = Tensor::new_integer(IntegerStorage::U8(vec![1]), vec![1, 1]).unwrap();
    assert!(!option_value_is_empty(&Value::Tensor(scalar)));

    let empty = Tensor::new_integer(IntegerStorage::U8(Vec::new()), vec![0, 0]).unwrap();
    assert!(option_value_is_empty(&Value::Tensor(empty)));
}

#[test]
fn table_usize_parsers_reject_unrepresentable_double_bounds() {
    let boundary = nonnegative_usize(&Value::Num(usize::MAX as f64), "head row count");
    if usize::BITS == 64 {
        assert!(boundary.is_err());
    } else {
        assert_eq!(boundary.unwrap(), usize::MAX);
    }
    assert!(nonnegative_usize(&Value::Num((usize::MAX as f64) + 1.0), "head row count").is_err());
    assert!(nonnegative_usize(&Value::Num(1.5), "head row count").is_err());
    assert!(positive_usize(&Value::Num(0.0), "head row count").is_err());
}
