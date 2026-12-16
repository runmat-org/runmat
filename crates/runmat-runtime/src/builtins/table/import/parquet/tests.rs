use super::*;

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
fn parquet_one_based_indices_read_typed_integer_storage_exactly() {
    let exact = (1_u64 << 53) + 1;
    let row_groups =
        Tensor::new_integer(IntegerStorage::U64(vec![exact]), vec![1, 1]).expect("groups");

    let parsed = one_based_indices(&Value::Tensor(row_groups), "RowGroups");
    if usize::BITS == 64 {
        assert_eq!(parsed.unwrap(), vec![exact as usize - 1]);
    } else {
        assert!(parsed.is_err());
    }

    let invalid = Tensor::new_integer(IntegerStorage::I16(vec![0]), vec![1, 1]).expect("groups");
    assert!(one_based_indices(&Value::Tensor(invalid), "RowGroups").is_err());
}

#[test]
fn parquet_index_parser_ignores_poisoned_mirrors_for_every_integer_class() {
    for storage in integer_storages(&[1, 2]) {
        let indices = Tensor::new_integer(storage, vec![1, 2]).unwrap();
        assert_eq!(
            one_based_indices(&Value::Tensor(indices), "RowGroups").unwrap(),
            vec![0, 1]
        );
    }
}

#[test]
fn parquet_one_based_indices_reject_unrepresentable_double_bounds() {
    let boundary = one_based_indices(&Value::Num(usize::MAX as f64), "RowGroups");
    if usize::BITS == 64 {
        assert!(boundary.is_err());
    } else {
        assert_eq!(boundary.unwrap(), vec![usize::MAX - 1]);
    }
    assert!(one_based_indices(&Value::Num((usize::MAX as f64) + 1.0), "RowGroups").is_err());

    let vector = Tensor::new(vec![1.0, usize::MAX as f64], vec![1, 2]).expect("groups");
    let parsed = one_based_indices(&Value::Tensor(vector), "RowGroups");
    if usize::BITS == 64 {
        assert!(parsed.is_err());
    } else {
        assert_eq!(parsed.unwrap(), vec![0, usize::MAX - 1]);
    }
}
