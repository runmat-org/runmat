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
fn typed_row_and_variable_selectors_do_not_round_uint64() {
    let rows = parse_row_selector(
        Some(&Value::Tensor(
            Tensor::new_integer(IntegerStorage::U64(vec![1, 2]), vec![1, 2]).unwrap(),
        )),
        2,
    )
    .unwrap();
    assert_eq!(rows, vec![0, 1]);

    let names = vec!["left".to_string(), "right".to_string()];
    let variables =
        parse_variable_selector(Some(&Value::Int(runmat_value::IntValue::U64(2))), &names).unwrap();
    assert_eq!(variables, vec!["right"]);

    let err = parse_row_selector(Some(&Value::Int(runmat_value::IntValue::U64(u64::MAX))), 2)
        .unwrap_err()
        .to_string();
    assert!(err.contains("exceeds bounds"), "unexpected error: {err}");
}

#[test]
fn table_index_selectors_read_every_native_integer_class() {
    let names = vec!["left".to_string(), "right".to_string()];
    for storage in integer_storages(&[1, 2]) {
        let selector = Tensor::new_integer(storage, vec![1, 2]).unwrap();
        assert_eq!(
            parse_row_selector(Some(&Value::Tensor(selector.clone())), 2).unwrap(),
            vec![0, 1]
        );
        assert_eq!(
            parse_variable_selector(Some(&Value::Tensor(selector)), &names).unwrap(),
            names
        );
    }
}

#[test]
fn selector_numeric_values_reads_typed_integer_storage_exactly() {
    let tensor = Tensor::new_integer(IntegerStorage::I16(vec![7, 9]), vec![1, 2]).unwrap();

    assert_eq!(
        selector_numeric_values(&Value::Tensor(tensor)).unwrap(),
        vec![7.0, 9.0]
    );
}

#[test]
fn value_is_missing_scalar_reads_typed_integer_storage() {
    let tensor = Tensor::new_integer(IntegerStorage::U8(vec![1]), vec![1, 1]).unwrap();

    assert!(!value_is_missing_scalar(&Value::Tensor(tensor)));

    let empty = Tensor::new_integer(IntegerStorage::I32(Vec::new()), vec![0, 1]).unwrap();
    assert!(value_is_missing_scalar(&Value::Tensor(empty)));
}
