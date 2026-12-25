use super::*;
use runmat_value::{IntegerStorage, Tensor, Utf16CodeUnit};

#[test]
fn cell_to_text_preserves_exact_integer_scalar_storage() {
    let tensor = Tensor::new_integer(IntegerStorage::U64(vec![u64::MAX]), vec![1, 1]).unwrap();

    assert_eq!(
        cell_to_text(&Value::Tensor(tensor)).unwrap(),
        "18446744073709551615"
    );
}

#[test]
fn delimited_rows_keep_single_precision_logical_encoding_and_exact_integers() {
    let single = Value::Tensor(Tensor::from_f32(vec![1.2345679, 1e-8], vec![2, 1]).unwrap());
    assert_eq!(delimited_row_text(&single, 0).unwrap(), "1.234568");
    assert_eq!(delimited_row_text(&single, 1).unwrap(), "1e-08");
    assert_eq!(delimited_cell_text(&Value::Bool(true)).unwrap(), "1");
    assert_eq!(delimited_cell_text(&Value::Bool(false)).unwrap(), "0");
    assert_eq!(
        delimited_row_text(
            &Value::Tensor(
                Tensor::new_integer(IntegerStorage::U64(vec![u64::MAX]), vec![1, 1]).unwrap()
            ),
            0,
        )
        .unwrap(),
        "18446744073709551615",
    );
    // Export policy must not change generic key/table2cell semantics.
    assert_eq!(cell_to_text(&Value::Bool(true)).unwrap(), "true");
    assert!(matches!(row_value(&single, 0).unwrap(), Value::Num(_)));
}

#[test]
fn cell_to_text_preserves_utf16_decode_source() {
    let chars = CharArray::from_code_units(vec![Utf16CodeUnit::from_raw(0xd800)], 1, 1).unwrap();
    let error = cell_to_text(&Value::CharArray(chars)).unwrap_err();

    assert!(std::error::Error::source(&error)
        .is_some_and(|source| source.is::<runmat_value::Utf16DecodeError>()));
}
