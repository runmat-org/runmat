use super::*;
use runmat_value::IntegerStorage;

#[test]
fn scalar_text_preserves_rows_but_never_concatenates_character_pages() {
    let row = runmat_value::CharArray::new_row("left");
    assert_eq!(
        text_scalar(&Value::CharArray(row.clone()))
            .unwrap()
            .as_deref(),
        Some("left")
    );
    let pages =
        runmat_value::CharArray::from_unicode_scalars_with_shape(vec!['x', 'y'], vec![1, 1, 2])
            .unwrap();
    assert!(text_scalar(&Value::CharArray(pages)).unwrap().is_none());
    let mut inconsistent = row;
    inconsistent.cols = 1;
    assert!(text_scalar(&Value::CharArray(inconsistent))
        .unwrap()
        .is_none());
    let malformed = runmat_value::CharArray::from_code_units(
        vec![runmat_value::Utf16CodeUnit::from_raw(0xd800)],
        1,
        1,
    )
    .unwrap();
    assert!(text_scalar(&Value::CharArray(malformed)).is_err());
}

#[test]
fn symbolic_scalar_reads_typed_integer_tensor_storage_exactly() {
    let tensor = Tensor::new_integer(IntegerStorage::U16(vec![257]), vec![1, 1]).expect("tensor");

    let expr =
        value_to_symbolic_scalar(&Value::Tensor(tensor)).expect("symbolic scalar conversion");
    assert_eq!(expr.constant_value(), Some(257.0));
}

#[test]
fn symbolic_scalars_preserve_wide_integer_values() {
    let scalar = value_to_symbolic_scalar(&Value::Int(IntValue::U64(u64::MAX)))
        .expect("symbolic integer scalar");
    assert_eq!(scalar.to_string(), u64::MAX.to_string());

    let tensor = Tensor::new_integer(IntegerStorage::I64(vec![i64::MIN]), vec![1, 1])
        .expect("integer tensor");
    let tensor_value =
        value_to_symbolic_scalar(&Value::Tensor(tensor)).expect("symbolic integer tensor");
    assert_eq!(tensor_value.to_string(), i64::MIN.to_string());
}
