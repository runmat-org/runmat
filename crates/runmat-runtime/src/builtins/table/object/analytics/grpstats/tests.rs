use super::*;
use runmat_value::{IntegerStorage, Tensor};

#[test]
fn scalar_number_reads_typed_integer_storage_exactly() {
    let alpha = Tensor::new_integer(IntegerStorage::U8(vec![1]), vec![1, 1]).unwrap();

    assert_eq!(scalar_number(&Value::Tensor(alpha)), Some(1.0));
}

#[test]
fn numeric_matrix_reads_typed_integer_storage_exactly() {
    let tensor = Tensor::new_integer(IntegerStorage::I16(vec![1, 2, 3]), vec![1, 3]).unwrap();

    let matrix = numeric_matrix(Value::Tensor(tensor), "grpstats").unwrap();

    assert_eq!(matrix.data, vec![1.0, 2.0, 3.0]);
    assert_eq!(matrix.rows, 3);
    assert_eq!(matrix.cols, 1);
}

#[test]
fn grpstats_uses_typed_storage_for_row_and_group_lengths() {
    let wide = (1_u64 << 53) + 1;
    let data = Tensor::new_integer(IntegerStorage::U64(vec![wide, u64::MAX]), vec![1, 2]).unwrap();
    let group = Tensor::new_integer(IntegerStorage::I64(vec![-3, -3]), vec![1, 2]).unwrap();

    let error = numeric_matrix(Value::Tensor(data), "grpstats")
        .expect_err("wide matrix data must reject at the floating boundary");
    assert!(error.message.contains("exactly representable as double"));
    assert_eq!(grouping_vector_len(&Value::Tensor(group)), Some(2));
}

#[test]
fn matrix_from_table_column_reads_typed_integer_storage_exactly() {
    let tensor = Tensor::new_integer(IntegerStorage::U16(vec![4, 5]), vec![2, 1]).unwrap();

    let matrix = matrix_from_table_column(&Value::Tensor(tensor)).unwrap();

    assert_eq!(matrix.data, vec![4.0, 5.0]);
    assert_eq!(matrix.rows, 2);
    assert_eq!(matrix.cols, 1);
}
