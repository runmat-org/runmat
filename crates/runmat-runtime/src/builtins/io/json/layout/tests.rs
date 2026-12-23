use super::*;

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn asymmetric_matrix_moves_from_row_to_column_major() {
    assert_eq!(
        row_to_column_major(vec![1, 2, 3, 4], &[2, 2]).unwrap(),
        vec![1, 3, 2, 4]
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn rejects_shape_overflow_before_mapping() {
    assert!(row_to_column_major(Vec::<u8>::new(), &[usize::MAX, 2]).is_err());
}
