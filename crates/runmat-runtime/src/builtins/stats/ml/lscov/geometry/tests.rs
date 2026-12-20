use super::*;

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn response_geometry_preserves_cached_rank_zero_and_rank_one_admission() {
    let rank_zero = Tensor::new(vec![7.0], vec![]).expect("rank-zero response");
    assert_eq!(lscov_dense_dimensions(&rank_zero), (0, 0));
    assert!(!is_vector(&rank_zero));
    assert_eq!(matrix_rows(&NumericMatrix::Real(rank_zero.clone())), 0);
    assert!(real_rhs_matrix(&rank_zero, 1, 1).is_err());

    let rank_one = Tensor::new(vec![1.0, 3.0, 5.0], vec![3]).expect("rank-one response");
    assert_eq!(lscov_dense_dimensions(&rank_one), (1, 3));
    assert!(is_vector(&rank_one));
    assert_eq!(
        rhs_columns(&NumericMatrix::Real(rank_one.clone()), 3).unwrap(),
        1
    );
    let rhs = real_rhs_matrix(&rank_one, 3, 1).expect("rank-one vector response");
    assert_eq!((rhs.nrows(), rhs.ncols()), (3, 1));
    assert_eq!(rhs.as_slice(), &[1.0, 3.0, 5.0]);
}
