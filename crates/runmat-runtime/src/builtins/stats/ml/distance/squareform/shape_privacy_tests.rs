use super::*;

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn squareform_uses_dense_rank_zero_and_rank_one_matrix_geometry() {
    let scalar = Tensor::new(vec![0.0], vec![]).expect("valid scalar tensor");
    let vector = squareform_compute(scalar, SquareformDirection::Auto)
        .expect("rank-zero tensor follows square-to-vector path");
    assert_eq!(vector.shape(), &[1, 0]);
    assert!(vector.materialize_f64().is_empty());

    let row = Tensor::new(vec![1.0, 2.0, 3.0], vec![3]).expect("valid rank-one tensor");
    let matrix = squareform_compute(row, SquareformDirection::Auto)
        .expect("rank-one tensor follows vector-to-square path");
    assert_eq!(matrix.shape(), &[3, 3]);
    assert_eq!(
        matrix.materialize_f64(),
        vec![0.0, 1.0, 2.0, 1.0, 0.0, 3.0, 2.0, 3.0, 0.0]
    );
}
