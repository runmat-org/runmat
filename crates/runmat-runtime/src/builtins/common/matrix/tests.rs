use super::*;

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn matrix_errors_keep_their_prior_rank_zero_and_rank_one_dimensions() {
    let scalar = Tensor::new(vec![7.0], vec![]).expect("rank-zero tensor");
    let row = Tensor::new(vec![1.0, 2.0], vec![1, 2]).expect("row tensor");
    assert_eq!(
        matrix_add(&scalar, &row).expect_err("different matrix dimensions"),
        "Matrix dimensions must agree: 0x0 + 1x2"
    );

    let two = Tensor::new(vec![1.0, 2.0], vec![2]).expect("rank-one tensor");
    let three = Tensor::new(vec![1.0, 2.0, 3.0], vec![3]).expect("rank-one tensor");
    assert_eq!(
        matrix_sub(&two, &three).expect_err("different matrix dimensions"),
        "Matrix dimensions must agree: 1x2 - 1x3"
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn matrix_power_preserves_owned_shape_and_complex_empty_projection() {
    let input = Tensor::new(vec![3.0], vec![1, 1, 1]).expect("singleton matrix");
    let identity = matrix_power(&input, 0).expect("zero power");
    assert_eq!(identity.shape(), [1, 1, 1]);
    assert_eq!(identity.materialize_f64(), vec![1.0]);
    let squared = matrix_power(&input, 2).expect("square");
    assert_eq!(squared.shape(), [1, 1, 1]);
    assert_eq!(squared.materialize_f64(), vec![9.0]);

    let complex = runmat_value::ComplexTensor::new(vec![(3.0, 1.0)], vec![])
        .expect("rank-zero complex tensor");
    let identity = complex_matrix_power(&complex, 0).expect("zero power");
    assert_eq!(identity.shape(), [0, 0]);
    assert!(identity.materialize_f64().is_empty());
}
