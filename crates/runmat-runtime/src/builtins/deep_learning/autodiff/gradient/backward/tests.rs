use super::*;

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn matmul_backward_keeps_rank_zero_and_rank_one_cached_geometry() {
    assert_eq!(gradient_matmul_dimensions(&[]), (0, 0));
    assert_eq!(gradient_matmul_dimensions(&[2]), (1, 2));

    let seed = Tensor::new(vec![3.0], vec![1, 1]).expect("gradient seed");
    let rank_zero = Tensor::new(vec![7.0], vec![]).expect("rank-zero operand");
    let rhs = Tensor::new(vec![10.0, 20.0], vec![2, 1]).expect("rhs");
    let rank_zero_gradient =
        matmul_grad_lhs(&seed, &rank_zero, &rhs).expect("rank-zero local backward kernel");
    assert!(rank_zero_gradient.shape().is_empty());
    assert_eq!(rank_zero_gradient.materialize_f64(), vec![0.0]);

    let rank_one = Tensor::new(vec![1.0, 2.0], vec![2]).expect("rank-one operand");
    let rank_one_gradient =
        matmul_grad_lhs(&seed, &rank_one, &rhs).expect("rank-one local backward kernel");
    assert_eq!(rank_one_gradient.shape(), [2]);
    assert_eq!(rank_one_gradient.materialize_f64(), vec![30.0, 60.0]);
}
