use super::*;
use futures::executor::block_on;

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn covariance_preserves_rank_zero_and_rank_one_observation_roles() {
    for shape in [Vec::new(), vec![1]] {
        let input = Value::Tensor(Tensor::new(vec![7.0], shape).unwrap());
        let Value::Tensor(output) = block_on(super::super::super::cov_builtin(
            input,
            crate::builtins::common::test_support::builtin_arguments(Vec::new()),
        ))
        .unwrap() else {
            panic!("expected covariance tensor");
        };
        assert_eq!(output.shape(), &[1, 1]);
        assert_eq!(output.materialize_f64(), vec![0.0]);
    }
    let left = Value::Tensor(Tensor::new(vec![1.0, 2.0, 3.0], vec![3]).unwrap());
    let right = Value::Tensor(Tensor::new(vec![2.0, 4.0, 6.0], vec![3, 1]).unwrap());
    let Value::Tensor(output) = block_on(super::super::super::cov_builtin(
        left,
        crate::builtins::common::test_support::builtin_arguments(vec![right]),
    ))
    .unwrap() else {
        panic!("expected paired covariance tensor");
    };
    assert_eq!(output.shape(), &[2, 2]);
    assert_eq!(output.materialize_f64(), vec![1.0, 2.0, 2.0, 4.0]);
}
