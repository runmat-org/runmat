use super::*;
use runmat_value::Tensor;

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn combvec_preserves_dense_host_rank_boundaries() {
    let scalar = Value::Tensor(Tensor::new(vec![7.0], Vec::new()).unwrap());
    let error = futures::executor::block_on(combvec_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![scalar]),
    ))
    .expect_err("rank-zero tensor has no matrix columns");
    assert!(error
        .message()
        .contains("input 1 must have at least one column"));

    let row = Value::Tensor(Tensor::new(vec![1.0, 2.0], vec![2]).unwrap());
    let other = Value::Tensor(Tensor::new(vec![10.0, 20.0], vec![1, 2]).unwrap());
    let Value::Tensor(output) = futures::executor::block_on(combvec_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![row, other]),
    ))
    .unwrap() else {
        panic!("expected output matrix");
    };
    assert_eq!(output.shape(), [2, 4]);
    assert_eq!(
        output.materialize_f64(),
        vec![1.0, 10.0, 2.0, 10.0, 1.0, 20.0, 2.0, 20.0]
    );
    let Value::Tensor(scalar_output) = futures::executor::block_on(combvec_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![Value::Num(7.0)]),
    ))
    .unwrap() else {
        panic!("expected scalar output matrix");
    };
    assert_eq!(scalar_output.shape(), [1, 1]);
    assert_eq!(scalar_output.materialize_f64(), vec![7.0]);
}
