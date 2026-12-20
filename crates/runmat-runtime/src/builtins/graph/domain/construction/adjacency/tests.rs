use super::super::super::entrypoints::graph_builtin;
use futures::executor::block_on;
use runmat_value::{Tensor, Value};

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn graph_adjacency_requires_exact_rank_two_geometry() {
    let rank_zero = Tensor::new(vec![0.0], Vec::new()).expect("rank-zero tensor");
    let rank_one = Tensor::new(vec![0.0, 0.0], vec![2]).expect("rank-one tensor");
    for tensor in [rank_zero, rank_one] {
        let error = block_on(graph_builtin(
            crate::builtins::common::test_support::builtin_arguments(vec![Value::Tensor(tensor)]),
        ))
        .expect_err("non-matrix adjacency must be rejected");
        assert_eq!(error.identifier(), Some("RunMat:graph:InvalidArgument"));
        assert!(error.message().contains("adjacency matrix must be square"));
    }

    let matrix = Tensor::new(vec![0.0, 1.0, 1.0, 0.0], vec![2, 2]).expect("two-by-two adjacency");
    block_on(graph_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![Value::Tensor(matrix)]),
    ))
    .expect("rank-two square adjacency remains accepted");
}
