use super::*;
use futures::executor::block_on;

struct ScanOnly;
impl LeastSquaresEvaluator for ScanOnly {
    fn residual<'a>(&'a mut self, _: &'a [f64]) -> super::super::ResidualFuture<'a> {
        panic!("a final traversal must not replay the callback")
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn final_traversals_preserve_column_major_publication_gradient_and_sum_order() {
    let result = LeastSquaresResult {
        point_evidence: crate::builtins::math::optim::least_squares::PointEvidence::Evaluated,
        gradient: None,
        cg_iterations: 0,
        jacobian_source:
            crate::builtins::math::optim::least_squares::JacobianSource::FiniteDifference,
        method: super::super::Method::LevenbergMarquardt,
        x: vec![0.0; 2],
        residual: vec![5.0, 6.0],
        jacobian: crate::builtins::math::optim::least_squares::PublishedJacobian::RowMajor(vec![
            1.0, 2.0, 3.0, 4.0,
        ]),
        residual_len: 2,
        variable_len: 2,
        resnorm: 61.0,
        exitflag: 1,
        iterations: 0,
        func_count: 1,
        first_order_optimality: 34.0,
        step_size: 0.0,
        message: String::new(),
    };
    let mut cooperation = ScalarCooperation::new(runmat_builtins::OptimSolver::Lsqnonlin, None);
    assert_eq!(
        block_on(bound_gradient(&result, &mut cooperation)).unwrap(),
        vec![23.0, 34.0]
    );
    let Value::Tensor(jacobian) =
        block_on(jacobian_value("lsqnonlin", &result, &mut cooperation)).unwrap()
    else {
        panic!("Jacobian is a dense matrix")
    };
    assert_eq!(jacobian.shape(), &[2, 2]);
    assert_eq!(jacobian.as_f64_slice().unwrap(), &[1.0, 3.0, 2.0, 4.0]);
    assert_eq!(
        block_on(first_order_optimality(
            result
                .jacobian
                .row_major()
                .expect("fixture numerical workspace"),
            &result.residual,
            2,
            &mut ScanOnly
        ))
        .unwrap(),
        34.0
    );
    assert!(
        block_on(first_order_optimality(&[f64::NAN], &[1.], 1, &mut ScanOnly))
            .unwrap()
            .is_nan()
    );
    assert!(block_on(residual_norm_inf(&[f64::NAN], None))
        .unwrap()
        .is_nan());
    let mut values = vec![1.0; SCAN_CHUNK + 3];
    values[0] = 1.0e8;
    let expected: f64 = values.iter().map(|value| value * value).sum();
    let actual = block_on(norm2_squared(&values, &mut ScanOnly)).unwrap();
    assert_eq!(
        actual.to_bits(),
        expected.to_bits(),
        "chunk boundaries must not regroup the sum"
    );
    assert_eq!(
        block_on(residual_norm_inf(&[-7.0, 2.0], None)).unwrap(),
        7.0
    );
    assert_eq!(
        block_on(max_abs_difference(
            &[-7.0, 2.0],
            &[1.0, -3.0],
            &mut ScanOnly
        ))
        .unwrap(),
        8.0
    );
}
