use super::*;
use crate::builtins::math::linalg::ops::linear_operator::LinearOperator;
use crate::execution::RuntimeExecutionService;
use runmat_value::{SparseTensor, Tensor, Value};
use std::rc::Rc;

#[test]
fn owned_sparse_preconditioner_reuse_and_typed_failure_boundary() {
    use crate::builtins::math::linalg::ops::sparse_factor::ManagedSparseLuError;
    use crate::context::host_allocation::HostAllocationError;
    let runtime = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    let coefficient = Value::SparseTensor(
        SparseTensor::new(2, 2, vec![0, 1, 3], vec![1, 0, 1], vec![1., 2., 3.]).unwrap(),
    );
    let mut factor = futures::executor::block_on(PreparedMatrixFactor::<f64>::prepare(
        &coefficient,
        2,
        Some(&runtime),
    ))
    .unwrap();
    for (input, expected) in [([10., 19.], [4., 5.]), ([-2., -1.], [2., -1.])] {
        let mut output = [0.; 2];
        futures::executor::block_on(factor.solve_into(&input, &mut output, Some(&runtime)))
            .unwrap();
        for (actual, expected) in output.into_iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-12);
        }
    }
    let error =
        futures::executor::block_on(factor.solve_into(&[1., 1.], &mut [0.; 2], None)).unwrap_err();
    assert!(matches!(
        error,
        MatrixFactorError::Admission(HostAllocationError::MissingManagedOwner)
    ));
    assert!(
        !error.numerical_failure(),
        "missing authority must not become flag 2"
    );
    let singular = Value::SparseTensor(
        SparseTensor::new(2, 2, vec![0, 2, 4], vec![0, 1, 0, 1], vec![1.; 4]).unwrap(),
    );
    let error = match futures::executor::block_on(PreparedMatrixFactor::<f64>::prepare(
        &singular,
        2,
        Some(&runtime),
    )) {
        Err(error) => error,
        Ok(_) => panic!("singular factor cannot publish"),
    };
    assert!(matches!(
        error,
        MatrixFactorError::ManagedSparse(ManagedSparseLuError::Singular { .. })
    ));
    assert!(
        error.numerical_failure(),
        "typed numerical failure retains flag 2 disposition"
    );
    for error in [
        MatrixFactorError::ManagedSparse(ManagedSparseLuError::Admission(
            HostAllocationError::StaleAuthority,
        )),
        MatrixFactorError::ManagedSparse(ManagedSparseLuError::Execution(
            crate::execution::ExecutionServiceError::Cancelled,
        )),
    ] {
        assert!(
            !error.numerical_failure(),
            "operational failures remain terminal"
        );
    }
}

#[test]
fn two_explicit_triangular_factors_feed_one_async_recurrence() {
    let runtime = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    let coefficient = Value::Tensor(Tensor::new(vec![4.0], vec![1, 1]).unwrap());
    let factor = Value::Tensor(Tensor::new(vec![2.0], vec![1, 1]).unwrap());
    let LinearOperator::RealF64(coefficient) =
        LinearOperator::borrow_with_context(&coefficient, &runtime).unwrap()
    else {
        panic!("double coefficient");
    };
    let first = futures::executor::block_on(PreparedMatrixFactor::<f64>::prepare(
        &factor,
        1,
        Some(&runtime),
    ))
    .unwrap();
    let second = futures::executor::block_on(PreparedMatrixFactor::<f64>::prepare(
        &factor,
        1,
        Some(&runtime),
    ))
    .unwrap();
    let mut x = [0.0];
    let mut best = [0.0];
    let mut residual = [0.0];
    let mut direction = [0.0];
    let mut product = [0.0];
    let mut history = [0.0; 2];
    let mut operation = [0.0];
    let routes: Operations<'_, f64, NoCallable> = Operations::new(
        Coefficient::matrix(coefficient),
        Some(Preconditioner::matrix(first)),
        Some(Preconditioner::matrix(second)),
    );
    let outcome = futures::executor::block_on(routes.solve(
        PcgSolveInput {
            rhs: &[8.0],
            initial: None,
            tolerance: 1e-12,
            maximum_iterations: 1,
            work: super::super::kernel::PcgWork {
                x: &mut x,
                best: &mut best,
                residual: &mut residual,
                direction: &mut direction,
                intermediate: Some(&mut product),
                residual_norms: &mut history,
                coefficients: None,
            },
            operation_scratch: &mut operation,
        },
        &runtime,
        None,
    ))
    .unwrap();
    assert_eq!(outcome.flag, 0);
    assert_eq!(x, [2.0]);

    // A nontriangular CSC factor must use one prepared general solve,
    // retaining its actual sparse fill across both applications.
    let coefficient = Value::Tensor(Tensor::new(vec![2.0, 1.0, 1.0, 2.0], vec![2, 2]).unwrap());
    let factor = Value::SparseTensor(
        SparseTensor::new(
            2,
            2,
            vec![0, 2, 4],
            vec![0, 1, 0, 1],
            vec![2.0, 1.0, 1.0, 2.0],
        )
        .unwrap(),
    );
    let LinearOperator::RealF64(coefficient) =
        LinearOperator::borrow_with_context(&coefficient, &runtime).unwrap()
    else {
        panic!("double coefficient");
    };
    let first = futures::executor::block_on(PreparedMatrixFactor::<f64>::prepare(
        &factor,
        2,
        Some(&runtime),
    ))
    .unwrap();
    let second = futures::executor::block_on(PreparedMatrixFactor::<f64>::prepare(
        &factor,
        2,
        Some(&runtime),
    ))
    .unwrap();
    let mut x = [0.0; 2];
    let mut best = [0.0; 2];
    let mut residual = [0.0; 2];
    let mut direction = [0.0; 2];
    let mut intermediate = [0.0; 2];
    let mut history = [0.0; 2];
    let mut operation = [0.0; 2];
    let routes: Operations<'_, f64, NoCallable> = Operations::new(
        Coefficient::matrix(coefficient),
        Some(Preconditioner::matrix(first)),
        Some(Preconditioner::matrix(second)),
    );
    let outcome = futures::executor::block_on(routes.solve(
        PcgSolveInput {
            rhs: &[3.0, 3.0],
            initial: None,
            tolerance: 1e-12,
            maximum_iterations: 1,
            work: super::super::kernel::PcgWork {
                x: &mut x,
                best: &mut best,
                residual: &mut residual,
                direction: &mut direction,
                intermediate: Some(&mut intermediate),
                residual_norms: &mut history,
                coefficients: None,
            },
            operation_scratch: &mut operation,
        },
        &runtime,
        None,
    ))
    .unwrap();
    assert_eq!(outcome.flag, 0);
    for value in x {
        assert!((value - 1.0).abs() < 1e-12);
    }
}
