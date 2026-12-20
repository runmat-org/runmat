use super::*;
use futures::executor::block_on;
use runmat_value::{IntegerStorage, Value as V};

#[test]
fn registered_solver_checks_requested_outputs_and_invocation_cancellation_first() {
    use runmat_execution::cancellation::CancellationSource;
    use runmat_execution::CancellationReason;
    use std::rc::Rc;
    let source = CancellationSource::new();
    let runtime = crate::context::RuntimeContext::with_cancellation(
        Rc::new(crate::execution::RuntimeExecutionService::new()),
        source.token(),
    );
    source.cancel(CancellationReason::User);
    let args = vec![V::Num(1.0), empty(), empty()];
    let error = block_on(linprog_builtin_registered(
        Some(runtime),
        crate::builtins::common::test_support::builtin_arguments(args),
    ))
    .expect_err("cancelled solver");
    assert_eq!(error.identifier(), Some("RunMat:Cancelled"));
    assert_eq!(error.gpu_gather_retry(), crate::GpuGatherRetry::Never);
    let error = block_on(linprog_builtin_registered(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            V::Num(1.0),
            empty(),
            empty(),
            V::Num(1.0),
        ]),
    ))
    .expect_err("lone nonempty Aeq remains a grammar failure");
    assert_eq!(
        error.identifier(),
        LINPROG_ERROR_INVALID_ARGUMENT.identifier
    );
    assert!(error.message().contains("Aeq requires a matching beq"));
    let _outputs = crate::output_count::push_output_count(Some(6)).expect("output-count scope");
    let error = block_on(linprog_builtin_registered(
        None,
        crate::builtins::common::test_support::builtin_arguments(Vec::new()),
    ))
    .expect_err("output preflight before argument parsing");
    assert_eq!(
        error.identifier(),
        LINPROG_ERROR_INVALID_ARGUMENT.identifier
    );
}

#[test]
fn sparse_model_observes_budget_cancellation_without_solver_replay() {
    use crate::execution::{CpuCooperationBudget, CpuCooperationPolicy};
    use runmat_execution::cancellation::CancellationSource;
    use runmat_execution::CancellationReason;
    use std::{num::NonZeroU64, rc::Rc};
    let source = Rc::new(CancellationSource::new());
    let cancelled = source.clone();
    let budget = CpuCooperationBudget::with_test_turn(
        CpuCooperationPolicy::WorkQuantum(NonZeroU64::new(1).unwrap()),
        source.token(),
        move || {
            cancelled.cancel(CancellationReason::User);
            Box::pin(async { Ok(()) })
        },
    );
    let mut cooperation = ScalarCooperation::with_builtin_budget(
        runmat_builtins::LINPROG_CATALOG_ENTRY.identity,
        budget,
    );
    let problem = LinearProgram {
        f: vec![1.0],
        a_ineq: MatrixInput::from(&[[-1.0]]),
        b_ineq: vec![0.0],
        a_eq: MatrixInput::zeros((0, 1)),
        b_eq: Vec::new(),
        lb: vec![f64::NEG_INFINITY],
        ub: vec![f64::INFINITY],
    };
    let error = block_on(solve_linprog(
        problem,
        &mut cooperation,
        &mut options::Controls::default(),
        compiled::Products::Primal,
    ))
    .err()
    .expect("cancellation at numerical boundary");
    assert_eq!(error.identifier(), Some("RunMat:Cancelled"));
    assert_eq!(error.gpu_gather_retry(), crate::GpuGatherRetry::Never);
    assert!(error.source.is_some());
}

fn tensor(data: Vec<f64>, rows: usize, cols: usize) -> V {
    V::Tensor(Tensor::new(data, vec![rows, cols]).unwrap())
}

fn empty() -> V {
    V::Tensor(Tensor::zeros(vec![0, 0]))
}

#[test]
fn numeric_inputs_read_exact_typed_integer_storage() {
    let vector = Tensor::new_integer(IntegerStorage::I64(vec![-7, 3]), vec![2, 1]).expect("vector");
    assert_eq!(
        block_on(numeric_vector("f", V::Tensor(vector), FiniteMode::Finite)).unwrap(),
        vec![-7.0, 3.0]
    );
}

fn run(f: V, a: V, b: V, rest: Vec<V>, outputs: usize) -> Vec<V> {
    let _guard = crate::output_count::push_output_count(Some(outputs)).expect("output-count scope");
    let value = block_on(linprog_builtin(f, a, b, rest)).expect("linprog");
    match value {
        V::OutputList(values) => values
            .try_into_owned()
            .expect("unique output list")
            .try_into_unbounded_vec()
            .expect("unbounded output list"),
        other => vec![other],
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn public_invocation_accepts_rank_zero_and_rank_one_objective_vectors() {
    for shape in [vec![], vec![1]] {
        let objective = V::Tensor(Tensor::new(vec![1.0], shape).expect("objective"));
        let output = block_on(linprog_builtin(
            objective,
            empty(),
            empty(),
            vec![empty(), empty(), V::Num(0.0), V::Num(1.0)],
        ))
        .expect("bounded scalar linear program");
        let V::Tensor(solution) = output else {
            panic!("expected solution tensor");
        };
        assert_eq!(solution.shape(), &[1, 1]);
        assert!(solution.materialize_f64()[0].abs() < 1e-7);
    }
}

#[test]
fn solves_bounded_feasible_problem() {
    let outputs = run(
        tensor(vec![-1.0, -2.0], 2, 1),
        tensor(vec![1.0, 1.0], 1, 2),
        V::Num(4.0),
        vec![empty(), empty(), tensor(vec![0.0, 0.0], 2, 1), empty()],
        3,
    );
    match &outputs[0] {
        V::Tensor(x) => {
            assert!((x.materialize_f64()[0] - 0.0).abs() < 1.0e-7, "{x:?}");
            assert!((x.materialize_f64()[1] - 4.0).abs() < 1.0e-7, "{x:?}");
        }
        other => panic!("unexpected x {other:?}"),
    }
    assert!(matches!(&outputs[1], V::Num(fval) if (*fval + 8.0).abs() < 1.0e-7));
    assert!(matches!(&outputs[2], V::Num(flag) if *flag == 1.0));
}

#[test]
fn solves_equality_constrained_problem() {
    let outputs = run(
        tensor(vec![1.0, 2.0], 2, 1),
        empty(),
        empty(),
        vec![
            tensor(vec![1.0, 1.0], 1, 2),
            V::Num(3.0),
            tensor(vec![1.0, 0.0], 2, 1),
            empty(),
        ],
        2,
    );
    match &outputs[0] {
        V::Tensor(x) => {
            assert!((x.materialize_f64()[0] - 3.0).abs() < 1.0e-7, "{x:?}");
            assert!((x.materialize_f64()[1] - 0.0).abs() < 1.0e-7, "{x:?}");
        }
        other => panic!("unexpected x {other:?}"),
    }
    assert!(matches!(&outputs[1], V::Num(fval) if (*fval - 3.0).abs() < 1.0e-7));
}

#[test]
fn reports_infeasible_bounds() {
    let outputs = run(
        V::Num(1.0),
        empty(),
        empty(),
        vec![empty(), empty(), V::Num(2.0), V::Num(1.0)],
        4,
    );
    assert!(matches!(&outputs[0], V::Tensor(t) if t.materialize_f64().is_empty()));
    assert!(matches!(&outputs[1], V::Tensor(t) if t.materialize_f64().is_empty()));
    assert!(matches!(&outputs[2], V::Num(flag) if *flag == -2.0));
    assert!(matches!(&outputs[3], V::Struct(s) if s.fields.contains_key("message")));
}

/// "-2: No feasible point was found."
/// (https://www.mathworks.com/help/optim/ug/linprog.html, exitflag table.)
/// The Farkas certificates of these problems combine several rows with
/// unequal weights.
#[test]
fn infeasible_row_combinations_report_minus_two() {
    let cases = [
        // x1 + x2 = 3, 0 <= x <= 1.
        (
            tensor(vec![1.0, 1.0], 2, 1),
            empty(),
            empty(),
            vec![
                tensor(vec![1.0, 1.0], 1, 2),
                V::Num(3.0),
                tensor(vec![0.0, 0.0], 2, 1),
                tensor(vec![1.0, 1.0], 2, 1),
            ],
        ),
        // x1 + x2 <= -1, 0 <= x <= 1.
        (
            tensor(vec![1.0, 1.0], 2, 1),
            tensor(vec![1.0, 1.0], 1, 2),
            V::Num(-1.0),
            vec![
                empty(),
                empty(),
                tensor(vec![0.0, 0.0], 2, 1),
                tensor(vec![1.0, 1.0], 2, 1),
            ],
        ),
        // sum(x) = 1, 0 <= x <= 0.2 for four assets.
        (
            tensor(vec![-0.05, -0.1, -0.12, -0.18], 4, 1),
            empty(),
            empty(),
            vec![
                tensor(vec![1.0; 4], 1, 4),
                V::Num(1.0),
                tensor(vec![0.0; 4], 4, 1),
                tensor(vec![0.2; 4], 4, 1),
            ],
        ),
        // 3 x1 + 7 x2 >= 11 with 0 <= x <= 1 (weights 3 and 7).
        (
            tensor(vec![0.0, 0.0], 2, 1),
            tensor(vec![-3.0, -7.0], 1, 2),
            V::Num(-11.0),
            vec![
                empty(),
                empty(),
                tensor(vec![0.0, 0.0], 2, 1),
                tensor(vec![1.0, 1.0], 2, 1),
            ],
        ),
    ];
    for (f, a, b, rest) in cases {
        let outputs = run(f, a, b, rest, 3);
        assert!(
            matches!(&outputs[2], V::Num(flag) if *flag == -2.0),
            "exitflag {:?}",
            outputs[2]
        );
    }
}

#[test]
fn reports_unbounded_problem() {
    let outputs = run(V::Num(-1.0), empty(), empty(), Vec::new(), 3);
    assert!(matches!(&outputs[0], V::Tensor(t) if t.materialize_f64().is_empty()));
    assert!(matches!(&outputs[1], V::Tensor(t) if t.materialize_f64().is_empty()));
    assert!(matches!(&outputs[2], V::Num(flag) if *flag == -3.0));
}

#[test]
fn accepts_empty_optional_placeholders() {
    let outputs = run(
        tensor(vec![1.0, 1.0], 2, 1),
        empty(),
        empty(),
        vec![empty(), empty(), tensor(vec![2.0, 3.0], 2, 1), empty()],
        2,
    );
    match &outputs[0] {
        V::Tensor(x) => {
            assert!((x.materialize_f64()[0] - 2.0).abs() < 1.0e-7, "{x:?}");
            assert!((x.materialize_f64()[1] - 3.0).abs() < 1.0e-7, "{x:?}");
        }
        other => panic!("unexpected x {other:?}"),
    }
    assert!(matches!(&outputs[1], V::Num(fval) if (*fval - 5.0).abs() < 1.0e-7));
}

#[test]
fn solves_one_sided_bound_with_fewer_rows_than_variables() {
    let outputs = run(
        tensor(vec![1.0, 0.0], 2, 1),
        empty(),
        empty(),
        vec![
            empty(),
            empty(),
            tensor(vec![2.0, f64::NEG_INFINITY], 2, 1),
            empty(),
        ],
        3,
    );
    match &outputs[0] {
        V::Tensor(x) => {
            assert!((x.materialize_f64()[0] - 2.0).abs() < 1.0e-7, "{x:?}");
            assert!(x.materialize_f64()[1].abs() < 1.0e-7, "{x:?}");
        }
        other => panic!("unexpected x {other:?}"),
    }
    assert!(matches!(&outputs[1], V::Num(fval) if (*fval - 2.0).abs() < 1.0e-7));
    assert!(matches!(&outputs[2], V::Num(flag) if *flag == 1.0));
}

#[test]
fn optimizes_along_equality_face_when_particular_solution_is_suboptimal() {
    let outputs = run(
        tensor(vec![-1.0, 0.0, 0.0], 3, 1),
        tensor(vec![1.0, 0.0, 0.0], 1, 3),
        V::Num(1.0),
        vec![
            tensor(vec![0.0, 0.0, 1.0], 1, 3),
            V::Num(0.0),
            empty(),
            empty(),
        ],
        3,
    );
    match &outputs[0] {
        V::Tensor(x) => {
            assert!((x.materialize_f64()[0] - 1.0).abs() < 1.0e-7, "{x:?}");
            assert!(x.materialize_f64()[1].abs() < 1.0e-7, "{x:?}");
            assert!(x.materialize_f64()[2].abs() < 1.0e-7, "{x:?}");
        }
        other => panic!("unexpected x {other:?}"),
    }
    assert!(matches!(&outputs[1], V::Num(fval) if (*fval + 1.0).abs() < 1.0e-7));
    assert!(matches!(&outputs[2], V::Num(flag) if *flag == 1.0));
}

#[test]
fn validates_matrix_dimensions() {
    let err = block_on(linprog_builtin(
        tensor(vec![1.0, 1.0], 2, 1),
        tensor(vec![1.0, 1.0, 1.0], 1, 3),
        V::Num(1.0),
        Vec::new(),
    ))
    .unwrap_err();
    assert_eq!(err.identifier(), Some("RunMat:linprog:InvalidInput"));
}

#[test]
fn linprog_typed_integer_roles_are_gated_in_matlab_mode() {
    let _matlab = crate::compatibility::push_runmat_extensions_enabled(false);
    let f = Tensor::new_integer(IntegerStorage::I32(vec![1]), vec![1, 1]).unwrap();
    let error = block_on(linprog_builtin(V::Tensor(f), empty(), empty(), Vec::new()))
        .expect_err("typed f must be gated");
    assert_eq!(
        error.identifier(),
        Some("RunMat:compatibility:LinprogIntegerFExtension")
    );
}

#[test]
fn linprog_runmat_integer_boundary_rejects_lossy_uint64() {
    let _runmat = crate::compatibility::push_runmat_extensions_enabled(true);
    let f =
        Tensor::new_integer(IntegerStorage::U64(vec![9_007_199_254_740_993]), vec![1, 1]).unwrap();
    let error = block_on(linprog_builtin(V::Tensor(f), empty(), empty(), Vec::new()))
        .expect_err("lossy integer boundary must reject");
    assert!(error.message().contains("exactly representable as double"));
}
