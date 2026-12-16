use super::*;
use futures::executor::block_on;

#[test]
fn one_output_does_not_invert_unused_hessian() {
    let _outputs = crate::output_count::push_output_count(Some(1)).expect("output-count scope");
    let outcome = MinimizeOutcome {
        x: vec![2.0],
        fval: 0.0,
        grad: vec![0.0],
        hessian: None,
        algorithm: "quasi-newton bfgs",
        iterations: 0,
        func_count: 1,
        exitflag: 1,
        firstorderopt: 0.0,
        stepsize: 0.0,
        message: String::new(),
        termination: TerminationReason::Optimality,
    };
    let options = FminuncOptions {
        tol_x: 1.0e-6,
        tol_fun: 1.0e-6,
        max_iter: 1,
        max_fun_evals: 1,
        display: DisplayMode::Off,
        specify_objective_gradient: false,
        function_tolerance: DEFAULT_TOL_FUN,
        trust_region: None,
        trust_region_fallback: false,
        update: runmat_builtins::OptimQuasiNewtonUpdate::Bfgs,
        objective_limit: -1e20,
        parallel: crate::execution::CallbackParallelMode::Off,
        scaling: Default::default(),
    };
    let mut cooperation = crate::builtins::math::optim::common::ScalarCooperation::new(
        runmat_builtins::OptimSolver::Fminunc,
        None,
    );
    let value = legacy_test_value(
        block_on(finalize(outcome, &[1, 1], true, &options, &mut cooperation)).unwrap(),
    )
    .unwrap();
    assert!(
        matches!(value, Value::OutputList(values) if matches!(values.as_slice(), [Value::Num(number)] if *number == 2.0))
    );
}
