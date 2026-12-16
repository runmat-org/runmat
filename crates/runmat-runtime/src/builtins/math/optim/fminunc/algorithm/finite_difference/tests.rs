use super::*;
use futures::executor::block_on;
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};

#[test]
fn refinement_reserves_the_actual_difference_calls_and_never_reevaluates_f0() {
    let runtime = crate::user_functions::test_support::exact_fixture_runtime();
    let _entry = runtime.enter();
    let binding = crate::user_functions::test_support::exact_local_binding(&runtime, 974);
    let _bound = crate::user_functions::test_support::install_bound_forwarder(binding.clone());
    let function =
        crate::user_functions::test_support::exact_local_value("derivative_fixture", binding);
    let calls = Arc::new(AtomicUsize::new(0));
    let base_calls = Arc::new(AtomicUsize::new(0));
    let counted = calls.clone();
    let counted_base = base_calls.clone();
    let _invoker = crate::user_functions::install_semantic_function_invoker(Some(Arc::new(
        move |id, args, requested| {
            assert_eq!(id, 974);
            assert_eq!(requested, 1);
            counted.fetch_add(1, Ordering::SeqCst);
            let Value::Tensor(x) = &args[0] else {
                panic!("vector")
            };
            let x = x.materialize_f64();
            if x == [1.0, 1.0] {
                counted_base.fetch_add(1, Ordering::SeqCst);
            }
            let f = 100.0 * (x[1] - x[0] * x[0]).powi(2) + (1.0 - x[0]).powi(2);
            Box::pin(async move {
                crate::user_functions::test_support::rooted_single_value_sequence(Value::Num(f))
            })
        },
    )))
    .unwrap();
    for budget in [6, 7] {
        calls.store(0, Ordering::SeqCst);
        base_calls.store(0, Ordering::SeqCst);
        let mut cooperation = crate::builtins::math::optim::common::ScalarCooperation::new(
            runmat_builtins::OptimSolver::Fminunc,
            Some(&runtime),
        );
        let mut evaluator =
            ObjectiveEvaluator::new(&function, &[2, 1], false, false, budget, &mut cooperation);
        let mut state = block_on(evaluator.evaluate(&[1.0, 1.0])).unwrap();
        assert!(
            block_on(super::super::vectors::norm_inf(
                &state.grad,
                evaluator.cooperation,
            ))
            .unwrap()
                > DEFAULT_TOL_FUN,
            "forward bias is not a stationary gradient"
        );
        let before = state.grad.clone();
        let refinement = block_on(evaluator.refine_gradient(&mut state)).unwrap();
        if budget == 6 {
            assert!(matches!(refinement, Refinement::BudgetLimit));
            assert_eq!(evaluator.derivatives, DerivativeMode::Forward);
            assert_eq!(state.grad, before);
            assert_eq!(calls.load(Ordering::SeqCst), 3);
        } else {
            assert!(matches!(refinement, Refinement::Updated));
            assert_eq!(evaluator.derivatives, DerivativeMode::Central);
            assert_eq!(evaluator.state_evaluation_cost(2), Some(5));
            assert!(
                block_on(super::super::vectors::norm_inf(
                    &state.grad,
                    evaluator.cooperation,
                ))
                .unwrap()
                    < DEFAULT_TOL_FUN
            );
            assert_eq!(calls.load(Ordering::SeqCst), 7);
        }
        assert_eq!(state.x, [1.0, 1.0]);
        assert_eq!(state.f, 0.0);
        assert_eq!(
            base_calls.load(Ordering::SeqCst),
            1,
            "original f0 stays owned"
        );
        assert_eq!(evaluator.func_count, calls.load(Ordering::SeqCst));
    }
}
