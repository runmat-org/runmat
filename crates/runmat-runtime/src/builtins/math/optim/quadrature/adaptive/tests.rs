use super::*;

struct Polynomial {
    evaluations: usize,
    trace_rows: usize,
    limit: usize,
}

impl QuadratureEvaluator for Polynomial {
    type Sample = f64;

    async fn checkpoint(&mut self) -> BuiltinResult<()> {
        Ok(())
    }

    async fn evaluate(&mut self, x: f64) -> BuiltinResult<f64> {
        self.evaluations += 1;
        Ok(x * x)
    }

    fn midpoint(&self, a: f64, b: f64) -> f64 {
        super::super::midpoint(a, b)
    }

    fn tolerances(&self) -> (f64, f64) {
        (1.0e-6, 0.0)
    }

    fn max_evaluations(&self) -> usize {
        self.limit
    }

    fn max_depth(&self) -> usize {
        30
    }

    fn evaluation_limit_error(&self) -> RuntimeError {
        crate::build_runtime_error("evaluation limit").build()
    }

    fn convergence_error(&self) -> RuntimeError {
        crate::build_runtime_error("did not converge").build()
    }

    fn nonrepresentable_error(&self) -> RuntimeError {
        crate::build_runtime_error("nonrepresentable estimate").build()
    }

    fn arithmetic_error(&self, error: QuadratureArithmeticError) -> RuntimeError {
        crate::build_runtime_error(format!("estimate error: {error:?}")).build()
    }

    fn refined(
        &mut self,
        _evals: usize,
        _a: f64,
        _b: f64,
        _estimate: &ScaledEstimate,
        _error: &ScaledEstimate,
    ) -> BuiltinResult<()> {
        self.trace_rows += 1;
        Ok(())
    }
}

#[test]
fn scalar_polynomial_oracle_and_refinement_count() {
    let mut evaluator = Polynomial {
        evaluations: 0,
        trace_rows: 0,
        limit: 5,
    };
    let result = futures::executor::block_on(integrate(&mut evaluator, 0.0, 1.0)).unwrap();
    assert!((result.q - 1.0 / 3.0).abs() < 1.0e-15);
    assert_eq!(result.evaluations, 5);
    assert_eq!(evaluator.evaluations, 5);
    assert_eq!(evaluator.trace_rows, 1);
}

#[test]
fn evaluation_limit_fails_before_additional_callback_effects() {
    let mut evaluator = Polynomial {
        evaluations: 0,
        trace_rows: 0,
        limit: 4,
    };
    let error = futures::executor::block_on(integrate(&mut evaluator, 0.0, 1.0)).unwrap_err();
    assert_eq!(error.message(), "evaluation limit");
    assert_eq!(evaluator.evaluations, 3);
    assert_eq!(evaluator.trace_rows, 0);
}
