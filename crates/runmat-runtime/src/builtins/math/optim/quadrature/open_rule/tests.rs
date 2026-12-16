use super::*;
use crate::build_runtime_error;
use crate::builtins::math::optim::quadrature::QuadratureArithmeticError;
use crate::RuntimeError;
use futures::task::noop_waker;
use std::cell::Cell;
use std::future::Future;
use std::pin::Pin;
use std::rc::Rc;
use std::sync::Arc;
use std::task::{Context, Poll};

struct CancellingSine {
    max_evaluations: usize,
    calls: usize,
    charged: u64,
}

impl QuadratureEvaluator for CancellingSine {
    type Sample = f64;

    async fn checkpoint(&mut self) -> BuiltinResult<()> {
        Ok(())
    }

    async fn charge(&mut self, units: u64) -> BuiltinResult<()> {
        self.charged += units;
        Ok(())
    }

    async fn evaluate(&mut self, x: f64) -> BuiltinResult<f64> {
        self.calls += 1;
        // Three periods have an analytic zero integral on [0,1], but
        // each half-span has a nonzero integral and the initial embedded
        // rule does not satisfy the requested global tolerance.
        Ok(1.0e5 * (6.0 * std::f64::consts::PI * x).sin())
    }

    fn midpoint(&self, a: f64, b: f64) -> f64 {
        super::super::midpoint(a, b)
    }

    fn tolerances(&self) -> (f64, f64) {
        (1.0e-3, 1.0)
    }

    fn max_evaluations(&self) -> usize {
        self.max_evaluations
    }

    fn max_depth(&self) -> usize {
        30
    }

    fn evaluation_limit_error(&self) -> RuntimeError {
        build_runtime_error("open mesh evaluation limit").build()
    }

    fn convergence_error(&self) -> RuntimeError {
        build_runtime_error("open mesh did not converge").build()
    }

    fn nonrepresentable_error(&self) -> RuntimeError {
        build_runtime_error("open mesh estimate is nonrepresentable").build()
    }

    fn arithmetic_error(&self, error: QuadratureArithmeticError) -> RuntimeError {
        build_runtime_error(format!("open mesh arithmetic: {error:?}")).build()
    }
}

#[test]
fn cancelling_waypoint_segments_use_one_global_error_budget() {
    let segments = [
        OpenSegment {
            a: 0.0,
            b: 0.5,
            domain: OpenDomain::Finite,
        },
        OpenSegment {
            a: 0.5,
            b: 1.0,
            domain: OpenDomain::Finite,
        },
    ];
    let mut insufficient = CancellingSine {
        max_evaluations: 30,
        calls: 0,
        charged: 0,
    };
    let error = futures::executor::block_on(integrate_open(&mut insufficient, &segments))
        .expect_err("canceling segments need global refinement");
    assert!(error.message().contains("evaluation limit"));
    assert_eq!(insufficient.calls, 30);
    assert!(insufficient.charged >= insufficient.calls as u64 * 2);

    let mut enough = CancellingSine {
        max_evaluations: 2000,
        calls: 0,
        charged: 0,
    };
    let value = futures::executor::block_on(integrate_open(&mut enough, &segments))
        .expect("global mesh refines canceling intervals")
        .to_f64()
        .expect("finite result");
    assert!(value.abs() < 1.0e-4);
    assert!(enough.calls > 30);
}

#[test]
fn exhausted_large_interval_does_not_prevent_another_refinement() {
    let interval = |a, b, depth, error: f64| OpenInterval {
        segment: OpenSegment {
            a,
            b,
            domain: OpenDomain::Finite,
        },
        result: ScaledEstimate::from_f64(0.0),
        error: ScaledEstimate::from_f64(error),
        magnitude: ScaledEstimate::from_f64(error),
        depth,
    };
    let exhausted = interval(0.0, 0.5, 0, 10.0);
    let available = interval(0.5, 1.0, 1, 1.0);
    let evaluator = CancellingSine {
        max_evaluations: 100,
        calls: 0,
        charged: 0,
    };
    assert!(!<KronrodRule as MeshRule<CancellingSine>>::can_refine(
        &evaluator, &exhausted
    ));
    assert!(<KronrodRule as MeshRule<CancellingSine>>::can_refine(
        &evaluator, &available
    ));
}

struct ArrayWork {
    charged: Rc<Cell<u64>>,
    large_first: bool,
    components: usize,
    pending_at: Option<u64>,
    pending_dropped: Rc<Cell<bool>>,
}

impl ArrayWork {
    fn new(components: usize, large_first: bool, pending_at: Option<u64>) -> Self {
        Self {
            charged: Rc::new(Cell::new(0)),
            large_first,
            components,
            pending_at,
            pending_dropped: Rc::new(Cell::new(false)),
        }
    }
}

struct PendingCharge(Rc<Cell<bool>>);

impl Future for PendingCharge {
    type Output = BuiltinResult<()>;

    fn poll(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<Self::Output> {
        Poll::Pending
    }
}

impl Drop for PendingCharge {
    fn drop(&mut self) {
        self.0.set(true);
    }
}

impl QuadratureEvaluator for ArrayWork {
    type Sample = Arc<Vec<f64>>;

    async fn checkpoint(&mut self) -> BuiltinResult<()> {
        Ok(())
    }

    async fn charge(&mut self, units: u64) -> BuiltinResult<()> {
        let charged = self.charged.get() + units;
        self.charged.set(charged);
        if self.pending_at == Some(charged) {
            PendingCharge(self.pending_dropped.clone()).await?;
        }
        Ok(())
    }

    async fn evaluate(&mut self, x: f64) -> BuiltinResult<Self::Sample> {
        let mut values = vec![x; self.components];
        if self.large_first {
            values[0] = 1.0e300 * x;
        }
        if self.components > 1 {
            values[1] = x * x;
        }
        Ok(Arc::new(values))
    }

    fn midpoint(&self, a: f64, b: f64) -> f64 {
        super::super::midpoint(a, b)
    }

    fn tolerances(&self) -> (f64, f64) {
        (1.0e-8, 0.0)
    }

    fn max_evaluations(&self) -> usize {
        15
    }

    fn max_depth(&self) -> usize {
        1
    }

    fn evaluation_limit_error(&self) -> RuntimeError {
        build_runtime_error("array evaluation limit").build()
    }

    fn convergence_error(&self) -> RuntimeError {
        build_runtime_error("array convergence failure").build()
    }

    fn nonrepresentable_error(&self) -> RuntimeError {
        build_runtime_error("array nonrepresentable result").build()
    }

    fn arithmetic_error(&self, error: QuadratureArithmeticError) -> RuntimeError {
        build_runtime_error(format!("array arithmetic: {error:?}")).build()
    }
}

#[test]
fn array_weighted_rule_charges_every_coefficient_product() {
    let mut evaluator = ArrayWork::new(2, false, None);
    let estimate = futures::executor::block_on(evaluate_interval(
        &mut evaluator,
        OpenDomain::Finite,
        0.0,
        1.0,
    ))
    .expect("array open rule");
    assert_eq!(estimate.result.0.len(), 2);
    // Two weighted passes (Kronrod and Gauss), each with 15 terms for
    // both components. Additional estimate algebra can charge more.
    assert!(evaluator.charged.get() >= 2 * 15 * 2);
}

#[test]
fn array_error_bounds_are_componentwise_at_extreme_scale() {
    let mut evaluator = ArrayWork::new(2, true, None);
    let estimate = futures::executor::block_on(evaluate_interval(
        &mut evaluator,
        OpenDomain::Finite,
        0.0,
        1.0,
    ))
    .expect("scaled componentwise open rule");
    assert!(estimate.error.0[0].to_f64().expect("large bound") > 1.0e285);
    assert!(estimate.error.0[1].to_f64().expect("ordinary bound") < 1.0e-10);
}

#[test]
fn array_rule_can_suspend_and_drop_after_bounded_actual_coefficient_work() {
    for pending_at in [4096, 2 * 15 * 5000 + 4096] {
        let mut evaluator = ArrayWork::new(5000, false, Some(pending_at));
        let charged = evaluator.charged.clone();
        let dropped = evaluator.pending_dropped.clone();
        let mut invocation = Box::pin(evaluate_interval(
            &mut evaluator,
            OpenDomain::Finite,
            0.0,
            1.0,
        ));
        let waker = noop_waker();
        assert!(invocation
            .as_mut()
            .poll(&mut Context::from_waker(&waker))
            .is_pending());
        assert_eq!(charged.get(), pending_at);
        assert!(!dropped.get());
        drop(invocation);
        assert!(dropped.get());
    }
}
