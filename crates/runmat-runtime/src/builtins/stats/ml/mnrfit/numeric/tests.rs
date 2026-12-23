use super::*;
use futures::task::noop_waker;
use runmat_execution::cancellation::CancellationSource;
use runmat_execution::CancellationReason;
use runmat_value::IntegerStorage;
use std::future::Future;
use std::num::NonZeroU64;
use std::task::{Context, Poll};

#[test]
fn large_host_integer_admission_yields_and_cancels_before_completion() {
    let source = CancellationSource::new();
    let tensor = Tensor::new_integer(IntegerStorage::U64(vec![1; 20_000]), vec![20_000, 1])
        .expect("valid integer predictor");
    let budget = crate::execution::CpuCooperationBudget::with_test_turn(
        crate::execution::CpuCooperationPolicy::WorkQuantum(NonZeroU64::new(1).unwrap()),
        source.token(),
        || Box::pin(std::future::pending()),
    );
    let runtime = crate::context::RuntimeContext::with_cancellation(
        std::rc::Rc::new(crate::execution::RuntimeExecutionService::new()),
        source.token(),
    );
    let mut cooperation = FitCooperation::with_budget(&runtime, budget);
    let mut admission = Box::pin(ensure_exact_integer_tensor(&tensor, "X", &mut cooperation));
    let waker = noop_waker();
    assert!(admission
        .as_mut()
        .poll(&mut Context::from_waker(&waker))
        .is_pending());
    source.cancel(CancellationReason::User);
    let Poll::Ready(Err(error)) = admission.as_mut().poll(&mut Context::from_waker(&waker)) else {
        panic!("cancellation must stop the pending exactness scan");
    };
    assert!(error.message().contains("cancelled"));
}
