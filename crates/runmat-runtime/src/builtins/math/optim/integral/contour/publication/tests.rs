use super::*;
use crate::builtins::math::optim::quadrature::QuadratureIdentity;
use crate::execution::{CpuCooperationBudget, CpuCooperationPolicy, ExecutionServiceError};
use futures::task::noop_waker;
use runmat_execution::cancellation::CancellationSource;
use runmat_execution::CancellationReason;
use std::cell::Cell;
use std::future::Future;
use std::num::NonZeroU64;
use std::pin::Pin;
use std::rc::Rc;
use std::task::{Context, Poll};

struct PendingTurn(Rc<Cell<bool>>);
impl Future for PendingTurn {
    type Output = Result<(), ExecutionServiceError>;
    fn poll(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<Self::Output> {
        Poll::Pending
    }
}
impl Drop for PendingTurn {
    fn drop(&mut self) {
        self.0.set(true);
    }
}

#[test]
fn complex_and_real_publication_retire_pending_turn_on_cancel_or_drop() {
    for complex in [false, true] {
        for zeros in [false, true] {
            for cancel in [false, true] {
                let source = CancellationSource::new();
                let dropped = Rc::new(Cell::new(false));
                let witness = dropped.clone();
                let budget = CpuCooperationBudget::with_test_turn(
                    CpuCooperationPolicy::WorkQuantum(NonZeroU64::new(1).unwrap()),
                    source.token(),
                    move || Box::pin(PendingTurn(witness.clone())),
                );
                let mut cooperation =
                    QuadratureCooperation::with_budget(QuadratureIdentity::Integral, budget);
                let estimates = vec![ScaledComplex::new(1.0, 1.0); COMPONENT_CHUNK + 1];
                let shape = vec![1, estimates.len()];
                let mut operation = Box::pin(async {
                    if zeros {
                        zero(estimates.len(), shape, complex, &mut cooperation).await
                    } else {
                        estimate(&estimates, shape, 1.0, true, complex, &mut cooperation).await
                    }
                });
                let waker = noop_waker();
                let mut context = Context::from_waker(&waker);
                assert!(operation.as_mut().poll(&mut context).is_pending());
                if cancel {
                    source.cancel(CancellationReason::User);
                    let Poll::Ready(Err(error)) = operation.as_mut().poll(&mut context) else {
                        panic!("cancelled publication must not return a value");
                    };
                    assert_eq!(error.identifier(), Some("RunMat:Cancelled"));
                }
                drop(operation);
                assert!(dropped.get());
            }
        }
    }
}
