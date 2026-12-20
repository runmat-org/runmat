use super::*;
use crate::execution::{CpuCooperationBudget, CpuCooperationPolicy, ExecutionServiceError};
use futures::task::noop_waker;
use runmat_value::{ComplexStorage, ComplexTensor, Tensor};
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
fn waypoint_values_keep_complex_order_and_exact_integer_boundary() {
    let mut cooperation =
        QuadratureCooperation::new(super::super::QuadratureIdentity::Integral, None);
    let complex = ComplexTensor::from_complex_storage(
        ComplexStorage::F64(vec![(1.0, 1.0), (2.0, -1.0)].into()),
        vec![1, 2],
    )
    .unwrap();
    assert_eq!(
        futures::executor::block_on(decode(&Value::ComplexTensor(complex), &mut cooperation))
            .unwrap(),
        vec![Complex::new(1.0, 1.0), Complex::new(2.0, -1.0)]
    );
    let wide = Tensor::new_integer(
        runmat_value::IntegerStorage::U64(vec![9_007_199_254_740_993]),
        vec![1, 1],
    )
    .unwrap();
    assert!(futures::executor::block_on(decode(&Value::Tensor(wide), &mut cooperation)).is_err());
}

#[test]
fn large_host_waypoint_decode_releases_pending_turn_on_abandonment() {
    let source = runmat_execution::cancellation::CancellationSource::new();
    let dropped = Rc::new(Cell::new(false));
    let witness = dropped.clone();
    let budget = CpuCooperationBudget::with_test_turn(
        CpuCooperationPolicy::WorkQuantum(NonZeroU64::new(1).unwrap()),
        source.token(),
        move || Box::pin(PendingTurn(witness.clone())),
    );
    let mut cooperation =
        QuadratureCooperation::with_budget(super::super::QuadratureIdentity::Integral, budget);
    let host =
        Value::Tensor(Tensor::new(vec![0.5; WAYPOINT_CHUNK], vec![1, WAYPOINT_CHUNK]).unwrap());
    let mut decode_future = Box::pin(decode(&host, &mut cooperation));
    let waker = noop_waker();
    let mut context = Context::from_waker(&waker);
    assert!(decode_future.as_mut().poll(&mut context).is_pending());
    drop(decode_future);
    assert!(dropped.get());
    assert!(!source.token().is_cancelled());
}
