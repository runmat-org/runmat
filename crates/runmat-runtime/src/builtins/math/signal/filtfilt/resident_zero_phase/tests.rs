use super::*;
use crate::execution::{CpuCooperationBudget, CpuCooperationPolicy};
use runmat_execution::cancellation::CancellationSource;
use std::cell::Cell;
use std::future::Future;
use std::num::NonZeroU64;
use std::rc::Rc;
use std::task::{Context, Poll, Waker};

struct PendingTurn(Rc<Cell<usize>>);
impl Drop for PendingTurn {
    fn drop(&mut self) {
        self.0.set(self.0.get() + 1);
    }
}

#[test]
fn dropped_pending_index_preparation_retains_no_unfinished_work() {
    let cancelled = CancellationSource::new();
    let dropped = Rc::new(Cell::new(0));
    let dropped_for_turn = dropped.clone();
    let budget = CpuCooperationBudget::with_test_turn(
        CpuCooperationPolicy::WorkQuantum(NonZeroU64::new(1).unwrap()),
        cancelled.token(),
        move || {
            let marker = PendingTurn(dropped_for_turn.clone());
            Box::pin(async move {
                std::future::pending::<()>().await;
                drop(marker);
                Ok(())
            })
        },
    );
    let mut cooperation = SignalCooperation::with_budget(budget, BUILTIN_NAME);
    let mut future = Box::pin(prepare_indices([5000, 1], 2, 0, 3, &mut cooperation));
    let mut context = Context::from_waker(Waker::noop());
    assert!(matches!(future.as_mut().poll(&mut context), Poll::Pending));
    assert_eq!(dropped.get(), 0);
    drop(future);
    assert_eq!(dropped.get(), 1);
}
