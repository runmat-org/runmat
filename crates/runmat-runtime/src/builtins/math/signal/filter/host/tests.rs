use super::*;
use crate::execution::{CpuCooperationBudget, CpuCooperationPolicy, ExecutionServiceError};
use runmat_execution::cancellation::CancellationSource;
use std::cell::Cell;
use std::future::Future;
use std::num::NonZeroU64;
use std::rc::Rc;
use std::task::{Context, Poll, Waker};

fn long_host_args() -> FilterArgs {
    let mut cooperation = SignalCooperation::new(None, BUILTIN_NAME);
    futures::executor::block_on(FilterArgs::parse(
        Value::Tensor(Tensor::new(vec![1.0, 0.0], vec![1, 2]).unwrap()),
        Value::Tensor(Tensor::new(vec![1.0, 0.0], vec![1, 2]).unwrap()),
        Value::Tensor(Tensor::new(vec![1.0; 8192], vec![8192, 1]).unwrap()),
        crate::call::FunctionArgumentView::from_slice(&[]),
        &mut cooperation,
    ))
    .unwrap()
}

#[test]
fn host_filter_keeps_execution_service_failure_and_publishes_nothing() {
    let args = long_host_args();
    let source = CancellationSource::new();
    let budget = CpuCooperationBudget::with_test_turn(
        CpuCooperationPolicy::WorkQuantum(NonZeroU64::new(10_000).unwrap()),
        source.token(),
        || Box::pin(async { Err(ExecutionServiceError::Infrastructure("turn failed".into())) }),
    );
    let mut cooperation = SignalCooperation::with_budget(budget, BUILTIN_NAME);
    let Err(error) = futures::executor::block_on(filter_host(&args, &mut cooperation)) else {
        panic!("failed service turn must stop the host solver before publication")
    };
    assert_eq!(error.context.builtin.as_deref(), Some(BUILTIN_NAME));
    assert_eq!(error.gpu_gather_retry, crate::GpuGatherRetry::Never);
    assert!(
        std::error::Error::source(&error).is_some_and(|cause| cause.is::<ExecutionServiceError>())
    );
}

struct PendingTurn(Rc<Cell<usize>>);

impl Drop for PendingTurn {
    fn drop(&mut self) {
        self.0.set(self.0.get() + 1);
    }
}

#[test]
fn dropping_pending_host_filter_drops_its_turn_without_publishing() {
    let args = long_host_args();
    let source = CancellationSource::new();
    let dropped = Rc::new(Cell::new(0));
    let observed = dropped.clone();
    let budget = CpuCooperationBudget::with_test_turn(
        CpuCooperationPolicy::WorkQuantum(NonZeroU64::new(10_000).unwrap()),
        source.token(),
        move || {
            let marker = PendingTurn(observed.clone());
            Box::pin(async move {
                std::future::pending::<()>().await;
                drop(marker);
                Ok(())
            })
        },
    );
    let mut cooperation = SignalCooperation::with_budget(budget, BUILTIN_NAME);
    let mut future = Box::pin(filter_host(&args, &mut cooperation));
    let mut context = Context::from_waker(Waker::noop());
    assert!(matches!(future.as_mut().poll(&mut context), Poll::Pending));
    assert_eq!(dropped.get(), 0);
    drop(future);
    assert_eq!(dropped.get(), 1);
}
