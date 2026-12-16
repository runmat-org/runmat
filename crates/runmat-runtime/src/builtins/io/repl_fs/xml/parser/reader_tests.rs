use super::*;
use crate::execution::{CpuCooperationBudget, CpuCooperationPolicy, ExecutionServiceError};
use runmat_execution::cancellation::CancellationSource;
use std::num::NonZeroU64;
use std::task::Poll;

#[test]
#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
fn failed_refill_retains_the_original_execution_cause_without_replaying() {
    let original = crate::runtime_error::RuntimeErrorOwner::new(
        crate::build_runtime_error("selected failure")
            .with_identifier("RunMat:Fixture:SelectedFailure")
            .build(),
    );
    for expected in [
        ExecutionServiceError::WorkerLost("fixture".into()),
        ExecutionServiceError::LocalizedRuntimeFailure(original),
    ] {
        let failure = expected.clone();
        let turns = std::rc::Rc::new(std::cell::Cell::new(0));
        let observed = turns.clone();
        let source = CancellationSource::new();
        let budget = CpuCooperationBudget::with_test_turn(
            CpuCooperationPolicy::WorkQuantum(NonZeroU64::new(1).unwrap()),
            source.token(),
            move || {
                observed.set(observed.get() + 1);
                let failure = failure.clone();
                Box::pin(async move { Err(failure) })
            },
        );
        let owner = std::rc::Rc::new(std::cell::RefCell::new(Some(budget)));
        let bytes = vec![b'x'; SOURCE_CHUNK * 2];
        let mut reader = CooperativeXmlBuf::new(&bytes, Some(owner.clone()));
        let waker = futures::task::noop_waker();
        let mut cx = Context::from_waker(&waker);
        assert!(matches!(
            Pin::new(&mut reader).poll_fill_buf(&mut cx),
            Poll::Ready(Ok(chunk)) if chunk.len() == SOURCE_CHUNK
        ));
        Pin::new(&mut reader).consume(SOURCE_CHUNK);
        for _ in 0..2 {
            assert!(matches!(
                Pin::new(&mut reader).poll_fill_buf(&mut cx),
                Poll::Ready(Err(error)) if error.get_ref().is_some_and(|cause| cause.is::<XmlCheckpointFailed>())
            ));
        }
        assert_eq!(turns.get(), 1);
        assert!(owner.borrow().is_some(), "failed turn returns its budget");
        assert_eq!(reader.take_execution_error(), Some(expected));
        assert!(reader.take_execution_error().is_none());
    }
}

#[test]
#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
fn dropping_a_pending_refill_returns_the_one_budget_to_its_owner() {
    let source = CancellationSource::new();
    let budget = CpuCooperationBudget::with_test_turn(
        CpuCooperationPolicy::WorkQuantum(NonZeroU64::new(1).unwrap()),
        source.token(),
        || {
            Box::pin(async {
                futures::future::pending::<Result<(), ExecutionServiceError>>().await
            })
        },
    );
    let owner = std::rc::Rc::new(std::cell::RefCell::new(Some(budget)));
    let bytes = vec![b'x'; SOURCE_CHUNK * 2];
    let mut reader = CooperativeXmlBuf::new(&bytes, Some(owner.clone()));
    let waker = futures::task::noop_waker();
    let mut cx = Context::from_waker(&waker);
    let first = Pin::new(&mut reader).poll_fill_buf(&mut cx);
    assert!(matches!(first, Poll::Ready(Ok(chunk)) if chunk.len() == SOURCE_CHUNK));
    Pin::new(&mut reader).consume(SOURCE_CHUNK);
    assert!(matches!(
        Pin::new(&mut reader).poll_fill_buf(&mut cx),
        Poll::Pending
    ));
    assert!(owner.borrow().is_none(), "pending turn owns the budget");
    drop(reader);
    assert!(owner.borrow().is_some(), "drop restores the budget");
}
