use super::*;
use crate::execution::CpuCooperationPolicy;
use futures::executor::block_on;
use runmat_execution::cancellation::CancellationSource;
use runmat_execution::CancellationReason;
use std::cell::Cell;
use std::num::NonZeroU64;
use std::rc::Rc;

#[test]
fn parser_work_uses_execution_service_turn_and_propagates_cancellation() {
    let source = CancellationSource::new();
    let budget = CpuCooperationBudget::with_test_turn(
        CpuCooperationPolicy::WorkQuantum(NonZeroU64::new(1).expect("quantum")),
        source.token(),
        || Box::pin(async { Err(ExecutionServiceError::Cancelled) }),
    );
    let mut cooperation = ImportCooperation::with_budget(budget);
    let error = match block_on(text::import_text_data(
        "1 2\n3 4\n",
        None,
        None,
        &mut cooperation,
    )) {
        Ok(_) => panic!("service must cancel during parser work"),
        Err(error) => error,
    };
    assert_eq!(error.identifier(), Some("RunMat:Cancelled"));
}

#[test]
fn cancelled_import_does_not_poll_provider_read() {
    let source = CancellationSource::new();
    let budget = CpuCooperationBudget::with_test_turn(
        CpuCooperationPolicy::NeverYield,
        source.token(),
        || Box::pin(async { Ok(()) }),
    );
    let input = input::ImportInput::capture(PathBuf::from("/absolute-fixture"))
        .expect("absolute path captures provider without CWD");
    let polled = Rc::new(Cell::new(false));
    source.cancel(CancellationReason::User);
    let mut cooperation = ImportCooperation::with_budget(budget);
    let marker = polled.clone();
    let error = block_on(cooperation.await_io(
        async move {
            marker.set(true);
            Ok::<(), std::io::Error>(())
        },
        &input,
    ))
    .expect_err("cancelled before provider polling");
    assert_eq!(error.identifier(), Some("RunMat:Cancelled"));
    assert!(!polled.get());
}
