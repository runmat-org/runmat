use super::*;
use crate::execution::{CpuCooperationBudget, CpuCooperationPolicy};
use runmat_execution::cancellation::CancellationSource;
use runmat_execution::CancellationReason;
use runmat_value::{CellArray, IntValue, LogicalArray};
use std::num::NonZeroU64;
use std::rc::Rc;

#[test]
fn one_typed_scanner_agrees_across_nested_sync_and_cooperative_drivers() {
    let group = Value::Cell(
        CellArray::new(
            vec![
                Value::Cell(
                    CellArray::new(vec![Value::Int(IntValue::U64(u64::MAX))], 1, 1).unwrap(),
                ),
                Value::LogicalArray(LogicalArray::new(vec![1], vec![1, 1]).unwrap()),
            ],
            1,
            2,
        )
        .unwrap(),
    );
    let sync = numeric_roles(&group).unwrap();
    let mut cooperation = super::super::cooperation::BoxplotCooperation::new(None);
    let asynchronous =
        futures::executor::block_on(numeric_roles_cooperative(&group, &mut cooperation)).unwrap();
    assert!(sync.integer && sync.logical);
    assert_eq!(sync.integer, asynchronous.integer);
    assert_eq!(sync.logical, asynchronous.logical);
}

#[test]
fn nested_extension_scan_cancels_before_finishing_a_large_host_cell() {
    let group = Value::Cell(CellArray::new(vec![Value::Bool(false); 1024], 1, 1024).unwrap());
    let source = Rc::new(CancellationSource::new());
    let cancel_on_turn = source.clone();
    let budget = CpuCooperationBudget::with_test_turn(
        CpuCooperationPolicy::WorkQuantum(NonZeroU64::new(1).unwrap()),
        source.token(),
        move || {
            cancel_on_turn.cancel(CancellationReason::User);
            Box::pin(async { Ok(()) })
        },
    );
    let mut cooperation = super::super::cooperation::BoxplotCooperation::with_budget(budget);
    let error = futures::executor::block_on(numeric_roles_cooperative(&group, &mut cooperation))
        .expect_err("cancelled extension scan cannot traverse the rest of the cell");
    assert_eq!(error.identifier(), Some("RunMat:Cancelled"));
}
