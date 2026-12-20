use super::*;
use crate::execution::{CpuCooperationBudget, CpuCooperationPolicy};
use runmat_execution::cancellation::CancellationSource;
use runmat_execution::CancellationReason;
use std::cell::Cell;
use std::num::NonZeroU64;
use std::rc::Rc;

#[test]
fn zero_whisker_keeps_extreme_outlier_when_iqr_overflows() {
    let max = f64::MAX;
    let stats = futures::executor::block_on(stats_for_values_cooperative(
        "A".into(),
        vec![-0.8 * max, -0.8 * max, 0.8 * max, 0.8 * max, max],
        0.0,
        &mut super::super::cooperation::BoxplotCooperation::new(None),
    ))
    .unwrap();
    assert_eq!(stats.q1, -0.8 * max);
    assert_eq!(stats.q3, 0.8 * max);
    assert_eq!(stats.outliers, vec![max]);
}

#[test]
fn host_allocation_failure_is_internal_and_retains_original_cause() {
    let mut values: Vec<u8> = Vec::new();
    let cause = values.try_reserve(usize::MAX).unwrap_err();
    let error = allocation_failure("boxplot: sample statistics exceed available memory", cause);
    assert_eq!(error.identifier(), BOXPLOT_ERROR_INTERNAL.identifier);
    assert!(error.source.is_some());
}

#[test]
fn cancellation_during_stable_sample_sort_prevents_statistics_publication() {
    let source = Rc::new(CancellationSource::new());
    let turns = Rc::new(Cell::new(0));
    let cancel_on_turn = source.clone();
    let counted = turns.clone();
    let budget = CpuCooperationBudget::with_test_turn(
        CpuCooperationPolicy::WorkQuantum(NonZeroU64::new(1).unwrap()),
        source.token(),
        move || {
            counted.set(counted.get() + 1);
            if counted.get() == 602 {
                cancel_on_turn.cancel(CancellationReason::User);
            }
            Box::pin(async { Ok(()) })
        },
    );
    let mut cooperation = super::super::cooperation::BoxplotCooperation::with_budget(budget);
    let values = (0..600).rev().map(f64::from).collect();
    let error = futures::executor::block_on(stats_for_values_cooperative(
        "A".into(),
        values,
        1.5,
        &mut cooperation,
    ))
    .expect_err("cancellation in the sort must not yield a partial box");
    assert_eq!(turns.get(), 602);
    assert_eq!(error.identifier(), Some("RunMat:Cancelled"));
}
