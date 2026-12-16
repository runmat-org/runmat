use super::*;
use futures::executor::block_on;
use futures::task::noop_waker;
use runmat_execution::cancellation::CancellationSource;
use runmat_execution::CancellationReason;
use std::future::Future;
use std::num::NonZeroU64;
use std::task::{Context, Poll};

#[test]
fn long_common_prefixes_keep_exact_order_and_equality() {
    let prefix = "a".repeat(32_768);
    let first = format!("{prefix}x");
    let second = format!("{prefix}y");
    let ordered = block_on(sort_unique_text(
        vec![second.clone(), first.clone(), first.clone()],
        &mut FitCooperation::new(None),
    ))
    .unwrap();
    assert_eq!(ordered, vec![first, second]);
    let unicode = block_on(sort_unique_text(
        vec!["é".into(), "z".into(), "é".into(), "a".into()],
        &mut FitCooperation::new(None),
    ))
    .unwrap();
    assert_eq!(unicode, vec!["a".to_string(), "z".into(), "é".into()]);
    let copied = block_on(clone_text(
        &"é".repeat(16_385),
        &mut FitCooperation::new(None),
    ))
    .unwrap();
    assert_eq!(copied, "é".repeat(16_385));
    assert_eq!(
        block_on(find_text_class(
            &unicode,
            "z",
            &mut FitCooperation::new(None),
        ))
        .unwrap(),
        Some(1)
    );
    assert_eq!(
        block_on(find_text_class(
            &unicode,
            "zz",
            &mut FitCooperation::new(None),
        ))
        .unwrap(),
        None
    );
}

#[test]
fn cancellation_interrupts_a_single_long_text_comparison() {
    let source = CancellationSource::new();
    let runtime = crate::context::RuntimeContext::with_cancellation(
        std::rc::Rc::new(crate::execution::RuntimeExecutionService::new()),
        source.token(),
    );
    let budget = crate::execution::CpuCooperationBudget::with_test_turn(
        crate::execution::CpuCooperationPolicy::WorkQuantum(NonZeroU64::new(16_384).unwrap()),
        source.token(),
        || Box::pin(std::future::pending()),
    );
    let mut cooperation = FitCooperation::with_budget(&runtime, budget);
    let prefix = "a".repeat(32_768);
    let mut ordering = Box::pin(sort_unique_text(
        vec![format!("{prefix}y"), format!("{prefix}x")],
        &mut cooperation,
    ));
    let waker = noop_waker();
    // The first turn is due inside the shared prefix, not before comparison.
    assert!(ordering
        .as_mut()
        .poll(&mut Context::from_waker(&waker))
        .is_pending());
    source.cancel(CancellationReason::User);
    let Poll::Ready(Err(error)) = ordering.as_mut().poll(&mut Context::from_waker(&waker)) else {
        panic!("cancellation must stop the comparison before class publication");
    };
    assert!(error.message().contains("cancelled"));
}
