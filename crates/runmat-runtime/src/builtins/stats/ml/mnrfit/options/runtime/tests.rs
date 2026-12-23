use super::*;
use futures::task::noop_waker;
use runmat_execution::cancellation::CancellationSource;
use runmat_execution::CancellationReason;
use runmat_value::{LogicalArray, Tensor};
use std::future::Future;
use std::num::NonZeroU64;
use std::task::{Context, Poll};

#[test]
fn host_weight_conversion_cooperates_before_provider_materialization() {
    for weights in [
        Value::Tensor(Tensor::new(vec![1.0; 20_000], vec![20_000, 1]).expect("host weight vector")),
        Value::LogicalArray(
            LogicalArray::new(vec![1; 20_000], vec![20_000, 1]).expect("host logical weights"),
        ),
    ] {
        let source = CancellationSource::new();
        let runtime = crate::context::RuntimeContext::with_cancellation(
            std::rc::Rc::new(crate::execution::RuntimeExecutionService::new()),
            source.token(),
        );
        let budget = crate::execution::CpuCooperationBudget::with_test_turn(
            crate::execution::CpuCooperationPolicy::WorkQuantum(NonZeroU64::new(1).unwrap()),
            source.token(),
            || Box::pin(std::future::pending()),
        );
        let mut cooperation = FitCooperation::with_budget(&runtime, budget);
        let mut prepared = Box::pin(prepare_values(
            vec![(OptionName::Weights, weights)],
            &mut cooperation,
        ));
        let waker = noop_waker();
        assert!(prepared
            .as_mut()
            .poll(&mut Context::from_waker(&waker))
            .is_pending());
        source.cancel(CancellationReason::User);
        let Poll::Ready(Err(error)) = prepared.as_mut().poll(&mut Context::from_waker(&waker))
        else {
            panic!("cancellation must stop host Weights conversion");
        };
        assert!(error.message().contains("cancelled"));
    }
}
