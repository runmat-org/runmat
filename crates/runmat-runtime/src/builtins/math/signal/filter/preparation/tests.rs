use super::*;
use crate::execution::{CpuCooperationBudget, CpuCooperationPolicy, ExecutionServiceError};
use futures::executor::block_on;
use runmat_execution::cancellation::CancellationSource;
use runmat_value::LogicalArray;
use std::num::NonZeroU64;

#[test]
fn logical_materialization_preserves_shape_order_and_boolean_values() {
    let logical = LogicalArray::new(vec![2, 0, 1, 0], vec![2, 2]).unwrap();
    let mut cooperation = SignalCooperation::new(None, BUILTIN_NAME);
    let values = block_on(logical_array(&logical, &mut cooperation)).unwrap();
    assert_eq!(
        values,
        [2.0, 0.0, 1.0, 0.0].map(|value| Complex::new(if value == 0.0 { 0.0 } else { 1.0 }, 0.0))
    );
}

#[test]
fn large_operand_preparation_retains_service_cause_and_never_retries_gather() {
    let tensor = Tensor::new(
        vec![1.0; PREPARATION_CHUNK + 1],
        vec![PREPARATION_CHUNK + 1, 1],
    )
    .unwrap();
    let cancellation = CancellationSource::new();
    let budget = CpuCooperationBudget::with_test_turn(
        CpuCooperationPolicy::WorkQuantum(NonZeroU64::new(1).unwrap()),
        cancellation.token(),
        || Box::pin(async { Err(ExecutionServiceError::Infrastructure("turn failed".into())) }),
    );
    let mut cooperation = SignalCooperation::with_budget(budget, BUILTIN_NAME);
    let Err(error) = block_on(real_tensor(&tensor, &mut cooperation)) else {
        panic!("failed cooperation turn must stop preparation")
    };
    assert_eq!(error.context.builtin.as_deref(), Some(BUILTIN_NAME));
    assert_eq!(error.gpu_gather_retry, crate::GpuGatherRetry::Never);
    assert!(
        std::error::Error::source(&error).is_some_and(|cause| cause.is::<ExecutionServiceError>())
    );
}
