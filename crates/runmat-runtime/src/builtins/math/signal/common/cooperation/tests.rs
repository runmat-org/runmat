use super::*;
use crate::execution::CpuCooperationPolicy;
use runmat_execution::cancellation::CancellationSource;
use runmat_execution::CancellationReason;
use runmat_value::{IntegerStorage, LogicalArray, Tensor};
use std::cell::Cell;
use std::num::NonZeroU64;
use std::rc::Rc;

#[test]
fn integer_boundary_and_waveform_mapper_charge_one_invocation_budget() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let source = CancellationSource::new();
    let turns = Rc::new(Cell::new(0));
    let observed = turns.clone();
    let budget = CpuCooperationBudget::with_test_turn(
        CpuCooperationPolicy::WorkQuantum(NonZeroU64::new(4097).unwrap()),
        source.token(),
        move || {
            observed.set(observed.get() + 1);
            Box::pin(async { Ok(()) })
        },
    );
    let mut cooperation = SignalCooperation::with_budget(budget, "rectpuls");
    let value = Value::Tensor(
        Tensor::new_integer(IntegerStorage::I64(vec![1; 4096]), vec![1, 4096]).unwrap(),
    );
    let prepared = futures::executor::block_on(cooperation.prepare_integer_boundary(
        &value,
        &runmat_builtins::RECTPULS_INTEGER_T_EXTENSION,
        "T",
    ))
    .unwrap();
    assert!(prepared.is_exact());
    assert_eq!(turns.get(), 0);
    futures::executor::block_on(cooperation.completed(1)).unwrap();
    assert_eq!(turns.get(), 1);
    source.cancel(CancellationReason::User);
    let failure = match futures::executor::block_on(cooperation.prepare_integer_boundary(
        &value,
        &runmat_builtins::RECTPULS_INTEGER_T_EXTENSION,
        "T",
    )) {
        Err(error) => error,
        Ok(_) => panic!("same invocation must observe cancellation"),
    };
    assert_eq!(failure.gpu_gather_retry, GpuGatherRetry::Never);
    assert_eq!(failure.identifier(), Some("RunMat:Cancelled"));
    assert!(std::error::Error::source(&failure).is_some());
}

#[test]
fn operational_integer_boundary_keeps_owner_identifier_and_original_cause() {
    use std::error::Error;

    let cooperation = SignalCooperation::new(None, "rectpuls")
        .with_integer_error_descriptor(&runmat_builtins::RECTPULS_ERROR_INTERNAL);
    let cause = build_runtime_error("native integer readback failed")
        .with_source(std::io::Error::other("device failure"))
        .with_gpu_gather_retry(GpuGatherRetry::Never)
        .build();
    let error = cooperation.boundary_operational_error(cause);
    assert_eq!(
        error.identifier(),
        runmat_builtins::RECTPULS_ERROR_INTERNAL.identifier
    );
    assert_eq!(error.context.builtin.as_deref(), Some("rectpuls"));
    assert_eq!(error.gpu_gather_retry(), GpuGatherRetry::Never);
    assert!(error.source().and_then(|source| source.source()).is_some());
}

#[test]
fn logical_sample_conversion_yields_and_observes_active_cancellation() {
    let source = Rc::new(CancellationSource::new());
    let cancel_on_turn = source.clone();
    let turns = Rc::new(Cell::new(0));
    let count = turns.clone();
    let budget = CpuCooperationBudget::with_test_turn(
        CpuCooperationPolicy::WorkQuantum(NonZeroU64::new(4096).unwrap()),
        source.token(),
        move || {
            count.set(count.get() + 1);
            cancel_on_turn.cancel(CancellationReason::User);
            Box::pin(async { Ok(()) })
        },
    );
    let mut cooperation = SignalCooperation::with_budget(budget, "sinc");
    let input = Value::LogicalArray(LogicalArray::new(vec![1; 8192], vec![8192, 1]).unwrap());
    let error = futures::executor::block_on(super::super::waveform_input_tensor(
        input,
        "sinc",
        &mut cooperation,
    ))
    .expect_err("active cancellation stops logical conversion before mapping");
    assert_eq!(turns.get(), 1);
    assert_eq!(error.identifier(), Some("RunMat:Cancelled"));
    assert_eq!(error.gpu_gather_retry(), GpuGatherRetry::Never);
    assert_eq!(
        error.failure_origin,
        crate::runtime_error::RuntimeFailureOrigin::ExecutionControlCancellation
    );
    assert!(std::error::Error::source(&error).is_some());
}
