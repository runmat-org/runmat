use super::*;
use futures::executor::block_on;
use runmat_accelerate_api::{
    test_support::TestAllocationOwner, GpuTensorStorage, HostNumericDataView,
    HostNumericTensorView, NumericElementType, ProviderPrecision,
};
use runmat_value::Value;

#[test]
fn completed_resident_mean_stage_rejects_unsupported_replay() {
    let unsupported = || {
        runmat_accelerate_api::unsupported_provider_operation("fixture rejects a later mean stage")
    };
    let mut progress = ResidentStageProgress::default();
    assert!(matches!(
        progress.observe::<(), _>(ReductionKind::Harmonic, Err(unsupported())),
        Err(Failure::Unsupported)
    ));
    progress
        .observe(ReductionKind::Harmonic, Ok::<(), anyhow::Error>(()))
        .unwrap();
    let Err(Failure::Execution(error)) =
        progress.observe::<(), _>(ReductionKind::Harmonic, Err(unsupported()))
    else {
        panic!("completed mean stage must not replay")
    };
    assert_eq!(error.gpu_gather_retry, crate::GpuGatherRetry::Never);
    assert!(error.source.is_some());
}

#[test]
fn omitted_single_observations_accumulate_in_double_and_publish_single() {
    crate::builtins::common::test_support::with_test_provider(|provider| {
        let samples = [16_777_216.0_f32, 1.0, 1.0, f32::NAN];
        let input = provider
            .upload_numeric(&HostNumericTensorView {
                data: HostNumericDataView::F32(&samples),
                shape: &[4, 1],
                storage: GpuTensorStorage::Real,
            })
            .unwrap();
        provider.reset_telemetry();
        let result = block_on(mean(
            ReductionKind::Harmonic,
            provider,
            &input,
            &input,
            &Axes::Default,
            MissingMode::Omit,
            &mut ResidentStageProgress::default(),
        ))
        .unwrap();
        assert_eq!(
            runmat_accelerate_api::handle_precision(&result),
            Some(ProviderPrecision::F32)
        );
        assert_eq!(provider.telemetry_snapshot().download_bytes, 0);
        assert_eq!(
            crate::builtins::common::test_support::gather(Value::GpuTensor(result))
                .unwrap()
                .materialize_f64(),
            vec![5_592_406.0],
        );
        input.allocation_lease().validate_live().unwrap();
    });
}

#[test]
fn sibling_and_cast_stage_aliases_reject_only_the_returned_reference() {
    let owner = TestAllocationOwner::new();
    let sibling = owner
        .allocate_zeroed(vec![1, 1], NumericElementType::F64, GpuTensorStorage::Real)
        .unwrap();
    let rejected = protect_live_operands(
        ReductionKind::Harmonic,
        sibling.handle.clone(),
        &[&sibling.handle],
        "resident division aliased a live operand",
    );
    assert!(matches!(rejected, Err(Failure::Execution(_))));
    assert_eq!(sibling.probe.retirements(), 0);
    sibling.handle.allocation_lease().validate_live().unwrap();

    let cast_operand = owner
        .allocate_zeroed(vec![1, 1], NumericElementType::F32, GpuTensorStorage::Real)
        .unwrap();
    let rejected = protect_live_operands(
        ReductionKind::Harmonic,
        cast_operand.handle.clone(),
        &[&cast_operand.handle],
        "resident class cast aliased a live operand",
    );
    assert!(matches!(rejected, Err(Failure::Execution(_))));
    assert_eq!(cast_operand.probe.retirements(), 0);
    cast_operand
        .handle
        .allocation_lease()
        .validate_live()
        .unwrap();
}
