use super::*;
use crate::builtins::common::test_support::with_test_provider;

#[test]
fn prepared_draw_returns_local_cancellation_before_provider_execution() {
    use runmat_execution::{cancellation::CancellationSource, CancellationReason};
    let source = CancellationSource::new();
    let runtime = crate::context::RuntimeContext::with_cancellation(
        std::rc::Rc::new(crate::execution::RuntimeExecutionService::new()),
        source.token(),
    );
    with_test_provider(|provider| {
        let saved = gpu::snapshot().unwrap();
        let mut prepared = prepare_explicit_random(
            None,
            "rand",
            provider,
            GpuRandomRequest {
                shape: &[2, 1],
                precision: ProviderPrecision::F32,
                storage: GpuTensorStorage::Real,
                distribution: GpuRandomDistribution::Uniform,
                reservation: saved.proposed_subrange(0, 2).unwrap(),
            },
            None,
        )
        .unwrap();
        // Keep the test's unbounded receipt and exercise the same local
        // runtime check used immediately before an admitted dispatch.
        prepared.runtime = Some(&runtime);
        provider.reset_telemetry();
        let before = provider.telemetry_snapshot();
        source.cancel(CancellationReason::User);
        assert!(matches!(
            prepared.execute_classified(),
            Err(PreparedRandomFailure::Cancelled(error))
                if error.identifier().is_some_and(|id| id.ends_with(":Cancelled"))
        ));
        assert_eq!(gpu::snapshot().unwrap(), saved);
        assert_eq!(provider.telemetry_snapshot(), before);
    });
}

#[test]
fn proposed_gpu_random_subranges_do_not_commit_until_the_whole_range_is_admitted() {
    with_test_provider(|provider| {
        let saved = gpu::snapshot().unwrap();
        let request = |offset| GpuRandomRequest {
            shape: &[2, 1],
            precision: ProviderPrecision::F32,
            storage: GpuTensorStorage::Real,
            distribution: GpuRandomDistribution::Uniform,
            reservation: saved.proposed_subrange(offset, 2).unwrap(),
        };
        let abandoned = prepare_explicit_random(None, "rand", provider, request(0), None)
            .expect("read-only admission");
        drop(abandoned);
        assert_eq!(gpu::snapshot().unwrap(), saved);
        let first = prepare_explicit_random(None, "rand", provider, request(0), None).unwrap();
        let second = prepare_explicit_random(None, "rand", provider, request(2), None).unwrap();
        assert_eq!(gpu::snapshot().unwrap(), saved);
        assert_eq!(
            gpu::reserve_if_snapshot(saved, 4, "rand").unwrap(),
            saved.proposed_subrange(0, 4).unwrap()
        );
        for (prepared, offset) in [(first, 0), (second, 2)] {
            let (output, consumed) = prepared.execute();
            assert!(consumed);
            let output = output.unwrap();
            assert_eq!(output.shape(), &[2, 1]);
            let data = futures::executor::block_on(provider.download_numeric(&output)).unwrap();
            let runmat_accelerate_api::HostNumericDataOwned::F32(data) = data.data else {
                panic!("planned native precision");
            };
            let range = request(offset).reservation;
            assert_eq!(
                data,
                [range.uniform_f32(0).unwrap(), range.uniform_f32(1).unwrap()]
            );
        }
        assert_eq!(gpu::snapshot().unwrap().position, saved.position + 4);
        gpu::replace(saved).unwrap();
    });
}
