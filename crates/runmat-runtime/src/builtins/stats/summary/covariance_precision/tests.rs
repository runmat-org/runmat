use super::*;

struct CastRejectingProvider(
    runmat_accelerate_api::test_support::TestAllocationOwner,
    std::sync::atomic::AtomicUsize,
);

impl AccelProvider for CastRejectingProvider {
    fn device_id(&self) -> u32 {
        self.0.device_id()
    }

    fn device_info(&self) -> String {
        "covariance cast rejection fixture".into()
    }

    fn upload(
        &self,
        _: &runmat_accelerate_api::HostTensorView<'_>,
    ) -> anyhow::Result<GpuTensorHandle> {
        anyhow::bail!("unexpected upload")
    }

    fn download<'a>(
        &'a self,
        _: &'a GpuTensorHandle,
    ) -> runmat_accelerate_api::AccelDownloadFuture<'a> {
        self.1.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Box::pin(async { anyhow::bail!("unexpected download") })
    }

    fn unary_single<'a>(
        &'a self,
        _: &'a GpuTensorHandle,
    ) -> runmat_accelerate_api::ProviderExecutionFuture<'a, GpuTensorHandle> {
        Box::pin(async {
            Err(ProviderExecutionError::from(
                runmat_accelerate_api::unsupported_provider_operation(
                    "cast failed after provider work",
                ),
            )
            .after_effect())
        })
    }
}

#[cfg_attr(not(target_arch = "wasm32"), test)]
#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
fn completed_covariance_output_cannot_replay_after_cast_unsupported() {
    let provider: &'static CastRejectingProvider = Box::leak(Box::new(CastRejectingProvider(
        runmat_accelerate_api::test_support::TestAllocationOwner::new(),
        std::sync::atomic::AtomicUsize::new(0),
    )));
    let _selected = runmat_accelerate_api::ThreadProviderGuard::set(Some(provider));
    let input = provider
        .0
        .allocate_zeroed(
            vec![2, 1],
            runmat_accelerate_api::NumericElementType::F32,
            GpuTensorStorage::Real,
        )
        .unwrap();
    let produced = provider
        .0
        .allocate_zeroed(
            vec![1, 1],
            runmat_accelerate_api::NumericElementType::F64,
            GpuTensorStorage::Real,
        )
        .unwrap();
    let result = futures::executor::block_on(CovariancePrecision::Single.align_provider(
        provider,
        produced.handle,
        CovarianceAlignmentContract {
            expected_shape: &[1, 1],
            protected: &[&input.handle],
            builtin: "cov",
        },
        |reason| build_runtime_error(reason).build(),
        |source| {
            crate::runtime_error::with_provider_execution_source(
                build_runtime_error("covariance provider failure").build(),
                source,
            )
        },
    ));
    let error = result.expect_err("completed covariance cannot replay");
    assert_eq!(error.gpu_gather_retry, GpuGatherRetry::Never);
    assert!(error.source.is_some());
    assert_eq!(provider.1.load(std::sync::atomic::Ordering::SeqCst), 0);
    let mut cause: &(dyn std::error::Error + 'static) = &error;
    while !cause.is::<runmat_accelerate_api::UnsupportedProviderOperation>() {
        cause = cause
            .source()
            .expect("original typed cast rejection retained");
    }
    assert_eq!(produced.probe.retirements(), 1);
    input.handle.allocation_lease().validate_live().unwrap();
}

fn observations(dtype: NumericDType) -> Value {
    Value::Tensor(Tensor::new_with_dtype(vec![1.0, 2.0], vec![2, 1], dtype).unwrap())
}

#[test]
fn observation_classes_determine_precision() {
    let single = observations(NumericDType::F32);
    let double = observations(NumericDType::F64);
    assert_eq!(
        CovariancePrecision::observations(&single, None),
        CovariancePrecision::Single
    );
    assert_eq!(
        CovariancePrecision::observations(&single, Some(&single)),
        CovariancePrecision::Single
    );
    assert_eq!(
        CovariancePrecision::observations(&single, Some(&double)),
        CovariancePrecision::Double
    );
    assert_eq!(
        CovariancePrecision::observations(&Value::Num(1.0), None),
        CovariancePrecision::Double
    );
}

#[test]
fn host_cast_preserves_shape_and_all_output_classes() {
    let input = Value::output_list(vec![
        Value::Tensor(Tensor::new(vec![0.25], vec![1, 1]).unwrap()),
        Value::Tensor(Tensor::new(vec![0.5, 0.75], vec![2, 1]).unwrap()),
    ]);
    let Value::OutputList(outputs) = CovariancePrecision::Single
        .cast_host(input, "corrcoef")
        .unwrap()
    else {
        panic!("expected output list");
    };
    for (index, value) in outputs.iter().enumerate() {
        let Value::Tensor(tensor) = value else {
            panic!("expected tensor");
        };
        assert_eq!(tensor.numeric_dtype(), NumericDType::F32);
        assert_eq!(tensor.shape(), if index == 0 { &[1, 1] } else { &[2, 1] });
    }
}
