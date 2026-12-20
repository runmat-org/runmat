use super::*;
use runmat_value::{IntegerStorage, NumericStorage};

#[cfg(feature = "plot-core")]
#[test]
fn optional_rendering_admission_separates_policy_decline_from_invalid_owner() {
    use runmat_accelerate_api::{AccelProvider, HostTensorView, ThreadProviderGuard};
    runmat_gc::gc_test_context(|| {
        let provider = Box::leak(Box::new(
            runmat_accelerate::simple_provider::InProcessProvider::new(),
        ));
        let _provider = ThreadProviderGuard::set(Some(provider));
        let input = provider
            .upload(&HostTensorView {
                data: &[1., 2.],
                shape: &[2, 1],
            })
            .unwrap();
        let context = |fallback| {
            crate::context::RuntimeContext::new(std::rc::Rc::new(
                crate::execution::RuntimeExecutionService::new(),
            ))
            .with_acceleration_policy(crate::context::RuntimeAccelerationPolicy {
                enabled: false,
                provider: crate::context::RuntimeProviderPreference::Auto,
                automatic_offload: false,
                allow_host_fallback: fallback,
                calibrate: false,
            })
        };
        for fallback in [true, false] {
            let runtime = context(fallback);
            let _scope = runtime.enter();
            let result = prepare_shared_wgpu_context(&[&input], "plot");
            if fallback {
                assert!(result.unwrap().is_none());
            } else {
                let error = result
                    .err()
                    .expect("strict policy must not choose host work");
                assert_eq!(error.gpu_gather_retry, crate::GpuGatherRetry::Never);
            }
        }
        let other = Box::leak(Box::new(
            runmat_accelerate::simple_provider::InProcessProvider::new(),
        ));
        let _other = ThreadProviderGuard::set(Some(other));
        let runtime = context(true);
        let _scope = runtime.enter();
        assert!(prepare_shared_wgpu_context(&[&input], "plot").is_err());
    });
}

#[test]
fn value_to_scalar_reads_authoritative_single_and_integer_storage() {
    let single = Tensor::from_numeric_storage(NumericStorage::F32(vec![1.25]), vec![1, 1]).unwrap();
    assert_eq!(
        block_on(value_to_scalar_async(Value::Tensor(single), "test")).unwrap(),
        1.25
    );

    let integer =
        Tensor::new_integer(IntegerStorage::U64(vec![9_007_199_254_740_993]), vec![1, 1]).unwrap();
    assert_eq!(
        block_on(value_to_scalar_async(Value::Tensor(integer), "test")).unwrap(),
        9_007_199_254_740_993_u64 as f64
    );
}
