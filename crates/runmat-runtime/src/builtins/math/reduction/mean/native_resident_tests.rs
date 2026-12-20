use super::*;
use runmat_accelerate_api::{
    test_support::TestAllocationOwner, AccelDownloadFuture, GpuTensorStorage, HostTensorView,
    NumericElementType, ThreadProviderGuard,
};

struct Provider(TestAllocationOwner);
impl AccelProvider for Provider {
    fn device_id(&self) -> u32 {
        self.0.device_id()
    }
    fn device_info(&self) -> String {
        "native mean output contract".into()
    }
    fn upload(&self, _: &HostTensorView) -> anyhow::Result<GpuTensorHandle> {
        anyhow::bail!("unused upload")
    }
    fn download<'a>(&'a self, _: &'a GpuTensorHandle) -> AccelDownloadFuture<'a> {
        Box::pin(async { anyhow::bail!("unused download") })
    }
}

#[test]
fn native_mean_requires_exact_integer_class_shape_and_physical_result() {
    let provider = Box::leak(Box::new(Provider(TestAllocationOwner::new())));
    let _selected = ThreadProviderGuard::set(Some(provider));
    let input = provider
        .0
        .allocate_zeroed(vec![2, 2], NumericElementType::I64, GpuTensorStorage::Real)
        .unwrap();
    let valid = provider
        .0
        .allocate_zeroed(vec![1, 2], NumericElementType::I64, GpuTensorStorage::Real)
        .unwrap();
    let wrong_class = provider
        .0
        .allocate_zeroed(vec![1, 2], NumericElementType::F64, GpuTensorStorage::Real)
        .unwrap();
    let wrong_shape = provider
        .0
        .allocate_zeroed(vec![2, 1], NumericElementType::I64, GpuTensorStorage::Real)
        .unwrap();
    assert!(valid_result(provider, &input.handle, &valid.handle, &[0]));
    assert!(!valid_result(
        provider,
        &input.handle,
        &wrong_class.handle,
        &[0]
    ));
    assert!(!valid_result(
        provider,
        &input.handle,
        &wrong_shape.handle,
        &[0]
    ));
    assert!(valid_result(provider, &valid.handle, &valid.handle, &[0]));
    assert_eq!(input.probe.retirements(), 0);
}
