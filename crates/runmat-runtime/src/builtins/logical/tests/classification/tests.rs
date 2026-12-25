use super::*;
use crate::builtins::common::test_support;
use futures::executor::block_on;
use runmat_accelerate::simple_provider::InProcessProvider;
use runmat_accelerate_api::{
    AccelDownloadFuture, HostTensorView, ProviderPrecision, ThreadProviderGuard,
};
use runmat_builtins::{
    ISNAN_CATALOG_ENTRY, ISNAN_ERROR_INTERNAL, ISNAN_ERROR_INVALID_INPUT,
    ISNAN_ERROR_TOO_MANY_OUTPUTS,
};

#[derive(Clone, Copy)]
enum HookResult {
    Unsupported,
    Failure,
}

struct ClassificationProvider {
    inner: InProcessProvider,
    result: HookResult,
}

impl ClassificationProvider {
    fn new(result: HookResult) -> Self {
        Self {
            inner: InProcessProvider::new(),
            result,
        }
    }
}

impl AccelProvider for ClassificationProvider {
    fn device_id(&self) -> u32 {
        self.inner.device_id()
    }

    fn device_info(&self) -> String {
        self.inner.device_info()
    }

    fn precision(&self) -> ProviderPrecision {
        self.inner.precision()
    }

    fn upload(&self, host: &HostTensorView) -> anyhow::Result<GpuTensorHandle> {
        self.inner.upload(host)
    }

    fn upload_logical_raw(
        &self,
        host: &runmat_accelerate_api::HostLogicalTensorView<'_>,
    ) -> runmat_accelerate_api::ProviderExecutionResult<GpuTensorHandle> {
        self.inner.upload_logical_raw(host)
    }

    fn download<'a>(&'a self, handle: &'a GpuTensorHandle) -> AccelDownloadFuture<'a> {
        self.inner.download(handle)
    }

    fn logical_isnan(&self, _input: &GpuTensorHandle) -> anyhow::Result<GpuTensorHandle> {
        match self.result {
            HookResult::Unsupported => Err(runmat_accelerate_api::unsupported_provider_operation(
                "classification hook is unavailable",
            )),
            HookResult::Failure => anyhow::bail!("injected classification kernel failure"),
        }
    }
}

fn boundary() -> ClassificationBoundary {
    ClassificationBoundary::new(
        &ISNAN_CATALOG_ENTRY,
        &ISNAN_ERROR_INVALID_INPUT,
        &ISNAN_ERROR_INTERNAL,
        &ISNAN_ERROR_TOO_MANY_OUTPUTS,
        NumericClassificationPredicate::Nan,
    )
}

fn resident_input(provider: &dyn AccelProvider) -> GpuTensorHandle {
    let tensor = Tensor::new(vec![1.0, f64::NAN], vec![1, 2]).expect("tensor");
    gpu_helpers::upload_tensor(provider, &tensor).expect("upload")
}

fn test_provider(result: HookResult) -> &'static ClassificationProvider {
    Box::leak(Box::new(ClassificationProvider::new(result)))
}

#[test]
fn typed_unsupported_hook_uses_class_preserving_fallback() {
    let _state = test_support::accel_test_lock();
    let provider = test_provider(HookResult::Unsupported);
    let _provider = ThreadProviderGuard::set(Some(provider));
    let input = resident_input(provider);

    let output = block_on(boundary().execute(Value::GpuTensor(input)))
        .expect("typed unsupported hook should fall back");
    assert!(matches!(output, Value::GpuTensor(_)));
    let gathered = test_support::gather(output).expect("gather logical mask");
    assert_eq!(
        gathered
            .into_numeric_storage()
            .expect("logical storage")
            .materialize_f64(),
        vec![0.0, 1.0]
    );
}

#[test]
fn provider_failure_is_not_reclassified_as_unsupported() {
    let _state = test_support::accel_test_lock();
    let provider = test_provider(HookResult::Failure);
    let _provider = ThreadProviderGuard::set(Some(provider));
    let input = resident_input(provider);

    let error = block_on(boundary().execute(Value::GpuTensor(input.clone())))
        .expect_err("provider failure must remain visible");
    assert_eq!(error.identifier(), Some("RunMat:isnan:InternalError"));
    assert!(error
        .message()
        .contains("injected classification kernel failure"));
    input.release().expect("free input");
}
