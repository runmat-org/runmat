use super::*;
use crate::builtins::common::spec::FusionExprContext;
use crate::builtins::common::test_support;
use futures::executor::block_on;
use runmat_accelerate_api::{
    AccelDownloadFuture, AccelProvider, AccelProviderFuture, GpuTensorStorage, HostTensorView,
};
use runmat_builtins::builtin_function_by_name;
use runmat_value::{CharArray, IntValue, NumericStorage};

fn call(value: Value) -> BuiltinResult<Value> {
    block_on(sinc_builtin(value))
}

fn assert_close(got: f64, want: f64) {
    assert!((got - want).abs() < 1e-12, "got {got}, expected {want}");
}

fn assert_complex_close(got: (f64, f64), want: (f64, f64)) {
    assert_close(got.0, want.0);
    assert_close(got.1, want.1);
}

#[derive(Default)]
struct UnsupportedSincProvider(runmat_accelerate::simple_provider::InProcessProvider);

impl AccelProvider for UnsupportedSincProvider {
    fn upload(&self, host: &HostTensorView) -> anyhow::Result<GpuTensorHandle> {
        self.0.upload(host)
    }
    fn download<'a>(&'a self, handle: &'a GpuTensorHandle) -> AccelDownloadFuture<'a> {
        self.0.download(handle)
    }
    fn device_info(&self) -> String {
        "unsupported-sinc-test-provider".to_string()
    }
    fn device_id(&self) -> u32 {
        self.0.device_id()
    }
}

#[derive(Default)]
struct FailingSincProvider(runmat_accelerate::simple_provider::InProcessProvider);

impl AccelProvider for FailingSincProvider {
    fn upload(&self, host: &HostTensorView) -> anyhow::Result<GpuTensorHandle> {
        self.0.upload(host)
    }
    fn download<'a>(&'a self, _: &'a GpuTensorHandle) -> AccelDownloadFuture<'a> {
        Box::pin(async move { Err(anyhow::anyhow!("download should not be called")) })
    }
    fn device_info(&self) -> String {
        "failing-sinc-test-provider".to_string()
    }
    fn device_id(&self) -> u32 {
        self.0.device_id()
    }
    fn unary_sinc<'a>(
        &'a self,
        _: &'a GpuTensorHandle,
    ) -> AccelProviderFuture<'a, GpuTensorHandle> {
        Box::pin(async move { Err(anyhow::anyhow!("device lost while running unary_sinc")) })
    }
}

#[derive(Default)]
struct ComplexSincProvider {
    inner: runmat_accelerate::simple_provider::InProcessProvider,
    malformed_download: bool,
}

impl AccelProvider for ComplexSincProvider {
    fn upload(&self, host: &HostTensorView) -> anyhow::Result<GpuTensorHandle> {
        self.inner.upload(host)
    }
    fn upload_numeric_raw(
        &self,
        host: &runmat_accelerate_api::HostNumericTensorView<'_>,
    ) -> runmat_accelerate_api::ProviderExecutionResult<GpuTensorHandle> {
        self.inner.upload_numeric_raw(host)
    }
    fn download<'a>(&'a self, handle: &'a GpuTensorHandle) -> AccelDownloadFuture<'a> {
        Box::pin(async move {
            let mut result = self.inner.download(handle).await?;
            if self.malformed_download {
                result.data.pop();
            }
            Ok(result)
        })
    }
    fn device_info(&self) -> String {
        "complex-sinc-test-provider".to_string()
    }
    fn device_id(&self) -> u32 {
        self.inner.device_id()
    }
    fn unary_sinc<'a>(
        &'a self,
        _: &'a GpuTensorHandle,
    ) -> AccelProviderFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            Err(runmat_accelerate_api::unsupported_provider_operation(
                "unary_sinc",
            ))
        })
    }
}

#[test]
fn sinc_catalog_binding_and_provider_route() {
    let entry = runmat_builtins::builtin_catalog_entry_by_name(BUILTIN_NAME).unwrap();
    assert!(builtin_function_by_name(BUILTIN_NAME).is_none());
    let bindings = crate::builtin::runtime_builtin_bindings_by_name(BUILTIN_NAME);
    assert_eq!(bindings.len(), 1);
    assert_eq!(
        bindings[0].identity,
        entry.binding_identity(&entry.bindings[0])
    );
    assert!(matches!(GPU_SPEC.op_kind, GpuOpKind::Elementwise));
    assert!(FUSION_SPEC.elementwise.is_some());
    let descriptor = entry.descriptor;
    let labels: Vec<&str> = descriptor.signatures.iter().map(|sig| sig.label).collect();
    assert!(labels.contains(&"Y = sinc(X)"));
    assert!(descriptor
        .errors
        .iter()
        .any(|err| err.code == "RM.SINC.PROVIDER_FAILED"));
}

#[test]
fn sinc_zero_returns_one() {
    let result = call(Value::Num(0.0)).expect("sinc");
    match result {
        Value::Num(value) => assert_eq!(value, 1.0),
        other => panic!("expected scalar, got {other:?}"),
    }
}

#[test]
fn sinc_nonzero_integer_inputs_are_exact_zero() {
    let tensor = Tensor::new(
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 9_007_199_254_740_992.0],
        vec![1, 6],
    )
    .unwrap();
    let result = call(Value::Tensor(tensor)).expect("sinc");
    match result {
        Value::Tensor(out) => {
            assert_eq!(out.shape(), [1, 6]);
            assert_eq!(out.materialize_f64(), vec![0.0; 6]);
        }
        other => panic!("expected tensor, got {other:?}"),
    }

    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let result = call(Value::Int(IntValue::I32(-3))).expect("sinc int");
    match result {
        Value::Num(value) => assert_eq!(value, 0.0),
        other => panic!("expected scalar, got {other:?}"),
    }
    let wide = call(Value::Int(IntValue::U64(u64::MAX)))
        .expect("nonzero native integer has exact sinc zero without a binary64 cast");
    assert!(matches!(wide, Value::Num(0.0)));
}

#[test]
fn sinc_fusion_integer_guard_matches_host() {
    let template = FUSION_SPEC.elementwise.expect("fusion template");
    let inputs = [crate::builtins::common::spec::FusionExprInput::text("x")];
    let ctx = FusionExprContext {
        scalar_ty: ScalarType::F64,
        inputs: &inputs,
        constants: &[],
    };
    let expr = template.wgsl_body.render(&ctx).expect("fusion expression");
    assert!(expr.contains("isFinite(x) && floor(abs(x)) == abs(x)"));
    assert!(
        !expr.contains("9.007199254740992e15"),
        "fusion must not cap exact-integer handling below host/unary GPU behavior"
    );
}

#[test]
fn sinc_matches_normalized_values() {
    let tensor = Tensor::new(vec![-1.0, 0.0, 1.0, 0.5], vec![1, 4]).unwrap();
    let result = call(Value::Tensor(tensor)).expect("sinc");
    match result {
        Value::Tensor(out) => {
            assert_eq!(out.shape(), [1, 4]);
            let expected = [0.0, 1.0, 0.0, 2.0 / std::f64::consts::PI];
            for (got, want) in out.materialize_f64().iter().zip(expected) {
                assert_close(*got, want);
            }
        }
        other => panic!("expected tensor, got {other:?}"),
    }
}

#[test]
fn sinc_preserves_matrix_shape() {
    let tensor = Tensor::new(vec![0.0, 0.5, 1.5, 2.0], vec![2, 2]).unwrap();
    let result = call(Value::Tensor(tensor)).expect("sinc");
    match result {
        Value::Tensor(out) => assert_eq!(out.shape(), [2, 2]),
        other => panic!("expected tensor, got {other:?}"),
    }
}

#[test]
fn sinc_preserves_native_single_storage() {
    let input =
        Tensor::from_numeric_storage(NumericStorage::F32(vec![0.0, 0.5, 1.0]), vec![1, 3]).unwrap();
    let result = call(Value::Tensor(input)).expect("single sinc");
    let Value::Tensor(output) = result else {
        panic!("expected tensor");
    };
    assert_eq!(output.numeric_dtype(), NumericDType::F32);
    assert_eq!(
        output.into_numeric_storage().unwrap(),
        NumericStorage::F32(vec![1.0, (2.0 / std::f32::consts::PI), 0.0])
    );
}

#[test]
fn sinc_logical_inputs_are_numeric() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let zero = call(Value::Bool(false)).expect("sinc false");
    let one = call(Value::Bool(true)).expect("sinc true");
    match (zero, one) {
        (Value::Num(zero), Value::Num(one)) => {
            assert_eq!(zero, 1.0);
            assert_eq!(one, 0.0);
        }
        other => panic!("expected scalar results, got {other:?}"),
    }
}

#[test]
fn integer_and_logical_resident_fallback_keep_double_on_single_provider() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    test_support::with_f32_test_provider(|provider| {
        let integer = Tensor::new_integer(
            runmat_value::IntegerStorage::U64(vec![0, u64::MAX]),
            vec![1, 2],
        )
        .unwrap();
        let integer = gpu_helpers::upload_tensor(provider, &integer)
            .expect("integer upload")
            .with_provenance(runmat_accelerate_api::GpuHandleProvenance::Automatic)
            .unwrap();
        let integer_result = call(Value::GpuTensor(integer)).expect("integer sinc fallback");
        let Value::Tensor(integer_result) = integer_result else {
            panic!("single provider cannot retain double integer result");
        };
        assert_eq!(integer_result.numeric_dtype(), NumericDType::F64);
        assert_eq!(integer_result.materialize_f64(), vec![1.0, 0.0]);

        let logical = provider
            .upload_logical(&runmat_accelerate_api::HostLogicalTensorView {
                data: &[0, 1],
                shape: &[1, 2],
            })
            .expect("logical upload")
            .with_provenance(runmat_accelerate_api::GpuHandleProvenance::Automatic)
            .unwrap();
        let logical_result = call(Value::GpuTensor(logical)).expect("logical sinc fallback");
        let Value::Tensor(logical_result) = logical_result else {
            panic!("single provider cannot retain double logical result");
        };
        assert_eq!(logical_result.numeric_dtype(), NumericDType::F64);
        assert_eq!(logical_result.materialize_f64(), vec![1.0, 0.0]);
    });
}

#[test]
fn sinc_nonfloating_input_follows_compatibility_mode() {
    {
        let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
        let error =
            call(Value::Int(IntValue::I16(1))).expect_err("MATLAB mode rejects integer input");
        assert_eq!(
            error.identifier(),
            Some("RunMat:compatibility:SincNonfloatingInputExtension")
        );
    }
    {
        let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
        assert!(call(Value::Int(IntValue::I16(1))).is_ok());
    }

    let handle = runmat_accelerate_api::test_support::TestAllocationOwner::new()
        .allocate_zeroed(
            vec![1, 1],
            runmat_accelerate_api::NumericElementType::I16,
            runmat_accelerate_api::GpuTensorStorage::Real,
        )
        .expect("admit owned fixture")
        .handle;
    {
        let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
        let error = call(Value::GpuTensor(handle.clone()))
            .expect_err("MATLAB mode rejects resident integer input before dispatch");
        assert_eq!(
            error.identifier(),
            Some("RunMat:compatibility:SincNonfloatingInputExtension")
        );
    }
}

#[test]
fn sinc_complex_scalar_matches_formula() {
    let result = call(Value::Complex(0.5, 0.25)).expect("sinc complex");
    let expected = sinc_complex_value(0.5, 0.25);
    match result {
        Value::Complex(re, im) => assert_complex_close((re, im), expected),
        other => panic!("expected complex scalar, got {other:?}"),
    }
}

#[test]
fn sinc_complex_real_integer_is_exact_zero() {
    let result = call(Value::Complex(2.0, 0.0)).expect("sinc complex integer");
    match result {
        Value::Complex(re, im) => assert_eq!((re, im), (0.0, 0.0)),
        other => panic!("expected complex scalar, got {other:?}"),
    }
}

#[test]
fn sinc_complex_tensor_preserves_shape() {
    let tensor = ComplexTensor::new(vec![(0.0, 0.0), (0.5, 0.25)], vec![2, 1]).unwrap();
    let result = call(Value::ComplexTensor(tensor)).expect("sinc complex tensor");
    match result {
        Value::ComplexTensor(out) => {
            assert_eq!(out.shape(), [2, 1]);
            assert_complex_close(out.materialize_f64()[0], (1.0, 0.0));
            assert_complex_close(out.materialize_f64()[1], sinc_complex_value(0.5, 0.25));
        }
        other => panic!("expected complex tensor, got {other:?}"),
    }
}

#[test]
fn sinc_rejects_text_inputs() {
    let err = call(Value::CharArray(CharArray::new_row("abc"))).expect_err("sinc text");
    assert!(err.message().contains("sinc: expected numeric input"));
}

#[test]
fn sinc_gpu_falls_back_only_for_explicit_unsupported_hook() {
    let _guard = test_support::accel_test_lock();
    let provider: &'static dyn AccelProvider =
        Box::leak(Box::new(UnsupportedSincProvider::default()));
    let _thread_provider = runmat_accelerate_api::ThreadProviderGuard::set(Some(provider));
    let handle = provider
        .upload(&HostTensorView {
            data: &[0.0, 0.5, 1.0],
            shape: &[1, 3],
        })
        .expect("owned input");
    let result = call(Value::GpuTensor(handle)).expect("sinc gpu fallback");
    let Value::GpuTensor(ref output) = result else {
        panic!("supported fallback restoration must remain resident: {result:?}");
    };
    assert_eq!(output.shape(), &[1, 3]);
    let result =
        block_on(gpu_helpers::gather_value_async(&result)).expect("gather restored result");
    match result {
        Value::Tensor(out) => {
            assert_eq!(out.shape(), [1, 3]);
            let expected = [1.0, 2.0 / std::f64::consts::PI, 0.0];
            for (got, want) in out.materialize_f64().iter().zip(expected) {
                assert_close(*got, want);
            }
        }
        other => panic!("expected host tensor fallback, got {other:?}"),
    }
}

#[test]
fn stale_resident_input_rejects_before_sinc_hook_or_download() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Default)]
    struct CountedSincProvider {
        owner: runmat_accelerate_api::test_support::TestAllocationOwner,
        hooks: AtomicUsize,
        downloads: AtomicUsize,
    }
    impl AccelProvider for CountedSincProvider {
        fn upload(&self, _: &HostTensorView) -> anyhow::Result<GpuTensorHandle> {
            anyhow::bail!("fixture allocation owner supplies inputs")
        }
        fn download<'a>(&'a self, _: &'a GpuTensorHandle) -> AccelDownloadFuture<'a> {
            self.downloads.fetch_add(1, Ordering::SeqCst);
            Box::pin(async { anyhow::bail!("unavailable allocation must not be downloaded") })
        }
        fn device_info(&self) -> String {
            "sinc unavailable allocation fixture".into()
        }
        fn device_id(&self) -> u32 {
            self.owner.device_id()
        }
        fn unary_sinc<'a>(
            &'a self,
            _: &'a GpuTensorHandle,
        ) -> AccelProviderFuture<'a, GpuTensorHandle> {
            self.hooks.fetch_add(1, Ordering::SeqCst);
            Box::pin(async {
                Err(runmat_accelerate_api::unsupported_provider_operation(
                    "unary_sinc",
                ))
            })
        }
    }

    let _guard = test_support::accel_test_lock();
    let provider: &'static CountedSincProvider =
        Box::leak(Box::new(CountedSincProvider::default()));
    let _thread = runmat_accelerate_api::ThreadProviderGuard::set(Some(provider));
    let allocation = provider
        .owner
        .allocate_zeroed(
            vec![1, 2],
            runmat_accelerate_api::NumericElementType::F64,
            GpuTensorStorage::Real,
        )
        .unwrap();
    allocation
        .handle
        .allocation_lease()
        .validate_live()
        .unwrap();
    allocation.probe.mark_unavailable();
    let error = call(Value::GpuTensor(allocation.handle.clone()))
        .expect_err("unavailable input allocation");
    assert_eq!(error.context.builtin.as_deref(), Some(BUILTIN_NAME));
    assert_eq!(error.gpu_gather_retry(), crate::GpuGatherRetry::Never);
    assert!(std::error::Error::source(&error).is_some());
    assert_eq!(provider.hooks.load(Ordering::SeqCst), 0);
    assert_eq!(provider.downloads.load(Ordering::SeqCst), 0);
    assert_eq!(allocation.probe.retirements(), 0);
}

#[test]
fn sinc_gpu_propagates_provider_execution_errors() {
    let _guard = test_support::accel_test_lock();
    let provider: &'static dyn AccelProvider = Box::leak(Box::new(FailingSincProvider::default()));
    let _thread_provider = runmat_accelerate_api::ThreadProviderGuard::set(Some(provider));
    let handle = provider
        .upload(&HostTensorView {
            data: &[0.0, 0.5, 1.0],
            shape: &[1, 3],
        })
        .expect("owned input");
    let err = call(Value::GpuTensor(handle)).expect_err("provider error should surface");
    assert!(err
        .message()
        .contains("sinc: GPU provider unary_sinc failed"));
    assert!(err
        .message()
        .contains("device lost while running unary_sinc"));
}

#[test]
fn sinc_gpu_complex_interleaved_falls_back_when_hook_unsupported() {
    let _guard = test_support::accel_test_lock();
    let provider: &'static dyn AccelProvider = Box::leak(Box::new(ComplexSincProvider::default()));
    let _thread_provider = runmat_accelerate_api::ThreadProviderGuard::set(Some(provider));
    let handle = provider
        .upload_numeric(&runmat_accelerate_api::HostNumericTensorView {
            data: runmat_accelerate_api::HostNumericDataView::F64(&[0.0, 0.0, 0.5, 0.25]),
            shape: &[2, 1],
            storage: GpuTensorStorage::ComplexInterleaved,
        })
        .expect("owned complex input");

    let result = call(Value::GpuTensor(handle)).expect("complex sinc gpu fallback");
    let Value::GpuTensor(ref output) = result else {
        panic!("supported complex restoration must remain resident: {result:?}");
    };
    assert_eq!(
        runmat_accelerate_api::handle_storage(output),
        GpuTensorStorage::ComplexInterleaved
    );
    let result =
        block_on(gpu_helpers::gather_value_async(&result)).expect("gather restored complex result");
    match result {
        Value::ComplexTensor(out) => {
            assert_eq!(out.shape(), [2, 1]);
            assert_complex_close(out.materialize_f64()[0], (1.0, 0.0));
            assert_complex_close(out.materialize_f64()[1], sinc_complex_value(0.5, 0.25));
        }
        other => panic!("expected complex tensor fallback, got {other:?}"),
    }
}

#[test]
fn sinc_gpu_complex_interleaved_rejects_odd_buffer_length() {
    let _guard = test_support::accel_test_lock();
    let provider: &'static dyn AccelProvider = Box::leak(Box::new(ComplexSincProvider {
        malformed_download: true,
        ..Default::default()
    }));
    let _thread_provider = runmat_accelerate_api::ThreadProviderGuard::set(Some(provider));
    let handle = provider
        .upload_numeric(&runmat_accelerate_api::HostNumericTensorView {
            data: runmat_accelerate_api::HostNumericDataView::F64(&[0.0, 0.0, 0.5, 0.25]),
            shape: &[2, 1],
            storage: GpuTensorStorage::ComplexInterleaved,
        })
        .expect("owned complex input");

    let err = call(Value::GpuTensor(handle)).expect_err("odd complex buffer should error");
    assert_eq!(err.identifier(), Some("RunMat:gather:DownloadFailed"));
}

#[test]
fn sinc_gpu_input_stays_resident_when_provider_supports_sinc() {
    test_support::with_test_provider(|provider| {
        let tensor = Tensor::new(vec![0.0, 0.5, 1.0], vec![1, 3]).unwrap();
        let view = runmat_accelerate_api::HostTensorView {
            data: &tensor.materialize_f64(),
            shape: tensor.shape(),
        };
        let handle = provider.upload(&view).expect("upload");
        let result = call(Value::GpuTensor(handle)).expect("sinc gpu");
        assert!(
            matches!(result, Value::GpuTensor(_)),
            "provider-backed sinc should keep gpuArray output resident"
        );
        let gathered = test_support::gather(result).expect("gather");
        assert_eq!(gathered.shape(), [1, 3]);
        let expected = [1.0, 2.0 / std::f64::consts::PI, 0.0];
        for (got, want) in gathered.materialize_f64().iter().zip(expected) {
            assert_close(*got, want);
        }
    });
}

#[test]
fn sinc_gpu_complex_input_stays_resident_when_provider_supports_sinc() {
    test_support::with_test_provider(|provider| {
        let complex = ComplexTensor::new(vec![(0.0, 0.0), (0.5, 0.25)], vec![2, 1]).unwrap();
        let handle = gpu_helpers::upload_complex_tensor(provider, &complex).expect("upload");
        let result = call(Value::GpuTensor(handle)).expect("sinc gpu complex");
        let Value::GpuTensor(out_handle) = result else {
            panic!("expected resident gpu output");
        };
        assert_eq!(
            runmat_accelerate_api::handle_storage(&out_handle),
            GpuTensorStorage::ComplexInterleaved
        );
        let gathered = block_on(gpu_helpers::gather_value_async(&Value::GpuTensor(
            out_handle,
        )))
        .expect("gather");
        let Value::ComplexTensor(out) = gathered else {
            panic!("expected complex tensor");
        };
        assert_eq!(out.shape(), complex.shape());
        assert_complex_close(out.materialize_f64()[0], (1.0, 0.0));
        assert_complex_close(out.materialize_f64()[1], sinc_complex_value(0.5, 0.25));
    });
}

#[test]
#[cfg(feature = "wgpu")]
fn sinc_wgpu_matches_cpu_elementwise() {
    if runmat_accelerate::backend::wgpu::provider::register_wgpu_provider(
        runmat_accelerate::backend::wgpu::provider::WgpuProviderOptions::default(),
    )
    .is_err()
    {
        return;
    }
    if runmat_accelerate_api::provider().is_none() {
        return;
    }
    let tensor = Tensor::new(vec![0.0, 0.5, 1.0, 1.25, 2.0], vec![1, 5]).unwrap();
    let mut cooperation = SignalCooperation::new(None, BUILTIN_NAME);
    let cpu =
        block_on(sinc_real(Value::Tensor(tensor.clone()), &mut cooperation)).expect("cpu sinc");
    let view = runmat_accelerate_api::HostTensorView {
        data: &tensor.materialize_f64(),
        shape: tensor.shape(),
    };
    let handle = runmat_accelerate_api::provider()
        .expect("wgpu provider")
        .upload(&view)
        .expect("upload");
    let gpu = block_on(sinc_gpu(handle, None, &mut cooperation)).expect("gpu sinc");
    let gathered = test_support::gather(gpu).expect("gather");
    let expected = test_support::gather(cpu).expect("gather cpu");
    assert_eq!(gathered.shape(), expected.shape());
    let tol = match runmat_accelerate_api::provider().unwrap().precision() {
        runmat_accelerate_api::ProviderPrecision::F64 => 1e-12,
        runmat_accelerate_api::ProviderPrecision::F32 => 1e-5,
    };
    for (got, want) in gathered
        .materialize_f64()
        .iter()
        .zip(expected.materialize_f64().iter())
    {
        assert!((got - want).abs() < tol, "|{got} - {want}| >= {tol}");
    }
}

#[test]
#[cfg(feature = "wgpu")]
fn sinc_wgpu_complex_matches_cpu() {
    let _guard = test_support::accel_test_lock();
    if runmat_accelerate::backend::wgpu::provider::register_wgpu_provider(
        runmat_accelerate::backend::wgpu::provider::WgpuProviderOptions::default(),
    )
    .is_err()
    {
        return;
    }
    let provider = runmat_accelerate_api::provider().expect("wgpu provider");
    let _thread_provider = runmat_accelerate_api::ThreadProviderGuard::set(Some(provider));
    let complex =
        ComplexTensor::new(vec![(0.0, 0.0), (0.5, 0.25), (1.0, -0.5)], vec![3, 1]).unwrap();
    let handle = gpu_helpers::upload_complex_tensor(provider, &complex).expect("upload");
    let mut cooperation = SignalCooperation::new(None, BUILTIN_NAME);
    let gpu = block_on(sinc_gpu(handle, None, &mut cooperation)).expect("gpu sinc");
    let Value::GpuTensor(out_handle) = gpu else {
        panic!("expected resident gpu output");
    };
    assert_eq!(
        runmat_accelerate_api::handle_storage(&out_handle),
        GpuTensorStorage::ComplexInterleaved
    );
    let gathered = block_on(gpu_helpers::gather_value_async(&Value::GpuTensor(
        out_handle,
    )))
    .expect("gather");
    let Value::ComplexTensor(actual) = gathered else {
        panic!("expected complex tensor");
    };
    let mut cooperation = SignalCooperation::new(None, BUILTIN_NAME);
    let expected = match block_on(sinc_complex_tensor(complex, &mut cooperation)).expect("cpu sinc")
    {
        Value::ComplexTensor(tensor) => tensor,
        other => panic!("expected complex tensor, got {other:?}"),
    };
    assert_eq!(actual.shape(), expected.shape());
    let tol = match provider.precision() {
        runmat_accelerate_api::ProviderPrecision::F64 => 1e-12,
        runmat_accelerate_api::ProviderPrecision::F32 => 1e-5,
    };
    for (got, want) in actual
        .materialize_f64()
        .iter()
        .zip(expected.materialize_f64().iter())
    {
        assert!(
            (got.0 - want.0).abs() < tol && (got.1 - want.1).abs() < tol,
            "got {got:?}, expected {want:?}, tol {tol}"
        );
    }
}
