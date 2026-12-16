use super::*;

struct CountingControlProvider {
    owner: runmat_accelerate_api::test_support::TestAllocationOwner,
    probe: runmat_accelerate_api::test_support::RetirementProbe,
    downloads: std::sync::atomic::AtomicUsize,
    fail_download: bool,
}

impl runmat_accelerate_api::AccelProvider for CountingControlProvider {
    fn device_id(&self) -> u32 {
        self.owner.device_id()
    }
    fn device_info(&self) -> String {
        "waveform-control-counting-provider".into()
    }
    fn upload(
        &self,
        _: &runmat_accelerate_api::HostTensorView<'_>,
    ) -> anyhow::Result<GpuTensorHandle> {
        anyhow::bail!("control-only fixture must not upload")
    }
    fn download<'a>(
        &'a self,
        handle: &'a GpuTensorHandle,
    ) -> runmat_accelerate_api::AccelDownloadFuture<'a> {
        self.downloads
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Box::pin(async move {
            if self.fail_download {
                anyhow::bail!("control download device fault")
            }
            let data = self.probe.with_data(handle, |data| match data {
                runmat_accelerate_api::HostNumericDataView::F64(data) => Ok(data.to_vec()),
                _ => Err(anyhow::anyhow!("expected F64 control")),
            })??;
            Ok(runmat_accelerate_api::HostTensorOwned {
                data,
                shape: handle.shape().to_vec(),
                storage: handle.physical().storage(),
            })
        })
    }
}

fn counted_control(fail_download: bool) -> (&'static CountingControlProvider, GpuTensorHandle) {
    let owner = runmat_accelerate_api::test_support::TestAllocationOwner::new();
    let allocation = owner
        .allocate_numeric(runmat_accelerate_api::HostNumericTensorOwned {
            data: runmat_accelerate_api::HostNumericDataOwned::F64(vec![25.0]),
            shape: vec![1, 1],
            storage: runmat_accelerate_api::GpuTensorStorage::Real,
        })
        .unwrap();
    let provider = Box::leak(Box::new(CountingControlProvider {
        owner,
        probe: allocation.probe,
        downloads: std::sync::atomic::AtomicUsize::new(0),
        fail_download,
    }));
    (provider, allocation.handle)
}

#[test]
fn resident_duty_downloads_once_and_preserves_operational_failure() {
    use std::sync::atomic::Ordering;
    let _lock = crate::builtins::common::test_support::accel_test_lock();
    for fail in [false, true] {
        let (provider, control) = counted_control(fail);
        let borrowed = control.clone();
        let _active = runmat_accelerate_api::ThreadProviderGuard::set(Some(provider));
        let result = call_with_duty(Value::Num(0.0), Value::GpuTensor(control));
        assert_eq!(provider.downloads.load(Ordering::Relaxed), 1);
        assert!(borrowed.allocation_lease().validate_live().is_ok());
        if fail {
            let error = result.expect_err("operational download failure");
            assert_eq!(error.identifier(), SQUARE_ERROR_INTERNAL.identifier);
            assert_eq!(error.gpu_gather_retry, crate::GpuGatherRetry::Never);
            assert!(error.source.is_some());
        } else {
            assert!(matches!(result.unwrap(), Value::Num(value) if value == 1.0));
        }
    }
}

#[test]
fn known_invalid_sample_does_not_download_resident_duty() {
    use std::sync::atomic::Ordering;
    let _lock = crate::builtins::common::test_support::accel_test_lock();
    let (provider, control) = counted_control(true);
    let borrowed = control.clone();
    let _active = runmat_accelerate_api::ThreadProviderGuard::set(Some(provider));
    let error = call_with_duty(Value::String("invalid".into()), Value::GpuTensor(control))
        .expect_err("known invalid sample");
    assert_eq!(error.identifier(), SQUARE_ERROR_INVALID_INPUT.identifier);
    assert_eq!(provider.downloads.load(Ordering::Relaxed), 0);
    assert!(borrowed.allocation_lease().validate_live().is_ok());
}

#[test]
fn resident_sample_owner_metadata_keeps_square_context_before_download() {
    use std::sync::atomic::Ordering;
    let _lock = crate::builtins::common::test_support::accel_test_lock();
    let (provider, _) = counted_control(true);
    let _active = runmat_accelerate_api::ThreadProviderGuard::set(Some(provider));
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let foreign_owner = runmat_accelerate_api::test_support::TestAllocationOwner::new();
    let allocation = foreign_owner
        .allocate_zeroed(
            vec![2, 1],
            runmat_accelerate_api::NumericElementType::F64,
            runmat_accelerate_api::GpuTensorStorage::Real,
        )
        .unwrap();
    let borrowed = allocation.handle.clone();
    let error = call(Value::GpuTensor(allocation.handle))
        .expect_err("resident sample without an active owner must be rejected");
    assert_eq!(error.identifier(), SQUARE_ERROR_INTERNAL.identifier);
    assert_eq!(error.context.builtin.as_deref(), Some(BUILTIN_NAME));
    assert_eq!(error.gpu_gather_retry, crate::GpuGatherRetry::Never);
    let original = error
        .source
        .as_deref()
        .and_then(|cause| cause.downcast_ref::<RuntimeError>())
        .expect("typed metadata failure retained as source");
    assert_ne!(original.identifier(), SQUARE_ERROR_INTERNAL.identifier);
    assert_eq!(provider.downloads.load(Ordering::Relaxed), 0);
    borrowed.allocation_lease().validate_live().unwrap();
    assert_eq!(allocation.probe.retirements(), 0);
}

#[test]
fn invalid_host_duty_precedes_resident_sample_access() {
    use runmat_accelerate_api::{
        test_support::TestAllocationOwner, GpuTensorStorage, NumericElementType,
    };
    let owner = TestAllocationOwner::new();
    let input = owner
        .allocate_zeroed(vec![1, 2], NumericElementType::F64, GpuTensorStorage::Real)
        .unwrap();
    input.probe.mark_unavailable();
    let err =
        call_with_duty(Value::GpuTensor(input.handle), Value::Num(101.0)).expect_err("host duty");
    assert_eq!(err.identifier(), SQUARE_ERROR_DUTY_RANGE.identifier);
}

#[test]
fn integer_sample_literal_boundary_matches_catalog_fact() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let error =
        call(Value::Int(IntValue::U64((1_u64 << 53) + 1))).expect_err("inexact sample time");
    assert!(error.message().contains("exactly representable"));
    assert!(matches!(
        call(Value::Int(IntValue::U64(1_u64 << 54))).unwrap(),
        Value::Num(_)
    ));
}
use futures::executor::block_on;
use runmat_builtins::builtin_function_by_name;
use runmat_value::{IntValue, LogicalArray, NumericStorage, Tensor};

fn call(t: Value) -> BuiltinResult<Value> {
    block_on(square_builtin(t, Vec::new()))
}

fn call_with_duty(t: Value, duty: Value) -> BuiltinResult<Value> {
    block_on(square_builtin(t, vec![duty]))
}

fn expect_num(value: Value) -> f64 {
    match value {
        Value::Num(v) => v,
        other => panic!("expected scalar result, got {other:?}"),
    }
}

fn expect_tensor(value: Value) -> Tensor {
    match value {
        Value::Tensor(t) => t,
        other => panic!("expected tensor result, got {other:?}"),
    }
}

#[test]
fn square_descriptor_signatures_and_errors() {
    let entry = runmat_builtins::builtin_catalog_entry_by_name(BUILTIN_NAME).unwrap();
    assert!(builtin_function_by_name(BUILTIN_NAME).is_none());
    let bindings = crate::builtin::runtime_builtin_bindings_by_name(BUILTIN_NAME);
    assert_eq!(bindings.len(), 1);
    assert_eq!(
        bindings[0].identity,
        entry.binding_identity(&entry.bindings[0])
    );
    let descriptor = entry.descriptor;
    let labels: Vec<&str> = descriptor.signatures.iter().map(|sig| sig.label).collect();
    assert!(labels.contains(&"Y = square(t)"));
    assert!(labels.contains(&"Y = square(t, duty)"));
    assert!(descriptor
        .errors
        .iter()
        .any(|err| err.code == "RM.SQUARE.DUTY_RANGE"));
}

#[test]
fn square_default_is_fifty_percent_duty() {
    assert_eq!(expect_num(call(Value::Num(0.0)).unwrap()), 1.0);
    assert_eq!(expect_num(call(Value::Num(PI / 2.0)).unwrap()), 1.0);
    // The boundary at phi == pi falls into the second half (half-open semantics).
    assert_eq!(expect_num(call(Value::Num(PI)).unwrap()), -1.0);
    assert_eq!(expect_num(call(Value::Num(3.0 * PI / 2.0)).unwrap()), -1.0);
    // A full period wraps back to +1.
    assert_eq!(expect_num(call(Value::Num(TWO_PI)).unwrap()), 1.0);
}

#[test]
fn smallest_positive_duty_includes_only_representable_zero_phase() {
    let minimum = f64::from_bits(1);
    assert_eq!(square_scalar(0.0, minimum), 1.0);
    assert_eq!(square_scalar(TWO_PI, minimum), 1.0);
    assert_eq!(square_scalar(minimum, minimum), -1.0);
    assert_eq!(square_scalar(0.0, 0.0), -1.0);
    assert_eq!(square_scalar(0.0, 100.0), 1.0);
    assert_eq!(
        square_scalar(f64::from_bits(TWO_PI.to_bits() - 1), 100.0),
        1.0
    );
}

#[test]
fn square_vector_only_contains_plus_or_minus_one() {
    let n: usize = 64;
    let step = TWO_PI / (n as f64 - 1.0);
    let data: Vec<f64> = (0..n).map(|i| i as f64 * step).collect();
    let tensor = Tensor::new(data.clone(), vec![1, n]).unwrap();
    let result = expect_tensor(call(Value::Tensor(tensor)).unwrap());
    assert_eq!(result.shape(), vec![1, n]);
    for (idx, &value) in result.materialize_f64().iter().enumerate() {
        assert!(
            value == 1.0 || value == -1.0,
            "index {idx}: expected only +-1 values, got {value}"
        );
    }
    // Each sample must agree with the elementwise formula.
    for (&t, &y) in data.iter().zip(result.materialize_f64().iter()) {
        assert_eq!(y, square_scalar(t, 50.0));
    }
    // The wave is +1 across the first half period, then -1 across the second
    // half. The final sample lands on the period boundary (t = 2*pi) and wraps
    // back to phi = 0 -> +1.
    assert_eq!(result.materialize_f64()[0], 1.0);
    let toggle_point = data.iter().position(|&t| t >= PI).unwrap();
    assert!(result.materialize_f64()[..toggle_point]
        .iter()
        .all(|&v| v == 1.0));
    assert!(result.materialize_f64()[toggle_point..n - 1]
        .iter()
        .all(|&v| v == -1.0));
    assert_eq!(*result.materialize_f64().last().unwrap(), 1.0);
}

#[test]
fn square_negative_time_wraps_into_period() {
    // -pi/2 wraps to 3*pi/2 -> second half -> -1.
    assert_eq!(expect_num(call(Value::Num(-PI / 2.0)).unwrap()), -1.0);
    // -3*pi/2 wraps to pi/2 -> first half -> +1.
    assert_eq!(expect_num(call(Value::Num(-3.0 * PI / 2.0)).unwrap()), 1.0);
}

#[test]
fn square_duty_zero_is_constant_minus_one() {
    for &t in &[0.0, PI / 2.0, PI, 3.0 * PI / 2.0, TWO_PI] {
        assert_eq!(
            expect_num(call_with_duty(Value::Num(t), Value::Num(0.0)).unwrap()),
            -1.0
        );
    }
}

#[test]
fn square_duty_one_hundred_is_constant_plus_one() {
    for &t in &[0.0, PI / 2.0, PI, 3.0 * PI / 2.0, TWO_PI - 1e-9] {
        assert_eq!(
            expect_num(call_with_duty(Value::Num(t), Value::Num(100.0)).unwrap()),
            1.0
        );
    }
}

#[test]
fn square_duty_twenty_five_only_first_quarter_is_positive() {
    let n: usize = 80;
    let step = TWO_PI / (n as f64);
    let data: Vec<f64> = (0..n).map(|i| i as f64 * step).collect();
    let tensor = Tensor::new(data.clone(), vec![1, n]).unwrap();
    let result = expect_tensor(call_with_duty(Value::Tensor(tensor), Value::Num(25.0)).unwrap());
    let threshold = PI / 2.0;
    for (idx, (&t, &y)) in data.iter().zip(result.materialize_f64().iter()).enumerate() {
        let expected = if t < threshold { 1.0 } else { -1.0 };
        assert_eq!(y, expected, "index {idx}, t={t}");
    }
}

#[test]
fn square_duty_fifty_matches_default_call() {
    for &t in &[0.0, 0.7, PI - 1e-3, PI, PI + 1e-3, 5.5, -2.0, TWO_PI] {
        assert_eq!(
            expect_num(call(Value::Num(t)).unwrap()),
            expect_num(call_with_duty(Value::Num(t), Value::Num(50.0)).unwrap())
        );
    }
}

#[test]
fn square_duty_rejects_out_of_range() {
    assert!(call_with_duty(Value::Num(0.0), Value::Num(-1.0)).is_err());
    assert!(call_with_duty(Value::Num(0.0), Value::Num(101.0)).is_err());
    assert!(call_with_duty(Value::Num(0.0), Value::Num(f64::NAN)).is_err());
    assert!(call_with_duty(Value::Num(0.0), Value::Num(f64::NEG_INFINITY)).is_err());
}

#[test]
fn square_duty_rejects_non_scalar() {
    let tensor = Tensor::new(vec![25.0, 50.0], vec![1, 2]).unwrap();
    assert!(call_with_duty(Value::Num(0.0), Value::Tensor(tensor)).is_err());
}

#[test]
fn square_int_and_logical_promote_to_double() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    assert_eq!(expect_num(call(Value::Int(IntValue::I32(0))).unwrap()), 1.0);
    assert_eq!(expect_num(call(Value::Bool(true)).unwrap()), 1.0);

    let logical = LogicalArray::new(vec![1, 0], vec![1, 2]).unwrap();
    let result = expect_tensor(call(Value::LogicalArray(logical)).unwrap());
    assert_eq!(result.shape(), vec![1, 2]);
    assert_eq!(result.materialize_f64(), vec![1.0, 1.0]);
}

#[test]
fn square_extensions_follow_compatibility_mode() {
    {
        let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
        let error =
            call(Value::Int(IntValue::I16(0))).expect_err("MATLAB mode rejects integer input");
        assert_eq!(
            error.identifier(),
            Some("RunMat:compatibility:SquareNonfloatingInputExtension")
        );
    }
    {
        let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
        assert!(call(Value::Int(IntValue::I16(0))).is_ok());
    }

    let handle = runmat_accelerate_api::test_support::TestAllocationOwner::new()
        .allocate_zeroed(
            vec![1, 2],
            runmat_accelerate_api::NumericElementType::F64,
            runmat_accelerate_api::GpuTensorStorage::Real,
        )
        .expect("admit owned fixture")
        .handle;
    let handle = handle
        .with_provenance(runmat_accelerate_api::GpuHandleProvenance::Explicit)
        .expect("publish provenance view");
    let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
    let error = call(Value::GpuTensor(handle))
        .expect_err("MATLAB mode rejects explicit interactive gpuArray input before gather");
    assert_eq!(
        error.identifier(),
        Some("RunMat:compatibility:SquareGpuInputExtension")
    );
}

#[test]
fn square_preserves_native_single_storage() {
    let input =
        Tensor::from_numeric_storage(NumericStorage::F32(vec![0.0, 4.0]), vec![1, 2]).unwrap();
    let result = expect_tensor(call(Value::Tensor(input)).unwrap());
    assert_eq!(result.numeric_dtype(), runmat_value::NumericDType::F32);
    assert_eq!(
        result.into_numeric_storage().unwrap(),
        NumericStorage::F32(vec![1.0, -1.0])
    );
}

#[test]
fn square_nonfinite_inputs_return_nan() {
    assert!(expect_num(call(Value::Num(f64::NAN)).unwrap()).is_nan());
    assert!(expect_num(call(Value::Num(f64::INFINITY)).unwrap()).is_nan());
    assert!(expect_num(call(Value::Num(f64::NEG_INFINITY)).unwrap()).is_nan());
}

#[test]
fn square_complex_input_errors() {
    let err = call(Value::Complex(1.0, 2.0)).expect_err("complex square should error");
    assert!(err
        .message()
        .contains("square: input must be real; complex values are not supported"));
}

#[test]
fn square_text_input_errors() {
    let err = call(Value::String("0".into())).expect_err("text square should error");
    assert!(err.message().contains("square: expected numeric input"));
}

#[test]
fn square_preserves_matrix_shape() {
    let tensor = Tensor::new(vec![0.0, PI / 2.0, PI, 3.0 * PI / 2.0], vec![2, 2]).unwrap();
    let result = expect_tensor(call(Value::Tensor(tensor)).unwrap());
    assert_eq!(result.shape(), vec![2, 2]);
    assert_eq!(result.materialize_f64(), vec![1.0, 1.0, -1.0, -1.0]);
}
