use super::*;
use crate::builtins::math::fft::fft::fft_complex_tensor;
use futures::executor::block_on;
use runmat_value::Tensor;

fn error_message(error: crate::RuntimeError) -> String {
    error.message().to_string()
}

fn error_identifier(error: &crate::RuntimeError) -> Option<&str> {
    error.identifier()
}

#[test]
fn ifftn_descriptor_signatures_and_errors() {
    let builtin =
        runmat_builtins::builtin_catalog_entry_by_name(BUILTIN_NAME).expect("ifftn builtin");
    let descriptor = builtin.descriptor;
    let labels: Vec<&str> = descriptor.signatures.iter().map(|sig| sig.label).collect();
    assert!(labels.contains(&"Y = ifftn(X)"));
    assert!(labels.contains(&"Y = ifftn(X, SIZE)"));
    assert!(labels.contains(&"Y = ifftn(X, symflag)"));
    assert!(labels.contains(&"Y = ifftn(X, SIZE, symflag)"));
    assert!(descriptor
        .errors
        .iter()
        .any(|err| err.code == "RM.IFFTN.INVALID_SYMFLAG"));
}

#[test]
fn ifftn_roundtrip_matches_input_real_part() {
    let input = Tensor::new((1..=8).map(|v| v as f64).collect(), vec![2, 2, 2]).unwrap();
    let complex = value_to_complex_tensor(Value::Tensor(input.clone()), BUILTIN_NAME).unwrap();
    let a = fft_complex_tensor(complex, None, Some(1)).unwrap();
    let b = fft_complex_tensor(a, None, Some(2)).unwrap();
    let freq = fft_complex_tensor(b, None, Some(3)).unwrap();
    let back = ifftn_complex_tensor(freq, None).unwrap();
    assert_eq!(back.shape(), [2, 2, 2]);
    for (idx, (re, im)) in back.materialize_f64().iter().enumerate() {
        assert!((*re - input.materialize_f64()[idx]).abs() < 1e-10);
        assert!(im.abs() < 1e-10);
    }
}

#[test]
fn ifftn_accepts_symmetric_flag() {
    let input = Tensor::new((1..=8).map(|v| v as f64).collect(), vec![2, 2, 2]).unwrap();
    let complex = value_to_complex_tensor(Value::Tensor(input.clone()), BUILTIN_NAME).unwrap();
    let a = fft_complex_tensor(complex, None, Some(1)).unwrap();
    let b = fft_complex_tensor(a, None, Some(2)).unwrap();
    let freq = fft_complex_tensor(b, None, Some(3)).unwrap();

    let result = block_on(ifftn_builtin(
        Value::ComplexTensor(freq),
        vec![Value::from("symmetric")],
    ))
    .expect("ifftn symmetric");
    match result {
        Value::Tensor(t) => {
            assert_eq!(t.shape(), [2, 2, 2]);
            for (got, expected) in t
                .materialize_f64()
                .iter()
                .zip(input.materialize_f64().iter())
            {
                assert!((*got - *expected).abs() < 1e-10);
            }
        }
        other => panic!("expected real tensor, got {other:?}"),
    }
}

#[test]
fn ifftn_requires_symflag_final_position() {
    let input = Tensor::new((1..=8).map(|v| v as f64).collect(), vec![2, 2, 2]).unwrap();
    let size = Tensor::new(vec![2.0, 2.0, 2.0], vec![1, 3]).unwrap();
    let err = block_on(ifftn_builtin(
        Value::Tensor(input),
        vec![Value::from("symmetric"), Value::Tensor(size)],
    ))
    .unwrap_err();
    assert_eq!(
        error_identifier(&err),
        IFFTN_ERROR_INVALID_SYMFLAG.identifier
    );
    assert!(error_message(err).contains(IFFTN_ERROR_INVALID_SYMFLAG.message));
}

#[test]
fn ifftn_rejects_invalid_argument_count() {
    let args = [
        Value::Num(2.0),
        Value::Num(2.0),
        Value::Num(2.0),
        Value::Num(2.0),
    ];
    let err =
        parse_ifftn_arguments(crate::call::FunctionArgumentView::from_slice(&args)).unwrap_err();
    assert_eq!(error_identifier(&err), IFFTN_ERROR_ARG_COUNT.identifier);
    assert!(error_message(err).contains(IFFTN_ERROR_ARG_COUNT.message));
}

#[test]
fn ifftn_accepts_documented_logical_size_and_rejects_complex_size() {
    let logical = [Value::Bool(true)];
    let (size, symmetric) =
        parse_ifftn_arguments(crate::call::FunctionArgumentView::from_slice(&logical)).unwrap();
    assert_eq!(size, Some(vec![1]));
    assert!(!symmetric);

    let complex = [Value::Complex(1.0, 0.0)];
    let err =
        parse_ifftn_arguments(crate::call::FunctionArgumentView::from_slice(&complex)).unwrap_err();
    assert_eq!(error_identifier(&err), IFFTN_ERROR_INVALID_SIZE.identifier);
    assert!(error_message(err).contains(IFFTN_ERROR_INVALID_SIZE.message));
}

#[test]
#[cfg(feature = "wgpu")]
fn ifftn_wgpu_matches_cpu_and_preserves_source_residency() {
    let _guard = crate::builtins::common::test_support::accel_test_lock();
    if runmat_accelerate::backend::wgpu::provider::register_wgpu_provider(
        runmat_accelerate::backend::wgpu::provider::WgpuProviderOptions::default(),
    )
    .is_err()
    {
        return;
    }
    let provider = runmat_accelerate_api::provider().expect("WGPU provider");
    let input =
        Tensor::new((1..=8).map(|value| value as f64).collect(), vec![2, 2, 2]).expect("input");
    let complex = value_to_complex_tensor(Value::Tensor(input), BUILTIN_NAME).unwrap();
    let frequency = transform_nd_complex_tensor(complex, None, TransformDirection::Forward, "fftn")
        .expect("frequency data");
    let interleaved = frequency
        .materialize_f64()
        .iter()
        .flat_map(|(real, imag)| [*real, *imag])
        .collect::<Vec<_>>();
    let source = crate::builtins::math::fft::ifft::tests::upload_complex_spectrum(
        provider,
        &interleaved,
        frequency.shape(),
    );
    let gpu = block_on(ifftn_builtin(Value::GpuTensor(source.clone()), Vec::new()))
        .expect("resident ifftn");
    let cpu =
        block_on(ifftn_builtin(Value::ComplexTensor(frequency), Vec::new())).expect("host ifftn");
    let gpu = block_on(crate::dispatcher::gather_if_needed_async(&gpu)).expect("gather result");
    let cpu = value_to_complex_tensor(cpu, BUILTIN_NAME).expect("host complex result");
    let gpu = value_to_complex_tensor(gpu, BUILTIN_NAME).expect("gathered complex result");
    assert_eq!(gpu.shape(), cpu.shape());
    let tolerance = match provider.precision() {
        runmat_accelerate_api::ProviderPrecision::F32 => 1e-4,
        runmat_accelerate_api::ProviderPrecision::F64 => 1e-10,
    };
    for (actual, expected) in gpu
        .materialize_f64()
        .iter()
        .zip(cpu.materialize_f64().iter())
    {
        assert!((actual.0 - expected.0).abs() < tolerance);
        assert!((actual.1 - expected.1).abs() < tolerance);
    }
    assert!(runmat_accelerate_api::provider_for_handle(&source).is_some());
    let physical = source.allocation_lease().downgrade();
    source.release().expect("release IFFT input");
    assert!(physical.acquire().is_none());
}
