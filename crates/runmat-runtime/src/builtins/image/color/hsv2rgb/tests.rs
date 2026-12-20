use super::*;

// Terminal numerical test projection; these color outputs have no
// GC-managed children and do not escape into asynchronous work.
async fn hsv2rgb_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    hsv: Value,
    rest: Vec<Value>,
) -> BuiltinResult<Value> {
    super::hsv2rgb_builtin(
        runtime,
        hsv,
        crate::builtins::common::test_support::builtin_arguments(rest),
    )
    .await
    .map(|owned| owned.with_owned(|value| value))
}
use crate::builtins::common::test_support;
use futures::executor::block_on;
use runmat_value::{IntegerStorage, LogicalArray, Tensor};

fn call(tensor: Tensor) -> BuiltinResult<Tensor> {
    let Value::Tensor(out) =
        block_on(hsv2rgb_builtin(None, Value::Tensor(tensor), Vec::new())).expect("hsv2rgb")
    else {
        panic!("expected tensor");
    };
    Ok(out)
}

fn assert_close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() < 1e-12,
        "expected {expected}, got {actual}"
    );
}

fn values(tensor: &Tensor) -> Vec<f64> {
    tensor.materialize_f64()
}

#[test]
fn converts_red_hsv_to_rgb() {
    let hsv = Tensor::new(vec![0.0, 1.0, 1.0], vec![1, 1, 3]).unwrap();
    let out = call(hsv).unwrap();
    let values = values(&out);
    assert_close(values[0], 1.0);
    assert_close(values[1], 0.0);
    assert_close(values[2], 0.0);
}

#[test]
fn converts_colormap_with_wrapped_hue_and_gray() {
    let hsv = Tensor::new(
        vec![1.0 / 3.0, -1.0 / 6.0, 0.2, 1.0, 1.0, 0.0, 1.0, 1.0, 0.25],
        vec![3, 3],
    )
    .unwrap();
    let out = call(hsv).unwrap();
    assert_eq!(out.shape(), &[3, 3]);
    let expected = vec![0.0, 1.0, 0.25, 1.0, 0.0, 0.25, 0.0, 1.0, 0.25];
    for (actual, expected) in values(&out).iter().zip(expected) {
        assert_close(*actual, expected);
    }
}

#[test]
fn clamps_saturation_and_value() {
    let hsv = Tensor::new(vec![0.0, 2.0, 1.5], vec![1, 1, 3]).unwrap();
    let out = call(hsv).unwrap();
    let values = values(&out);
    assert_close(values[0], 1.0);
    assert_close(values[1], 0.0);
    assert_close(values[2], 0.0);
}

#[test]
fn hsv2rgb_preserves_single_and_accepts_logical_images() {
    let single = Tensor::from_f32(vec![0.0, 1.0, 1.0], vec![1, 1, 3]).unwrap();
    let single_out = call(single).expect("single HSV");
    assert_eq!(single_out.numeric_dtype(), NumericDType::F32);
    assert_eq!(values(&single_out), vec![1.0, 0.0, 0.0]);

    let logical = LogicalArray::new(vec![0, 1, 1], vec![1, 1, 3]).unwrap();
    let Value::Tensor(logical_out) = block_on(hsv2rgb_builtin(
        None,
        Value::LogicalArray(logical),
        Vec::new(),
    ))
    .expect("logical HSV") else {
        panic!("expected logical HSV tensor output");
    };
    assert_eq!(logical_out.numeric_dtype(), NumericDType::F64);
    assert_eq!(values(&logical_out), vec![1.0, 0.0, 0.0]);
}

#[test]
fn hsv2rgb_rejects_every_integer_class() {
    for storage in [
        IntegerStorage::I8(vec![0; 3]),
        IntegerStorage::I16(vec![0; 3]),
        IntegerStorage::I32(vec![0; 3]),
        IntegerStorage::I64(vec![0; 3]),
        IntegerStorage::U8(vec![0; 3]),
        IntegerStorage::U16(vec![0; 3]),
        IntegerStorage::U32(vec![0; 3]),
        IntegerStorage::U64(vec![0; 3]),
    ] {
        let input = Tensor::new_integer(storage, vec![1, 1, 3]).unwrap();
        let err = block_on(hsv2rgb_builtin(None, Value::Tensor(input), Vec::new()))
            .expect_err("integer HSV input");
        assert_eq!(err.identifier(), HSV2RGB_ERROR_INVALID_INPUT.identifier);
    }
}

#[test]
fn hsv2rgb_rejects_logical_colormap_shape() {
    let logical = LogicalArray::new(vec![0, 1, 1], vec![1, 3]).unwrap();
    let err = block_on(hsv2rgb_builtin(
        None,
        Value::LogicalArray(logical),
        Vec::new(),
    ))
    .expect_err("logical colormap input");
    assert_eq!(err.identifier(), HSV2RGB_ERROR_INVALID_INPUT.identifier);
}

#[test]
fn hsv2rgb_rejects_unsupported_resident_class_before_download() {
    let handle = runmat_accelerate_api::test_support::TestAllocationOwner::new()
        .allocate_zeroed(
            vec![1, 1, 3],
            runmat_accelerate_api::NumericElementType::U32,
            runmat_accelerate_api::GpuTensorStorage::Real,
        )
        .expect("admit owned fixture")
        .handle;
    let err = block_on(hsv2rgb_builtin(None, Value::GpuTensor(handle), Vec::new()))
        .expect_err("unsupported resident integer");
    assert_eq!(err.identifier(), HSV2RGB_ERROR_INVALID_INPUT.identifier);
}

#[test]
fn hsv2rgb_rejects_logical_resident_colormap_before_download() {
    test_support::with_test_provider(|provider| {
        let handle = provider
            .upload_logical(&runmat_accelerate_api::HostLogicalTensorView {
                data: &[0, 1, 1],
                shape: &[1, 3],
            })
            .expect("upload logical fixture");
        provider.reset_telemetry();
        let err = block_on(hsv2rgb_builtin(
            None,
            Value::GpuTensor(handle.clone()),
            Vec::new(),
        ))
        .expect_err("logical colormap geometry");
        assert_eq!(err.identifier(), HSV2RGB_ERROR_INVALID_INPUT.identifier);
        assert!(err.message().contains("nonempty MxNx3"));
        assert_eq!(provider.telemetry_snapshot().download_bytes, 0);
        assert!(handle.allocation_lease().validate_live().is_ok());
    });
}

#[test]
fn hsv2rgb_integer_capability_records_all_classes_as_rejected() {
    assert_eq!(HSV2RGB_INTEGER_CAPABILITIES.len(), 1);
    let input = &HSV2RGB_INTEGER_CAPABILITIES[0].inputs[0];
    assert_eq!(
        input.availability,
        BuiltinIntegerInputAvailability::Rejected
    );
    assert_eq!(input.classes.len(), 8);
}

#[test]
fn hsv2rgb_descriptor_signatures_cover_surface() {
    let labels: Vec<&str> = HSV2RGB_DESCRIPTOR
        .signatures
        .iter()
        .map(|signature| signature.label)
        .collect();
    assert_eq!(labels, vec!["RGB = hsv2rgb(HSV)"]);
}

#[test]
fn hsv2rgb_descriptor_errors_have_stable_codes() {
    let codes: Vec<&str> = HSV2RGB_DESCRIPTOR
        .errors
        .iter()
        .map(|error| error.code)
        .collect();
    assert!(codes.contains(&"RM.HSV2RGB.TOO_MANY_INPUTS"));
    assert!(codes.contains(&"RM.HSV2RGB.TOO_MANY_OUTPUTS"));
    assert!(codes.contains(&"RM.HSV2RGB.INVALID_INPUT"));
    assert!(codes.contains(&"RM.HSV2RGB.INTERNAL"));
}

#[test]
fn hsv2rgb_too_many_args_uses_stable_identifier() {
    let err = block_on(hsv2rgb_builtin(
        None,
        Value::Num(1.0),
        vec![Value::Num(2.0)],
    ))
    .expect_err("expected argument error");
    assert_eq!(err.identifier(), HSV2RGB_ERROR_TOO_MANY_INPUTS.identifier);
}
