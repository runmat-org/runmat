use super::*;

// Terminal numerical test projection; these color outputs have no
// GC-managed children and do not escape into asynchronous work.
async fn rgb2hsv_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    rgb: Value,
    rest: Vec<Value>,
) -> BuiltinResult<Value> {
    super::rgb2hsv_builtin(
        runtime,
        rgb,
        crate::builtins::common::test_support::builtin_arguments(rest),
    )
    .await
    .map(|owned| owned.with_owned(|value| value))
}
use crate::builtins::common::{gpu_helpers, test_support};
use futures::executor::block_on;
use runmat_value::{IntegerStorage, Tensor};

fn call(tensor: Tensor) -> BuiltinResult<Tensor> {
    let Value::Tensor(out) =
        block_on(rgb2hsv_builtin(None, Value::Tensor(tensor), Vec::new())).expect("rgb2hsv")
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
fn converts_red_to_hsv() {
    let rgb = Tensor::new(vec![1.0, 0.0, 0.0], vec![1, 1, 3]).unwrap();
    let out = call(rgb).unwrap();
    assert_eq!(out.shape(), &[1, 1, 3]);
    let values = values(&out);
    assert_close(values[0], 0.0);
    assert_close(values[1], 1.0);
    assert_close(values[2], 1.0);
}

#[test]
fn converts_colormap_secondary_and_gray_values() {
    let rgb = Tensor::new(
        vec![0.0, 1.0, 1.0, 0.5, 1.0, 0.0, 1.0, 0.5, 1.0, 1.0, 0.0, 0.5],
        vec![4, 3],
    )
    .unwrap();
    let out = call(rgb).unwrap();
    assert_eq!(out.shape(), &[4, 3]);
    let expected = vec![
        0.5,
        5.0 / 6.0,
        1.0 / 6.0,
        0.0,
        1.0,
        1.0,
        1.0,
        0.0,
        1.0,
        1.0,
        1.0,
        0.5,
    ];
    for (actual, expected) in values(&out).iter().zip(expected) {
        assert_close(*actual, expected);
    }
}

#[test]
fn scales_uint8_rgb_before_conversion() {
    let rgb =
        Tensor::new_with_dtype(vec![128.0, 64.0, 32.0], vec![1, 1, 3], NumericDType::U8).unwrap();
    let out = call(rgb).unwrap();
    assert_eq!(out.numeric_dtype(), NumericDType::F64);
    let values = values(&out);
    assert_close(values[0], 1.0 / 18.0);
    assert_close(values[1], 0.75);
    assert_close(values[2], 128.0 / 255.0);
}

#[test]
fn rgb2hsv_reads_typed_integer_rgb_storage_exactly() {
    let rgb = Tensor::new_integer(IntegerStorage::U8(vec![255, 0, 0]), vec![1, 1, 3]).unwrap();

    let out = call(rgb).unwrap();

    assert_eq!(out.numeric_dtype(), NumericDType::F64);
    let values = values(&out);
    assert_close(values[0], 0.0);
    assert_close(values[1], 1.0);
    assert_close(values[2], 1.0);
}

#[test]
fn rgb2hsv_preserves_single_and_accepts_uint16() {
    let single = Tensor::from_f32(vec![1.0, 0.0, 0.0], vec![1, 1, 3]).unwrap();
    let single_out = call(single).expect("single RGB");
    assert_eq!(single_out.numeric_dtype(), NumericDType::F32);
    assert_eq!(values(&single_out), vec![0.0, 1.0, 1.0]);

    let uint16 =
        Tensor::new_integer(IntegerStorage::U16(vec![65535, 0, 0]), vec![1, 1, 3]).unwrap();
    let uint16_out = call(uint16).expect("uint16 RGB");
    assert_eq!(uint16_out.numeric_dtype(), NumericDType::F64);
    assert_eq!(values(&uint16_out), vec![0.0, 1.0, 1.0]);
}

#[test]
fn rgb2hsv_rejects_unsupported_integer_classes() {
    for storage in [
        IntegerStorage::I8(vec![0; 3]),
        IntegerStorage::I16(vec![0; 3]),
        IntegerStorage::I32(vec![0; 3]),
        IntegerStorage::I64(vec![0; 3]),
        IntegerStorage::U32(vec![0; 3]),
        IntegerStorage::U64(vec![0; 3]),
    ] {
        let input = Tensor::new_integer(storage, vec![1, 1, 3]).unwrap();
        let err = block_on(rgb2hsv_builtin(None, Value::Tensor(input), Vec::new()))
            .expect_err("unsupported integer class");
        assert_eq!(err.identifier(), RGB2HSV_ERROR_INVALID_INPUT.identifier);
    }
}

#[test]
fn rejects_grayscale_shape() {
    let gray = Tensor::new(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]).unwrap();
    let err = block_on(rgb2hsv_builtin(None, Value::Tensor(gray), Vec::new())).unwrap_err();
    assert!(err
        .message()
        .contains("expected an MxNx3 RGB image or an Nx3 colormap"));
}

#[test]
fn rgb2hsv_descriptor_signatures_cover_surface() {
    let labels: Vec<&str> = RGB2HSV_DESCRIPTOR
        .signatures
        .iter()
        .map(|signature| signature.label)
        .collect();
    assert_eq!(labels, vec!["HSV = rgb2hsv(RGB)"]);
}

#[test]
fn rgb2hsv_integer_capabilities_record_supported_and_rejected_classes() {
    use runmat_builtins::BuiltinIntegerClass;
    assert_eq!(RGB2HSV_INTEGER_CAPABILITIES.len(), 2);
    assert_eq!(
        RGB2HSV_INTEGER_CAPABILITIES[0].inputs[0].availability,
        BuiltinIntegerInputAvailability::Documented
    );
    assert_eq!(
        RGB2HSV_INTEGER_CAPABILITIES[1].inputs[0].classes,
        &[
            BuiltinIntegerClass::Int8,
            BuiltinIntegerClass::Int16,
            BuiltinIntegerClass::Int32,
            BuiltinIntegerClass::Int64,
            BuiltinIntegerClass::Uint32,
            BuiltinIntegerClass::Uint64,
        ]
    );
}

#[test]
fn rgb2hsv_gpu_fallback_restores_double_output_and_preserves_source() {
    test_support::with_test_provider(|provider| {
        let rgb = Tensor::new_integer(IntegerStorage::U8(vec![255, 0, 0]), vec![1, 1, 3]).unwrap();
        let source = gpu_helpers::upload_tensor(provider, &rgb).expect("upload rgb");
        let source = source
            .with_provenance(runmat_accelerate_api::GpuHandleProvenance::Explicit)
            .expect("publish provenance view");
        let result = block_on(rgb2hsv_builtin(
            None,
            Value::GpuTensor(source.clone()),
            Vec::new(),
        ))
        .expect("rgb2hsv");
        let Value::GpuTensor(output) = result else {
            panic!("expected restored gpu output");
        };
        assert_eq!(runmat_accelerate_api::handle_integer_type(&output), None);
        assert_eq!(
            runmat_accelerate_api::handle_precision(&output),
            Some(runmat_accelerate_api::ProviderPrecision::F64)
        );
        assert_eq!(
            test_support::gather(Value::GpuTensor(output))
                .unwrap()
                .materialize_f64(),
            vec![0.0, 1.0, 1.0]
        );
        assert_eq!(
            test_support::gather(Value::GpuTensor(source))
                .unwrap()
                .integer_storage(),
            Some(&IntegerStorage::U8(vec![255, 0, 0]))
        );
    });
}

#[test]
fn rgb2hsv_rejects_unsupported_resident_class_before_download() {
    let handle = runmat_accelerate_api::test_support::TestAllocationOwner::new()
        .allocate_zeroed(
            vec![1, 1, 3],
            runmat_accelerate_api::NumericElementType::U32,
            runmat_accelerate_api::GpuTensorStorage::Real,
        )
        .expect("admit owned fixture")
        .handle;
    let err = block_on(rgb2hsv_builtin(
        None,
        Value::GpuTensor(handle.clone()),
        Vec::new(),
    ))
    .expect_err("unsupported resident integer");
    assert_eq!(err.identifier(), RGB2HSV_ERROR_INVALID_INPUT.identifier);
}

#[test]
fn rgb2hsv_descriptor_errors_have_stable_codes() {
    let codes: Vec<&str> = RGB2HSV_DESCRIPTOR
        .errors
        .iter()
        .map(|error| error.code)
        .collect();
    assert!(codes.contains(&"RM.RGB2HSV.TOO_MANY_INPUTS"));
    assert!(codes.contains(&"RM.RGB2HSV.INVALID_INPUT"));
    assert!(codes.contains(&"RM.RGB2HSV.INTERNAL"));
}

#[test]
fn rgb2hsv_too_many_args_uses_stable_identifier() {
    let err = block_on(rgb2hsv_builtin(
        None,
        Value::Num(1.0),
        vec![Value::Num(2.0)],
    ))
    .expect_err("expected argument error");
    assert_eq!(err.identifier(), RGB2HSV_ERROR_TOO_MANY_INPUTS.identifier);
}
