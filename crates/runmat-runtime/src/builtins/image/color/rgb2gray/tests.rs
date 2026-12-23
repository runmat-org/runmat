use super::*;

// Terminal numerical test projection; these color outputs have no
// GC-managed children and do not escape into asynchronous work.
async fn rgb2gray_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    rgb: Value,
    rest: Vec<Value>,
) -> BuiltinResult<Value> {
    super::rgb2gray_builtin(
        runtime,
        rgb,
        crate::builtins::common::test_support::builtin_arguments(rest),
    )
    .await
    .map(|owned| owned.with_owned(|value| value))
}
use crate::builtins::common::{gpu_helpers, test_support};
use futures::executor::block_on;
use runmat_value::IntegerStorage;

fn call(value: Value) -> Value {
    block_on(rgb2gray_builtin(None, value, Vec::new())).expect("rgb2gray")
}

fn typed_tensor(storage: IntegerStorage, shape: Vec<usize>) -> Tensor {
    Tensor::new_integer(storage, shape).expect("integer tensor")
}

#[test]
fn converts_uint8_rgb_to_grayscale_uint8() {
    let rgb =
        Tensor::new_with_dtype(vec![255.0, 0.0, 0.0], vec![1, 1, 3], NumericDType::U8).unwrap();
    let Value::Int(value) = call(Value::Tensor(rgb)) else {
        panic!("expected scalar int");
    };
    assert_eq!(value.to_i64(), 76);
}

#[test]
fn rgb2gray_reads_typed_integer_rgb_storage_exactly() {
    let rgb = typed_tensor(IntegerStorage::U8(vec![255, 0, 0]), vec![1, 1, 3]);

    let Value::Int(value) = call(Value::Tensor(rgb)) else {
        panic!("expected scalar int");
    };

    assert_eq!(value.to_i64(), 76);
}

#[test]
fn preserves_native_single_output_storage() {
    let rgb = Tensor::from_f32(vec![1.0, 0.0, 0.0, 1.0, 0.0, 0.0], vec![1, 2, 3]).unwrap();
    let Value::Tensor(out) = call(Value::Tensor(rgb)) else {
        panic!("expected single tensor");
    };
    assert_eq!(
        out.into_numeric_storage().unwrap(),
        NumericStorage::F32(vec![
            0.298_936_021_293_775_f64 as f32,
            0.587_043_074_451_121_f64 as f32,
        ])
    );
}

#[test]
fn one_pixel_single_grayscale_publishes_double_scalar() {
    let rgb = Tensor::from_f32(vec![1.0, 0.0, 0.0], vec![1, 1, 3]).unwrap();
    let Value::Num(value) = call(Value::Tensor(rgb)) else {
        panic!("one-pixel single result is a double scalar");
    };
    assert_eq!(value, 0.298_936_021_293_775_f64 as f32 as f64);
}

#[test]
fn preserves_2d_shape() {
    let rgb = Tensor::new(vec![1.0; 12], vec![2, 2, 3]).unwrap();
    let Value::Tensor(out) = call(Value::Tensor(rgb)) else {
        panic!("expected tensor");
    };
    assert_eq!(out.shape(), &[2, 2]);
    assert!(out
        .as_f64_slice()
        .expect("double output")
        .iter()
        .all(|v| (*v - 1.0).abs() < 1e-12));
}

#[test]
fn converts_column_major_uint16_planes() {
    let rgb = Tensor::new_with_dtype(
        vec![65535.0, 0.0, 0.0, 65535.0, 0.0, 0.0],
        vec![2, 1, 3],
        NumericDType::U16,
    )
    .unwrap();
    let Value::Tensor(out) = call(Value::Tensor(rgb)) else {
        panic!("expected tensor");
    };
    assert_eq!(out.numeric_dtype(), NumericDType::U16);
    assert_eq!(out.shape(), &[2, 1]);
    assert_eq!(
        out.integer_storage(),
        Some(&IntegerStorage::U16(vec![19591, 38472]))
    );
}

#[test]
fn converts_double_colormap_to_three_equal_gray_columns() {
    let map = Tensor::new(vec![1.0, 0.0, 0.0, 1.0, 0.0, 0.0], vec![2, 3]).unwrap();
    let Value::Tensor(out) = call(Value::Tensor(map)) else {
        panic!("expected colormap tensor");
    };
    assert_eq!(out.shape(), &[2, 3]);
    let values = out.as_f64_slice().expect("double colormap");
    for channel in 0..3 {
        assert!((values[channel * 2] - 0.298_936_021_293_775).abs() < 1e-15);
        assert!((values[channel * 2 + 1] - 0.587_043_074_451_121).abs() < 1e-15);
    }
}

#[test]
fn rejects_int16_truecolor_images() {
    let rgb =
        Tensor::new_with_dtype(vec![0.0, 0.0, 0.0], vec![1, 1, 3], NumericDType::I16).unwrap();
    let err = block_on(rgb2gray_builtin(None, Value::Tensor(rgb), Vec::new()))
        .expect_err("int16 truecolor is not a supported MATLAB rgb2gray input class");
    assert_eq!(err.identifier(), RGB2GRAY_ERROR_INVALID_INPUT.identifier);
    assert!(err.message().contains("int16"));
}

#[test]
fn rejects_non_rgb_matrix_shape() {
    let map = Tensor::new(vec![1.0, 0.0, 0.0, 1.0], vec![2, 2]).unwrap();
    let err = block_on(rgb2gray_builtin(None, Value::Tensor(map), Vec::new())).unwrap_err();
    assert!(err
        .message()
        .contains("expected an MxNx3 RGB image or an Nx3 colormap"));
}

#[test]
fn rgb2gray_descriptor_signatures_cover_surface() {
    let labels: Vec<&str> = RGB2GRAY_DESCRIPTOR
        .signatures
        .iter()
        .map(|signature| signature.label)
        .collect();
    assert_eq!(labels, vec!["I = rgb2gray(RGB)"]);
}

#[test]
fn rgb2gray_integer_capabilities_record_supported_and_rejected_classes() {
    use runmat_builtins::BuiltinIntegerClass;
    assert_eq!(RGB2GRAY_INTEGER_CAPABILITIES.len(), 2);
    assert_eq!(
        RGB2GRAY_INTEGER_CAPABILITIES[0].inputs[0].classes,
        &[BuiltinIntegerClass::Uint8, BuiltinIntegerClass::Uint16]
    );
    assert_eq!(
        RGB2GRAY_INTEGER_CAPABILITIES[1].inputs[0].availability,
        BuiltinIntegerInputAvailability::Rejected
    );
    assert_eq!(
        RGB2GRAY_INTEGER_CAPABILITIES[0].overflow,
        BuiltinIntegerOverflowRule::Saturate
    );
}

#[test]
fn rgb2gray_gpu_fallback_restores_exact_integer_class_and_preserves_source() {
    test_support::with_test_provider(|provider| {
        let rgb = Tensor::new_integer(IntegerStorage::U8(vec![255, 0, 0]), vec![1, 1, 3]).unwrap();
        let source = gpu_helpers::upload_tensor(provider, &rgb).expect("upload rgb");
        let source = source
            .with_provenance(runmat_accelerate_api::GpuHandleProvenance::Explicit)
            .expect("publish provenance view");
        let result = block_on(rgb2gray_builtin(
            None,
            Value::GpuTensor(source.clone()),
            Vec::new(),
        ))
        .expect("rgb2gray");
        let Value::GpuTensor(output) = result else {
            panic!("expected restored gpu output");
        };
        assert_eq!(
            runmat_accelerate_api::handle_integer_type(&output),
            Some(runmat_accelerate_api::IntegerElementType::U8)
        );
        assert_eq!(
            test_support::gather(Value::GpuTensor(output))
                .unwrap()
                .integer_storage(),
            Some(&IntegerStorage::U8(vec![76]))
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
fn rgb2gray_rejects_unsupported_resident_class_before_download() {
    let handle = runmat_accelerate_api::test_support::TestAllocationOwner::new()
        .allocate_zeroed(
            vec![1, 1, 3],
            runmat_accelerate_api::NumericElementType::I16,
            runmat_accelerate_api::GpuTensorStorage::Real,
        )
        .expect("admit owned fixture")
        .handle;
    let err = block_on(rgb2gray_builtin(
        None,
        Value::GpuTensor(handle.clone()),
        Vec::new(),
    ))
    .expect_err("unsupported resident integer");
    assert_eq!(err.identifier(), RGB2GRAY_ERROR_INVALID_INPUT.identifier);
}

#[test]
fn rgb2gray_descriptor_errors_have_stable_codes() {
    let codes: Vec<&str> = RGB2GRAY_DESCRIPTOR
        .errors
        .iter()
        .map(|error| error.code)
        .collect();
    assert!(codes.contains(&"RM.RGB2GRAY.TOO_MANY_INPUTS"));
    assert!(codes.contains(&"RM.RGB2GRAY.INVALID_INPUT"));
    assert!(codes.contains(&"RM.RGB2GRAY.INTERNAL"));
}

#[test]
fn rgb2gray_too_many_args_uses_stable_identifier() {
    let err = block_on(rgb2gray_builtin(
        None,
        Value::Num(1.0),
        vec![Value::Num(2.0)],
    ))
    .expect_err("expected argument error");
    assert_eq!(err.identifier(), RGB2GRAY_ERROR_TOO_MANY_INPUTS.identifier);
}

#[test]
fn rgb2gray_is_registered_with_dispatcher() {
    let rgb = Tensor::new(vec![1.0, 1.0, 1.0], vec![1, 1, 3]).unwrap();
    let result = block_on(crate::call_builtin_async(NAME, &[Value::Tensor(rgb)]))
        .expect("rgb2gray registered");
    assert!(matches!(result.value(), Value::Num(value) if (value - 1.0).abs() < 1e-12));
}
