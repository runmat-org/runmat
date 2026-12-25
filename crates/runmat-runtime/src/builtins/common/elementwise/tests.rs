use super::*;
use futures::executor::block_on;
use runmat_accelerate_api::{
    test_support::TestAllocationOwner, AccelDownloadFuture, AccelProvider, GpuTensorHandle,
    GpuTensorStorage, HostTensorView, NumericElementType, ProviderExecutionError,
    ProviderExecutionFuture, ThreadProviderGuard,
};
use std::sync::atomic::{AtomicUsize, Ordering};

#[derive(Debug)]
struct BinaryDeviceFailure;
impl std::fmt::Display for BinaryDeviceFailure {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("binary execution device failure")
    }
}
impl std::error::Error for BinaryDeviceFailure {}

struct BinaryProvider {
    owner: TestAllocationOwner,
    calls: AtomicUsize,
    alias: bool,
}
impl AccelProvider for BinaryProvider {
    fn device_id(&self) -> u32 {
        self.owner.device_id()
    }
    fn device_info(&self) -> String {
        "typed direct elementwise fixture".into()
    }
    fn upload(&self, _: &HostTensorView) -> anyhow::Result<GpuTensorHandle> {
        panic!("resident operands do not upload again")
    }
    fn download<'a>(&'a self, _: &'a GpuTensorHandle) -> AccelDownloadFuture<'a> {
        panic!("terminal binary failure does not gather")
    }
    fn elem_mul<'a>(
        &'a self,
        left: &'a GpuTensorHandle,
        _: &'a GpuTensorHandle,
    ) -> ProviderExecutionFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            self.calls.fetch_add(1, Ordering::SeqCst);
            if self.alias {
                Ok(left.clone())
            } else {
                Err(ProviderExecutionError::from_source(BinaryDeviceFailure).after_effect())
            }
        })
    }
    fn elem_div<'a>(
        &'a self,
        left: &'a GpuTensorHandle,
        right: &'a GpuTensorHandle,
    ) -> ProviderExecutionFuture<'a, GpuTensorHandle> {
        self.elem_mul(left, right)
    }
}

#[test]
fn direct_binary_helpers_preserve_typed_terminal_error_and_reject_alias() {
    for alias in [false, true] {
        for operation in ["times", "rdivide"] {
            let provider = Box::leak(Box::new(BinaryProvider {
                owner: TestAllocationOwner::new(),
                calls: AtomicUsize::new(0),
                alias,
            }));
            let _selected = ThreadProviderGuard::set(Some(provider));
            let left = provider
                .owner
                .allocate_zeroed(vec![2, 1], NumericElementType::F64, GpuTensorStorage::Real)
                .unwrap();
            let right = provider
                .owner
                .allocate_zeroed(vec![2, 1], NumericElementType::F64, GpuTensorStorage::Real)
                .unwrap();
            let original = [
                left.handle.wire_descriptor(),
                right.handle.wire_descriptor(),
            ];
            let args = [
                Value::GpuTensor(left.handle.clone()),
                Value::GpuTensor(right.handle.clone()),
            ];
            let error = match operation {
                "times" => block_on(elementwise_mul(&args[0], &args[1])),
                _ => block_on(elementwise_div(&args[0], &args[1])),
            }
            .expect_err("terminal provider failure or invalid alias");
            assert_eq!(provider.calls.load(Ordering::SeqCst), 1);
            assert_eq!(error.gpu_gather_retry, crate::GpuGatherRetry::Never);
            if !alias {
                let mut cause: &(dyn std::error::Error + 'static) = &error;
                while !cause.is::<BinaryDeviceFailure>() {
                    cause = cause
                        .source()
                        .expect("original typed binary cause retained");
                }
            } else {
                assert!(error.message().contains("invalid binary output"));
            }
            assert_eq!(
                [
                    left.handle.wire_descriptor(),
                    right.handle.wire_descriptor()
                ],
                original
            );
            left.handle.allocation_lease().validate_live().unwrap();
            right.handle.allocation_lease().validate_live().unwrap();
            assert_eq!(left.probe.retirements(), 0);
            assert_eq!(right.probe.retirements(), 0);
        }
    }
}

#[test]
fn matrix_power_typed_exponent_parser_is_exact() {
    assert_eq!(
        matrix_power_exponent_from_int(&IntValue::U16(7)).unwrap(),
        7
    );
    assert!(matrix_power_exponent_from_int(&IntValue::U64(u64::MAX)).is_err());
    assert!(matrix_power_exponent_from_f64(f64::INFINITY).is_err());
    assert!(matrix_power_exponent_from_f64(i32::MAX as f64 + 1.0).is_err());
}

#[test]
fn scalar_power_reads_typed_complex_integer_storage_exactly() {
    let storage = runmat_value::IntegerComplexStorage::new(
        IntegerStorage::I16(vec![3]),
        IntegerStorage::I16(vec![4]),
    )
    .expect("complex integer storage");
    let tensor =
        runmat_value::ComplexTensor::new_integer(storage, vec![1, 1]).expect("complex tensor");

    let result =
        scalar_power_value(&Value::ComplexTensor(tensor), &Value::Num(1.0)).expect("scalar power");
    match result {
        Value::Complex(re, im) => {
            assert!((re - 3.0).abs() < 1e-12);
            assert!((im - 4.0).abs() < 1e-12);
        }
        other => panic!("expected complex scalar, got {other:?}"),
    }
}

fn mirrorless_complex_integer_tensor(
    real: Vec<i16>,
    imag: Vec<i16>,
    shape: Vec<usize>,
) -> runmat_value::ComplexTensor {
    let storage = runmat_value::IntegerComplexStorage::new(
        IntegerStorage::I16(real),
        IntegerStorage::I16(imag),
    )
    .expect("complex integer storage");

    runmat_value::ComplexTensor::new_integer(storage, shape).expect("complex tensor")
}

#[test]
fn elementwise_mul_reads_typed_complex_integer_storage_exactly() {
    let lhs = mirrorless_complex_integer_tensor(vec![3, -2], vec![4, 5], vec![1, 2]);
    let rhs = mirrorless_complex_integer_tensor(vec![1, 6], vec![-2, 1], vec![1, 2]);

    let Value::ComplexTensor(result) = block_on(elementwise_mul(
        &Value::ComplexTensor(lhs),
        &Value::ComplexTensor(rhs),
    ))
    .expect("mul") else {
        panic!("expected complex tensor");
    };
    assert_eq!(result.shape(), [1, 2]);
    assert_eq!(result.materialize_f64(), vec![(11.0, -2.0), (-17.0, 28.0)]);
}

#[test]
fn elementwise_mul_preserves_native_complex_single_and_nd_shape() {
    let shape = vec![1, 2, 1];
    let lhs = ComplexTensor::from_f32(vec![(1.0, 2.0), (-2.0, 1.0)], shape.clone()).unwrap();
    let rhs = ComplexTensor::from_f32(vec![(3.0, -1.0), (4.0, 2.0)], shape.clone()).unwrap();
    let Value::ComplexTensor(result) = block_on(elementwise_mul(
        &Value::ComplexTensor(lhs),
        &Value::ComplexTensor(rhs),
    ))
    .expect("mul") else {
        panic!("expected complex tensor");
    };
    assert_eq!(result.shape(), shape);
    assert_eq!(
        result.as_f32_slice().map(|values| values
            .iter()
            .copied()
            .map(<(f32, f32)>::from)
            .collect::<Vec<_>>()),
        Some(vec![(5.0, 5.0), (-10.0, 0.0)])
    );
}

#[test]
fn elementwise_mul_mixed_complex_floating_returns_single() {
    let single = ComplexTensor::from_f32(vec![(1.0, 2.0)], vec![1, 1]).unwrap();
    let double = ComplexTensor::new(vec![(3.0, -1.0)], vec![1, 1]).unwrap();
    for (lhs, rhs) in [
        (single.clone(), double.clone()),
        (double.clone(), single.clone()),
    ] {
        let Value::ComplexTensor(result) = block_on(elementwise_mul(
            &Value::ComplexTensor(lhs),
            &Value::ComplexTensor(rhs),
        ))
        .expect("mul") else {
            panic!("expected complex tensor");
        };
        assert_eq!(
            result.as_f32_slice().map(|values| values
                .iter()
                .copied()
                .map(<(f32, f32)>::from)
                .collect::<Vec<_>>()),
            Some(vec![(5.0, 5.0)])
        );
    }
}

#[test]
fn elementwise_mul_complex_single_by_double_scalar_returns_single() {
    let tensor = ComplexTensor::from_f32(vec![(1.0, 2.0), (-2.0, 1.0)], vec![1, 2]).unwrap();
    let Value::ComplexTensor(result) = block_on(elementwise_mul(
        &Value::ComplexTensor(tensor),
        &Value::Num(0.5),
    ))
    .expect("mul") else {
        panic!("expected complex tensor");
    };
    assert_eq!(
        result.as_f32_slice().map(|values| values
            .iter()
            .copied()
            .map(<(f32, f32)>::from)
            .collect::<Vec<_>>()),
        Some(vec![(0.5, 1.0), (-1.0, 0.5)])
    );
}

#[test]
fn elementwise_div_reads_typed_complex_integer_storage_exactly() {
    let lhs = mirrorless_complex_integer_tensor(vec![3, -2], vec![4, 5], vec![1, 2]);

    let Value::ComplexTensor(result) = block_on(elementwise_div(
        &Value::ComplexTensor(lhs),
        &Value::Num(2.0),
    ))
    .expect("div") else {
        panic!("expected complex tensor");
    };
    assert_eq!(result.shape(), [1, 2]);
    assert_eq!(result.materialize_f64(), vec![(1.5, 2.0), (-1.0, 2.5)]);
}

#[test]
fn elementwise_div_preserves_native_complex_single_and_nd_shape() {
    let shape = vec![1, 2, 1];
    let lhs = ComplexTensor::from_f32(vec![(5.0, 5.0), (-10.0, 0.0)], shape.clone()).unwrap();
    let rhs = ComplexTensor::from_f32(vec![(3.0, -1.0), (4.0, 2.0)], shape.clone()).unwrap();
    let Value::ComplexTensor(result) = block_on(elementwise_div(
        &Value::ComplexTensor(lhs),
        &Value::ComplexTensor(rhs),
    ))
    .expect("div") else {
        panic!("expected complex tensor");
    };
    assert_eq!(result.shape(), shape);
    assert_eq!(
        result.as_f32_slice().map(|values| values
            .iter()
            .copied()
            .map(<(f32, f32)>::from)
            .collect::<Vec<_>>()),
        Some(vec![(1.0, 2.0), (-2.0, 1.0)])
    );
}

#[test]
fn elementwise_div_mixed_complex_floating_returns_single() {
    let single = ComplexTensor::from_f32(vec![(5.0, 5.0)], vec![1, 1]).unwrap();
    let double = ComplexTensor::new(vec![(3.0, -1.0)], vec![1, 1]).unwrap();
    let Value::ComplexTensor(result) = block_on(elementwise_div(
        &Value::ComplexTensor(single),
        &Value::ComplexTensor(double),
    ))
    .expect("div") else {
        panic!("expected complex tensor");
    };
    assert_eq!(
        result.as_f32_slice().map(|values| values
            .iter()
            .copied()
            .map(<(f32, f32)>::from)
            .collect::<Vec<_>>()),
        Some(vec![(1.0, 2.0)])
    );
}

#[test]
fn elementwise_div_complex_single_scalar_paths_preserve_single() {
    let tensor = ComplexTensor::from_f32(vec![(2.0, 4.0)], vec![1, 1]).unwrap();
    let Value::ComplexTensor(by_scalar) = block_on(elementwise_div(
        &Value::ComplexTensor(tensor.clone()),
        &Value::Num(2.0),
    ))
    .expect("div") else {
        panic!("expected complex tensor");
    };
    assert_eq!(
        by_scalar.as_f32_slice().map(|values| values
            .iter()
            .copied()
            .map(<(f32, f32)>::from)
            .collect::<Vec<_>>()),
        Some(vec![(1.0, 2.0)])
    );
    let Value::ComplexTensor(scalar_by) = block_on(elementwise_div(
        &Value::Num(10.0),
        &Value::ComplexTensor(tensor),
    ))
    .expect("div") else {
        panic!("expected complex tensor");
    };
    assert_eq!(
        scalar_by.as_f32_slice().map(|values| values
            .iter()
            .copied()
            .map(<(f32, f32)>::from)
            .collect::<Vec<_>>()),
        Some(vec![(1.0, -2.0)])
    );
}

#[test]
fn elementwise_pow_reads_typed_complex_integer_storage_exactly() {
    let base = mirrorless_complex_integer_tensor(vec![3, 1], vec![4, -2], vec![1, 2]);

    let Value::ComplexTensor(result) =
        elementwise_pow(&Value::ComplexTensor(base), &Value::Num(2.0)).expect("pow")
    else {
        panic!("expected complex tensor");
    };
    assert_eq!(result.shape(), [1, 2]);
    assert!((result.materialize_f64()[0].0 + 7.0).abs() < 1e-12);
    assert!((result.materialize_f64()[0].1 - 24.0).abs() < 1e-12);
    assert!((result.materialize_f64()[1].0 + 3.0).abs() < 1e-12);
    assert!((result.materialize_f64()[1].1 + 4.0).abs() < 1e-12);
}

#[test]
fn elementwise_pow_preserves_native_complex_single_and_nd_shape() {
    let shape = vec![1, 2, 1];
    let base = ComplexTensor::from_f32(vec![(1.0, 2.0), (2.0, -1.0)], shape.clone()).unwrap();
    let exponent = ComplexTensor::from_f32(vec![(2.0, 0.0), (2.0, 0.0)], shape.clone()).unwrap();
    let Value::ComplexTensor(result) =
        elementwise_pow(&Value::ComplexTensor(base), &Value::ComplexTensor(exponent))
            .expect("power")
    else {
        panic!("expected complex tensor");
    };
    assert_eq!(result.shape(), shape);
    let values = result.as_f32_slice().expect("single storage");
    for (actual, expected) in values.iter().zip([(-3.0, 4.0), (3.0, -4.0)]) {
        assert!((actual.0 - expected.0).abs() < 1e-5);
        assert!((actual.1 - expected.1).abs() < 1e-5);
    }
}

#[test]
fn elementwise_pow_mixed_complex_floating_returns_single() {
    let single = ComplexTensor::from_f32(vec![(1.0, 2.0)], vec![1, 1]).unwrap();
    let double = ComplexTensor::new(vec![(2.0, 0.0)], vec![1, 1]).unwrap();
    for (base, exponent) in [
        (single.clone(), double.clone()),
        (double.clone(), single.clone()),
    ] {
        let Value::ComplexTensor(result) =
            elementwise_pow(&Value::ComplexTensor(base), &Value::ComplexTensor(exponent))
                .expect("power")
        else {
            panic!("expected complex tensor");
        };
        assert!(result.as_f32_slice().is_some());
    }
}

#[test]
fn elementwise_pow_complex_single_scalar_paths_preserve_single() {
    let tensor = ComplexTensor::from_f32(vec![(1.0, 2.0)], vec![1, 1]).unwrap();
    let Value::ComplexTensor(tensor_base) =
        elementwise_pow(&Value::ComplexTensor(tensor.clone()), &Value::Num(2.0)).expect("power")
    else {
        panic!("expected complex tensor");
    };
    let value = tensor_base.as_f32_slice().expect("single storage")[0];
    assert!((value.0 + 3.0).abs() < 1e-5);
    assert!((value.1 - 4.0).abs() < 1e-5);

    let Value::ComplexTensor(tensor_exponent) =
        elementwise_pow(&Value::Num(2.0), &Value::ComplexTensor(tensor)).expect("power")
    else {
        panic!("expected complex tensor");
    };
    assert!(tensor_exponent.as_f32_slice().is_some());
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn test_elementwise_mul_scalars() {
    assert_eq!(
        block_on(elementwise_mul(&Value::Num(3.0), &Value::Num(4.0))).unwrap(),
        Value::Num(12.0)
    );
    assert_eq!(
        block_on(elementwise_mul(
            &Value::Int(runmat_value::IntValue::I32(3)),
            &Value::Num(4.5)
        ))
        .unwrap(),
        Value::Int(runmat_value::IntValue::I32(14))
    );
}

#[test]
fn elementwise_mul_preserves_native_single_and_nd_shape() {
    let shape = vec![1, 2, 2];
    let tensor = Tensor::from_f32(vec![1.0, 2.0, 3.0, 4.0], shape.clone()).unwrap();
    let Value::Tensor(result) =
        block_on(elementwise_mul(&Value::Tensor(tensor), &Value::Num(0.5))).expect("mul")
    else {
        panic!("expected tensor");
    };
    assert_eq!(result.shape(), shape);
    assert_eq!(
        result.into_numeric_storage().expect("storage"),
        NumericStorage::F32(vec![0.5, 1.0, 1.5, 2.0])
    );
}

#[test]
fn elementwise_mul_mixed_floating_tensors_returns_single() {
    let single = Tensor::from_f32(vec![1.5, -2.0], vec![1, 2]).unwrap();
    let double = Tensor::new(vec![2.0, 4.0], vec![1, 2]).unwrap();
    for (lhs, rhs) in [
        (single.clone(), double.clone()),
        (double.clone(), single.clone()),
    ] {
        let Value::Tensor(result) =
            block_on(elementwise_mul(&Value::Tensor(lhs), &Value::Tensor(rhs))).expect("mul")
        else {
            panic!("expected tensor");
        };
        assert_eq!(
            result.into_numeric_storage().expect("storage"),
            NumericStorage::F32(vec![3.0, -8.0])
        );
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn test_elementwise_mul_matrix_scalar() {
    let matrix = Tensor::new_2d(vec![1.0, 2.0, 3.0, 4.0], 2, 2).unwrap();
    let result = block_on(elementwise_mul(&Value::Tensor(matrix), &Value::Num(2.0))).unwrap();

    if let Value::Tensor(m) = result {
        assert_eq!(m.materialize_f64(), vec![2.0, 4.0, 6.0, 8.0]);
        assert_eq!(m.rows(), 2);
        assert_eq!(m.cols(), 2);
    } else {
        panic!("Expected matrix result");
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn test_elementwise_mul_matrices() {
    let m1 = Tensor::new_2d(vec![1.0, 2.0, 3.0, 4.0], 2, 2).unwrap();
    let m2 = Tensor::new_2d(vec![2.0, 3.0, 4.0, 5.0], 2, 2).unwrap();
    let result = block_on(elementwise_mul(&Value::Tensor(m1), &Value::Tensor(m2))).unwrap();

    if let Value::Tensor(m) = result {
        assert_eq!(m.materialize_f64(), vec![2.0, 6.0, 12.0, 20.0]);
    } else {
        panic!("Expected matrix result");
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn test_elementwise_div_with_zero() {
    let result = block_on(elementwise_div(&Value::Num(5.0), &Value::Num(0.0))).unwrap();
    if let Value::Num(n) = result {
        assert!(n.is_infinite() && n.is_sign_positive());
    } else {
        panic!("Expected numeric result");
    }
}

#[test]
fn elementwise_div_preserves_native_single_and_nd_shape() {
    let shape = vec![1, 2, 2];
    let tensor = Tensor::from_f32(vec![1.0, -2.0, 0.0, 4.0], shape.clone()).unwrap();
    let Value::Tensor(result) =
        block_on(elementwise_div(&Value::Tensor(tensor), &Value::Num(2.0))).expect("div")
    else {
        panic!("expected tensor");
    };
    assert_eq!(result.shape(), shape);
    assert_eq!(
        result.into_numeric_storage().expect("storage"),
        NumericStorage::F32(vec![0.5, -1.0, 0.0, 2.0])
    );
}

#[test]
fn elementwise_div_mixed_floating_tensors_returns_single() {
    let single = Tensor::from_f32(vec![2.0, -8.0], vec![1, 2]).unwrap();
    let double = Tensor::new(vec![4.0, 2.0], vec![1, 2]).unwrap();

    let Value::Tensor(left_single) = block_on(elementwise_div(
        &Value::Tensor(single.clone()),
        &Value::Tensor(double.clone()),
    ))
    .expect("div") else {
        panic!("expected tensor");
    };
    assert_eq!(
        left_single.into_numeric_storage().expect("storage"),
        NumericStorage::F32(vec![0.5, -4.0])
    );

    let Value::Tensor(right_single) = block_on(elementwise_div(
        &Value::Tensor(double),
        &Value::Tensor(single),
    ))
    .expect("div") else {
        panic!("expected tensor");
    };
    assert_eq!(
        right_single.into_numeric_storage().expect("storage"),
        NumericStorage::F32(vec![2.0, -0.25])
    );
}

#[test]
fn elementwise_div_native_single_preserves_zero_policy() {
    let tensor = Tensor::from_f32(vec![2.0, -2.0, 0.0], vec![1, 3]).unwrap();
    let Value::Tensor(result) =
        block_on(elementwise_div(&Value::Tensor(tensor), &Value::Num(0.0))).expect("div")
    else {
        panic!("expected tensor");
    };
    let NumericStorage::F32(values) = result.into_numeric_storage().expect("storage") else {
        panic!("expected single storage");
    };
    assert!(values[0].is_infinite() && values[0].is_sign_positive());
    assert!(values[1].is_infinite() && values[1].is_sign_negative());
    assert!(values[2].is_infinite() && values[2].is_sign_positive());
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn test_elementwise_pow() {
    let matrix = Tensor::new_2d(vec![2.0, 3.0, 4.0, 5.0], 2, 2).unwrap();
    let result = elementwise_pow(&Value::Tensor(matrix), &Value::Num(2.0)).unwrap();

    if let Value::Tensor(m) = result {
        assert_eq!(m.materialize_f64(), vec![4.0, 9.0, 16.0, 25.0]);
    } else {
        panic!("Expected matrix result");
    }
}

#[test]
fn elementwise_pow_preserves_native_single_and_nd_shape() {
    let shape = vec![1, 2, 2];
    let tensor = Tensor::from_f32(vec![2.0, 3.0, 4.0, 5.0], shape.clone()).unwrap();
    let Value::Tensor(result) =
        elementwise_pow(&Value::Tensor(tensor), &Value::Num(2.0)).expect("power")
    else {
        panic!("expected tensor");
    };
    assert_eq!(result.shape(), shape);
    assert_eq!(
        result.into_numeric_storage().expect("storage"),
        NumericStorage::F32(vec![4.0, 9.0, 16.0, 25.0])
    );
}

#[test]
fn elementwise_pow_mixed_floating_tensors_returns_single() {
    let single = Tensor::from_f32(vec![2.0, 4.0], vec![1, 2]).unwrap();
    let double = Tensor::new(vec![3.0, 0.5], vec![1, 2]).unwrap();

    let Value::Tensor(single_base) = elementwise_pow(
        &Value::Tensor(single.clone()),
        &Value::Tensor(double.clone()),
    )
    .expect("power") else {
        panic!("expected tensor");
    };
    assert_eq!(
        single_base.into_numeric_storage().expect("storage"),
        NumericStorage::F32(vec![8.0, 2.0])
    );

    let Value::Tensor(single_exponent) =
        elementwise_pow(&Value::Tensor(double), &Value::Tensor(single)).expect("power")
    else {
        panic!("expected tensor");
    };
    assert_eq!(
        single_exponent.into_numeric_storage().expect("storage"),
        NumericStorage::F32(vec![9.0, 0.0625])
    );
}

#[test]
fn elementwise_pow_double_scalar_base_with_single_exponent_returns_single() {
    let exponent = Tensor::from_f32(vec![1.0, 2.0, 3.0], vec![1, 3]).unwrap();
    let Value::Tensor(result) =
        elementwise_pow(&Value::Num(2.0), &Value::Tensor(exponent)).expect("power")
    else {
        panic!("expected tensor");
    };
    assert_eq!(
        result.into_numeric_storage().expect("storage"),
        NumericStorage::F32(vec![2.0, 4.0, 8.0])
    );
}

#[test]
fn elementwise_neg_preserves_all_typed_integer_classes_and_shape() {
    let cases = [
        (
            IntegerStorage::I8(vec![i8::MIN, -2, 0, i8::MAX]),
            IntegerStorage::I8(vec![i8::MAX, 2, 0, -i8::MAX]),
        ),
        (
            IntegerStorage::I16(vec![i16::MIN, -2, 0, i16::MAX]),
            IntegerStorage::I16(vec![i16::MAX, 2, 0, -i16::MAX]),
        ),
        (
            IntegerStorage::I32(vec![i32::MIN, -2, 0, i32::MAX]),
            IntegerStorage::I32(vec![i32::MAX, 2, 0, -i32::MAX]),
        ),
        (
            IntegerStorage::I64(vec![i64::MIN, -2, 0, i64::MAX]),
            IntegerStorage::I64(vec![i64::MAX, 2, 0, -i64::MAX]),
        ),
        (
            IntegerStorage::U8(vec![0, 2, u8::MAX]),
            IntegerStorage::U8(vec![0, 0, 0]),
        ),
        (
            IntegerStorage::U16(vec![0, 2, u16::MAX]),
            IntegerStorage::U16(vec![0, 0, 0]),
        ),
        (
            IntegerStorage::U32(vec![0, 2, u32::MAX]),
            IntegerStorage::U32(vec![0, 0, 0]),
        ),
        (
            IntegerStorage::U64(vec![0, 2, u64::MAX]),
            IntegerStorage::U64(vec![0, 0, 0]),
        ),
    ];
    for (input, expected) in cases {
        let shape = vec![1, expected.len(), 1];
        let tensor = Tensor::new_integer(input, shape.clone()).expect("integer tensor");
        let Value::Tensor(result) = elementwise_neg(&Value::Tensor(tensor)).expect("neg") else {
            panic!("expected tensor");
        };
        assert_eq!(result.shape(), shape);
        assert_eq!(result.integer_storage(), Some(&expected));
    }
}

#[test]
fn elementwise_neg_preserves_scalar_integer_class() {
    assert_eq!(
        elementwise_neg(&Value::Int(IntValue::I64(i64::MIN))).expect("neg"),
        Value::Int(IntValue::I64(i64::MAX))
    );
    assert_eq!(
        elementwise_neg(&Value::Int(IntValue::U64(u64::MAX))).expect("neg"),
        Value::Int(IntValue::U64(0))
    );
}

#[test]
fn elementwise_neg_preserves_native_single_storage_and_shape() {
    let shape = vec![1, 2, 2];
    let tensor = Tensor::from_f32(vec![1.25, -2.5, f32::INFINITY, -0.0], shape.clone()).unwrap();
    let Value::Tensor(result) = elementwise_neg(&Value::Tensor(tensor)).expect("neg") else {
        panic!("expected tensor");
    };
    assert_eq!(result.shape(), shape);
    assert_eq!(
        result.into_numeric_storage().expect("storage"),
        NumericStorage::F32(vec![-1.25, 2.5, f32::NEG_INFINITY, 0.0])
    );
}

#[test]
fn transitional_elementwise_helpers_preserve_exact_integer_storage() {
    let lhs = Tensor::new_integer(
        IntegerStorage::U64(vec![u64::MAX, (1_u64 << 63) + 1]),
        vec![1, 2],
    )
    .expect("lhs");
    let rhs = Tensor::new_integer(IntegerStorage::U64(vec![1, 2]), vec![1, 2]).expect("rhs");

    let Value::Tensor(product) = block_on(elementwise_mul(
        &Value::Tensor(lhs.clone()),
        &Value::Tensor(rhs),
    ))
    .expect("mul") else {
        panic!("expected integer tensor product");
    };
    assert_eq!(
        product.integer_storage(),
        Some(&IntegerStorage::U64(vec![u64::MAX, u64::MAX]))
    );

    let Value::Tensor(quotient) =
        block_on(elementwise_div(&Value::Tensor(lhs), &Value::Num(2.0))).expect("div")
    else {
        panic!("expected integer tensor quotient");
    };
    assert_eq!(
        quotient.integer_storage(),
        Some(&IntegerStorage::U64(vec![1_u64 << 63, (1_u64 << 62) + 1]))
    );
}

#[test]
fn elementwise_integer_operations_read_typed_storage_not_poisoned_mirrors() {
    let input =
        Tensor::new_integer(IntegerStorage::I64(vec![2, 3]), vec![1, 2]).expect("integer tensor");

    let Value::Tensor(product) = block_on(elementwise_mul(
        &Value::Tensor(input.clone()),
        &Value::Num(0.5),
    ))
    .expect("product") else {
        panic!("expected tensor");
    };
    assert_eq!(
        product.integer_storage(),
        Some(&IntegerStorage::I64(vec![1, 2]))
    );

    let Value::Tensor(quotient) = block_on(elementwise_div(
        &Value::Num(6.0),
        &Value::Tensor(input.clone()),
    ))
    .expect("quotient") else {
        panic!("expected tensor");
    };
    assert_eq!(
        quotient.integer_storage(),
        Some(&IntegerStorage::I64(vec![3, 2]))
    );

    let error = elementwise_pow(&Value::Tensor(input), &Value::Num(0.5))
        .expect_err("fractional integer exponent must reject");
    assert!(error.contains("nonnegative integer values"));
}

#[test]
fn transitional_power_helpers_preserve_exact_scalar_and_array_integers() {
    let scalar_power =
        power(&Value::Int(IntValue::U64(u64::MAX)), &Value::Num(1.0)).expect("scalar power");
    assert_eq!(scalar_power, Value::Int(IntValue::U64(u64::MAX)));

    let scalar_tensor = Tensor::new_integer(IntegerStorage::U64(vec![u64::MAX]), vec![1, 1])
        .expect("scalar tensor");
    let scalar_tensor_power =
        power(&Value::Tensor(scalar_tensor), &Value::Num(1.0)).expect("tensor scalar power");
    assert_eq!(scalar_tensor_power, Value::Int(IntValue::U64(u64::MAX)));

    let complex_base =
        Tensor::new_integer(IntegerStorage::U8(vec![3]), vec![1, 1]).expect("complex base");
    let complex_power = power(&Value::Tensor(complex_base), &Value::Complex(1.0, 0.0))
        .expect("complex exponent power");
    let Value::Complex(re, im) = complex_power else {
        panic!("expected complex scalar");
    };
    assert!((re - 3.0).abs() < 1e-12);
    assert_eq!(im, 0.0);

    let base =
        Tensor::new_integer(IntegerStorage::U64(vec![u64::MAX, 2]), vec![1, 2]).expect("base");
    let exponent =
        Tensor::new_integer(IntegerStorage::U64(vec![1, 64]), vec![1, 2]).expect("exponent");
    let Value::Tensor(result) =
        elementwise_pow(&Value::Tensor(base), &Value::Tensor(exponent)).expect("pow")
    else {
        panic!("expected integer tensor power");
    };
    assert_eq!(
        result.integer_storage(),
        Some(&IntegerStorage::U64(vec![u64::MAX, u64::MAX]))
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn test_dimension_mismatch() {
    let m1 = Tensor::new_2d(vec![1.0, 2.0], 1, 2).unwrap();
    let m2 = Tensor::new_2d(vec![1.0, 2.0, 3.0, 4.0], 2, 2).unwrap();

    assert!(block_on(elementwise_mul(&Value::Tensor(m1), &Value::Tensor(m2))).is_err());
}
