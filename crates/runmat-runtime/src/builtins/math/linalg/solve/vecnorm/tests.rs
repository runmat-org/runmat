use super::*;
use crate::builtins::common::test_support;
use futures::executor::block_on;
#[cfg(feature = "wgpu")]
use runmat_accelerate_api::HostTensorView;
use runmat_value::{IntegerComplexStorage, IntegerStorage};

fn assert_close(actual: f64, expected: f64) {
    if actual.is_nan() && expected.is_nan() {
        return;
    }
    let diff = (actual - expected).abs();
    assert!(
        diff < 1e-10,
        "expected {expected}, got {actual} (diff {diff})"
    );
}

fn call(value: Value, rest: Vec<Value>) -> BuiltinResult<Value> {
    block_on(super::vecnorm_builtin(
        value,
        crate::builtins::common::test_support::builtin_arguments(rest),
    ))
}

#[test]
fn vecnorm_descriptor_covers_core_forms() {
    let labels: Vec<&str> = VECNORM_DESCRIPTOR
        .signatures
        .iter()
        .map(|signature| signature.label)
        .collect();
    assert!(labels.contains(&"N = vecnorm(A)"));
    assert!(labels.contains(&"N = vecnorm(A, p)"));
    assert!(labels.contains(&"N = vecnorm(A, p, dim)"));
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn vecnorm_matrix_defaults_to_columns() {
    let tensor = Tensor::new(
        vec![2.0, -1.0, -3.0, 0.0, 1.0, 3.0, 1.0, 0.0, 0.0],
        vec![3, 3],
    )
    .unwrap();
    let result = call(Value::Tensor(tensor), Vec::new()).expect("vecnorm");
    match result {
        Value::Tensor(out) => {
            assert_eq!(out.shape(), [1, 3]);
            assert_close(out.materialize_f64()[0], (4.0f64 + 1.0 + 9.0).sqrt());
            assert_close(out.materialize_f64()[1], (0.0f64 + 1.0 + 9.0).sqrt());
            assert_close(out.materialize_f64()[2], 1.0);
        }
        other => panic!("expected tensor, got {other:?}"),
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn vecnorm_rows_with_explicit_dim() {
    let tensor = Tensor::new(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]).unwrap();
    let result = call(
        Value::Tensor(tensor),
        vec![Value::Num(1.0), Value::Num(2.0)],
    )
    .expect("vecnorm");
    match result {
        Value::Tensor(out) => {
            assert_eq!(out.shape(), [2, 1]);
            assert_close(out.materialize_f64()[0], 4.0);
            assert_close(out.materialize_f64()[1], 6.0);
        }
        other => panic!("expected tensor, got {other:?}"),
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn vecnorm_accepts_fractional_positive_p() {
    let tensor = Tensor::new(vec![1.0, 4.0, 9.0], vec![3, 1]).unwrap();
    let result = call(Value::Tensor(tensor), vec![Value::Num(0.5)]).expect("vecnorm");
    match result {
        Value::Num(value) => {
            let expected = (1.0f64.sqrt() + 4.0f64.sqrt() + 9.0f64.sqrt()).powf(2.0);
            assert_close(value, expected);
        }
        other => panic!("expected scalar, got {other:?}"),
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn vecnorm_inf_uses_max_magnitude() {
    let tensor = Tensor::new(vec![2.0, -7.0, 4.0], vec![3, 1]).unwrap();
    let result = call(Value::Tensor(tensor), vec![Value::Num(f64::INFINITY)]).expect("vecnorm");
    match result {
        Value::Num(value) => assert_close(value, 7.0),
        other => panic!("expected scalar, got {other:?}"),
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn vecnorm_two_norm_multiple_infinities_returns_inf() {
    let tensor = Tensor::new(vec![f64::INFINITY, f64::INFINITY], vec![2, 1]).unwrap();
    let result = call(Value::Tensor(tensor), Vec::new()).expect("vecnorm");
    match result {
        Value::Num(value) => assert!(value.is_infinite() && value.is_sign_positive()),
        other => panic!("expected scalar, got {other:?}"),
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn vecnorm_large_p_norm_uses_scaled_accumulation() {
    let tensor = Tensor::new(vec![1.0e200, 1.0e200], vec![2, 1]).unwrap();
    let result = call(Value::Tensor(tensor), vec![Value::Num(3.0)]).expect("vecnorm");
    match result {
        Value::Num(value) => {
            let expected = 1.0e200 * 2.0f64.powf(1.0 / 3.0);
            let rel = ((value - expected) / expected).abs();
            assert!(rel < 1e-12, "expected {expected}, got {value}");
        }
        other => panic!("expected scalar, got {other:?}"),
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn vecnorm_tiny_p_norm_uses_scaled_accumulation() {
    let tensor = Tensor::new(vec![1.0e-200, 1.0e-200], vec![2, 1]).unwrap();
    let result = call(Value::Tensor(tensor), vec![Value::Num(3.0)]).expect("vecnorm");
    match result {
        Value::Num(value) => {
            let expected = 1.0e-200 * 2.0f64.powf(1.0 / 3.0);
            let rel = ((value - expected) / expected).abs();
            assert!(rel < 1e-12, "expected {expected}, got {value}");
        }
        other => panic!("expected scalar, got {other:?}"),
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn vecnorm_complex_uses_magnitudes() {
    let tensor =
        ComplexTensor::new(vec![(3.0, 4.0), (5.0, 12.0), (8.0, 15.0)], vec![3, 1]).unwrap();
    let result = call(Value::ComplexTensor(tensor), Vec::new()).expect("vecnorm");
    match result {
        Value::Num(value) => assert_close(value, (25.0f64 + 169.0 + 289.0).sqrt()),
        other => panic!("expected scalar, got {other:?}"),
    }
}

#[test]
fn vecnorm_rejects_typed_complex_integer_inputs() {
    let tensor = ComplexTensor::new_integer(
        IntegerComplexStorage::new(
            IntegerStorage::U64(vec![u64::MAX]),
            IntegerStorage::U64(vec![1]),
        )
        .expect("storage"),
        vec![1, 1],
    )
    .expect("tensor");
    let err = call(Value::ComplexTensor(tensor), Vec::new())
        .expect_err("typed complex integer input must reject");
    assert!(err.message().contains("complex numbers with integer types"));
}

#[test]
fn vecnorm_reads_authoritative_integer_input_storage() {
    let _extensions = crate::compatibility::push_runmat_extensions_enabled(true);
    let tensor = Tensor::new_integer(IntegerStorage::I64(vec![i64::MIN, 0]), vec![2, 1])
        .expect("typed integer tensor");

    let result = call(Value::Tensor(tensor), Vec::new()).expect("vecnorm");
    match result {
        Value::Num(value) => assert_eq!(value, (i64::MIN as f64).abs()),
        other => panic!("expected scalar, got {other:?}"),
    }
}

#[test]
fn vecnorm_gates_integer_data_and_order_and_rejects_lossy_input() {
    let integer_data =
        || Value::Tensor(Tensor::new_integer(IntegerStorage::I16(vec![3, 4]), vec![2, 1]).unwrap());
    let floating_data = || Value::Tensor(Tensor::new(vec![3.0, 4.0], vec![2, 1]).unwrap());

    let compatibility = crate::compatibility::push_runmat_extensions_enabled(false);
    let error = call(integer_data(), Vec::new()).expect_err("integer A must be gated");
    assert_eq!(
        error.identifier(),
        VECNORM_INTEGER_INPUT_EXTENSION.error_identifier
    );
    let error = call(
        floating_data(),
        vec![Value::Int(runmat_value::IntValue::U8(1))],
    )
    .expect_err("integer p must be gated");
    assert_eq!(
        error.identifier(),
        VECNORM_INTEGER_ORDER_EXTENSION.error_identifier
    );
    drop(compatibility);

    let extensions = crate::compatibility::push_runmat_extensions_enabled(true);
    assert_eq!(call(integer_data(), Vec::new()).unwrap(), Value::Num(5.0));
    let wide = Value::Tensor(
        Tensor::new_integer(IntegerStorage::U64(vec![9_007_199_254_740_993]), vec![1, 1]).unwrap(),
    );
    let error = call(wide, Vec::new()).expect_err("lossy integer A must reject");
    assert!(error.message().contains("exactly representable as double"));
    drop(extensions);
}

#[test]
fn vecnorm_preserves_complex_single_output_class() {
    let tensor =
        ComplexTensor::from_f32(vec![(3.0, 4.0), (5.0, 12.0)], vec![2, 1]).expect("complex single");
    let result = call(Value::ComplexTensor(tensor), Vec::new()).expect("vecnorm");
    let Value::Tensor(result) = result else {
        panic!("expected tensor result");
    };
    assert_eq!(result.numeric_dtype(), NumericDType::F32);
    assert_eq!(result.materialize_f64(), vec![13.928_389_f32 as f64]);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn vecnorm_dim_beyond_rank_returns_abs_with_original_shape() {
    let tensor = Tensor::new(vec![-1.0, 2.0, -3.0, 4.0], vec![2, 2]).unwrap();
    let result = call(
        Value::Tensor(tensor),
        vec![Value::Num(2.0), Value::Num(3.0)],
    )
    .expect("vecnorm");
    match result {
        Value::Tensor(out) => {
            assert_eq!(out.shape(), [2, 2]);
            assert_eq!(out.materialize_f64(), vec![1.0, 2.0, 3.0, 4.0]);
        }
        other => panic!("expected tensor, got {other:?}"),
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn vecnorm_nan_propagates_within_each_vector() {
    let tensor = Tensor::new(vec![1.0, f64::NAN, 3.0, 4.0], vec![2, 2]).unwrap();
    let result = call(Value::Tensor(tensor), Vec::new()).expect("vecnorm");
    match result {
        Value::Tensor(out) => {
            assert!(out.materialize_f64()[0].is_nan());
            assert_close(out.materialize_f64()[1], 5.0);
        }
        other => panic!("expected tensor, got {other:?}"),
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn vecnorm_empty_dimension_returns_zero_norms() {
    let tensor = Tensor::new(Vec::new(), vec![0, 3]).unwrap();
    let result = call(Value::Tensor(tensor), Vec::new()).expect("vecnorm");
    match result {
        Value::Tensor(out) => {
            assert_eq!(out.shape(), [1, 3]);
            assert_eq!(out.materialize_f64(), vec![0.0, 0.0, 0.0]);
        }
        other => panic!("expected tensor, got {other:?}"),
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn vecnorm_rejects_nonpositive_p_and_bad_dim() {
    let tensor = Tensor::new(vec![1.0, 2.0], vec![2, 1]).unwrap();
    let err = call(Value::Tensor(tensor.clone()), vec![Value::Num(0.0)]).unwrap_err();
    assert_eq!(err.identifier(), VECNORM_ERROR_INVALID_ARGUMENT.identifier);
    assert!(err.message().contains("positive numeric scalar"));

    let err = call(
        Value::Tensor(tensor),
        vec![Value::Num(2.0), Value::Num(1.5)],
    )
    .unwrap_err();
    assert_eq!(err.identifier(), VECNORM_ERROR_INVALID_ARGUMENT.identifier);
    assert!(err.message().contains("positive integer"));
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn vecnorm_rejects_nonnumeric_p_and_dim() {
    let tensor = Tensor::new(vec![1.0, 2.0], vec![2, 1]).unwrap();
    let err = call(Value::Tensor(tensor.clone()), vec![Value::from("Inf")]).unwrap_err();
    assert_eq!(err.identifier(), VECNORM_ERROR_INVALID_ARGUMENT.identifier);
    assert!(err.message().contains("positive numeric scalar"));

    let err = call(
        Value::Tensor(tensor),
        vec![Value::Num(2.0), Value::Bool(true)],
    )
    .unwrap_err();
    assert_eq!(err.identifier(), VECNORM_ERROR_INVALID_ARGUMENT.identifier);
    assert!(err.message().contains("positive integer numeric scalar"));
}

#[test]
fn vecnorm_order_reads_typed_integer_tensor_storage_exactly() {
    let _extensions = crate::compatibility::push_runmat_extensions_enabled(true);
    let tensor = Tensor::new(vec![3.0, 4.0], vec![2, 1]).unwrap();
    let order = Tensor::new_integer(IntegerStorage::U16(vec![1]), vec![1, 1]).expect("typed order");

    let result = call(Value::Tensor(tensor), vec![Value::Tensor(order)]).expect("vecnorm");
    match result {
        Value::Num(value) => assert_close(value, 7.0),
        other => panic!("expected scalar, got {other:?}"),
    }
}

#[test]
fn vecnorm_order_uses_all_integer_storage_classes_exactly() {
    let storages = vec![
        IntegerStorage::I8(vec![1]),
        IntegerStorage::I16(vec![1]),
        IntegerStorage::I32(vec![1]),
        IntegerStorage::I64(vec![1]),
        IntegerStorage::U8(vec![1]),
        IntegerStorage::U16(vec![1]),
        IntegerStorage::U32(vec![1]),
        IntegerStorage::U64(vec![1]),
    ];
    for storage in storages {
        let order = Tensor::new_integer(storage, vec![1, 1]).expect("order");
        assert!(matches!(
            parse_order(&Value::Tensor(order)),
            Ok(NormOrder::One)
        ));
    }
}

#[test]
fn vecnorm_order_rejects_wide_integer_storage_instead_of_rounding() {
    let wide =
        Tensor::new_integer(IntegerStorage::U64(vec![u64::MAX]), vec![1, 1]).expect("wide order");
    assert!(parse_order(&Value::Tensor(wide)).is_err());
}

#[test]
fn vecnorm_dim_reads_typed_integer_tensor_storage_exactly() {
    let tensor = Tensor::new(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]).unwrap();
    let dim = Tensor::new_integer(IntegerStorage::U16(vec![2]), vec![1, 1]).expect("typed dim");

    let result = call(
        Value::Tensor(tensor),
        vec![Value::Num(2.0), Value::Tensor(dim)],
    )
    .expect("vecnorm");
    match result {
        Value::Tensor(out) => {
            assert_eq!(out.shape(), [2, 1]);
            assert_close(out.materialize_f64()[0], 10.0f64.sqrt());
            assert_close(out.materialize_f64()[1], 20.0f64.sqrt());
        }
        other => panic!("expected tensor, got {other:?}"),
    }

    let wide = 9_007_199_254_740_993_u64;
    let large_dim =
        Tensor::new_integer(IntegerStorage::U64(vec![wide]), vec![1, 1]).expect("large dim");
    match usize::try_from(wide) {
        Ok(expected) => assert_eq!(parse_dim(&Value::Tensor(large_dim)).unwrap(), expected),
        Err(_) => assert!(parse_dim(&Value::Tensor(large_dim)).is_err()),
    }
}

#[test]
fn vecnorm_rejects_negative_typed_integer_tensor_order_and_dim() {
    let _extensions = crate::compatibility::push_runmat_extensions_enabled(true);
    let tensor = Tensor::new(vec![1.0, 2.0], vec![2, 1]).unwrap();
    let order =
        Tensor::new_integer(IntegerStorage::I16(vec![-1]), vec![1, 1]).expect("typed order");
    let err = call(Value::Tensor(tensor.clone()), vec![Value::Tensor(order)]).unwrap_err();
    assert_eq!(err.identifier(), VECNORM_ERROR_INVALID_ARGUMENT.identifier);
    assert!(err.message().contains("positive numeric scalar"));

    let dim = Tensor::new_integer(IntegerStorage::I16(vec![-1]), vec![1, 1]).expect("typed dim");
    let err = call(
        Value::Tensor(tensor),
        vec![Value::Num(2.0), Value::Tensor(dim)],
    )
    .unwrap_err();
    assert_eq!(err.identifier(), VECNORM_ERROR_INVALID_ARGUMENT.identifier);
    assert!(err.message().contains("positive integer numeric scalar"));
}

#[test]
fn vecnorm_dim_rejects_unrepresentable_double_boundary_before_cast() {
    let boundary = if usize::BITS == 64 {
        usize::MAX as f64
    } else {
        (usize::MAX as f64) + 1.0
    };

    assert!(parse_dim(&Value::Num(boundary)).is_err());
    assert!(parse_dim(&Value::Num(1.5)).is_err());
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn vecnorm_preserves_single_for_array_outputs() {
    let tensor =
        Tensor::new_with_dtype(vec![3.0, 4.0, 5.0, 12.0], vec![2, 2], NumericDType::F32).unwrap();
    let result = call(Value::Tensor(tensor), Vec::new()).expect("vecnorm");
    match result {
        Value::Tensor(out) => {
            assert_eq!(out.numeric_dtype(), NumericDType::F32);
            assert_eq!(out.materialize_f64(), vec![5.0, 13.0]);
        }
        other => panic!("expected tensor, got {other:?}"),
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn vecnorm_gpu_roundtrip_matches_cpu() {
    test_support::with_test_provider(|provider| {
        let tensor = Tensor::new(vec![3.0, 4.0, 5.0, 12.0], vec![2, 2]).unwrap();
        let handle = gpu_helpers::upload_tensor(provider, &tensor).expect("upload");
        let result = call(Value::GpuTensor(handle), Vec::new()).expect("vecnorm");
        let gathered = test_support::gather(result).expect("gather");
        assert_eq!(gathered.shape(), [1, 2]);
        assert_eq!(gathered.numeric_dtype(), NumericDType::F64);
        assert_close(gathered.materialize_f64()[0], 5.0);
        assert_close(gathered.materialize_f64()[1], 13.0);
    });

    test_support::with_f32_test_provider(|provider| {
        let single = Tensor::from_f32(vec![3.0, 4.0, 5.0, 12.0], vec![2, 2]).expect("single");
        let handle = gpu_helpers::upload_tensor(provider, &single).expect("upload single");
        let result = call(Value::GpuTensor(handle), Vec::new()).expect("single vecnorm");
        let gathered = test_support::gather(result).expect("gather single");
        assert_eq!(gathered.shape(), [1, 2]);
        assert_eq!(gathered.numeric_dtype(), NumericDType::F32);
        assert_eq!(gathered.materialize_f64(), vec![5.0, 13.0]);
    });
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
#[cfg(feature = "wgpu")]
fn vecnorm_wgpu_matches_cpu() {
    if runmat_accelerate::backend::wgpu::provider::register_wgpu_provider(
        runmat_accelerate::backend::wgpu::provider::WgpuProviderOptions::default(),
    )
    .is_err()
    {
        tracing::warn!("skipping vecnorm_wgpu_matches_cpu: wgpu provider unavailable");
        return;
    }
    let tensor = Tensor::new(vec![3.0, 4.0, 5.0, 12.0], vec![2, 2]).unwrap();
    let cpu = vecnorm_real_tensor(
        &tensor,
        VecnormArgs {
            order: NormOrder::Two,
            dim: None,
        },
    )
    .expect("cpu vecnorm");

    let Some(provider) = runmat_accelerate_api::provider() else {
        tracing::warn!("skipping vecnorm_wgpu_matches_cpu: provider not registered");
        return;
    };
    let view = HostTensorView {
        data: &tensor.materialize_f64(),
        shape: tensor.shape(),
    };
    let handle = provider.upload(&view).expect("upload");
    let result = call(Value::GpuTensor(handle), Vec::new()).expect("vecnorm");
    let gathered = test_support::gather(result).expect("gather");
    assert_eq!(gathered.shape(), cpu.shape());
    for (actual, expected) in gathered
        .materialize_f64()
        .iter()
        .zip(cpu.materialize_f64().iter())
    {
        assert_close(*actual, *expected);
    }
}
