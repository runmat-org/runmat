use super::*;
use futures::executor::block_on;
use runmat_value::{IntValue, LogicalArray};

use crate::builtins::common::test_support;

fn call(value: Value) -> BuiltinResult<Value> {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    block_on(super::cospi_builtin(value))
}

fn expect_num(value: Value) -> f64 {
    match value {
        Value::Num(value) => value,
        other => panic!("expected scalar result, got {other:?}"),
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn descriptor_covers_core_form() {
    assert_eq!(COSPI_DESCRIPTOR.signatures[0].label, "Y = cospi(X)");
    assert_eq!(COSPI_INTEGER_CAPABILITIES[0].inputs[0].classes.len(), 8);
}

#[test]
fn integer_logical_and_character_extensions_are_exact_and_gated() {
    let _strict = crate::compatibility::push_runmat_extensions_enabled(false);
    let err = block_on(super::cospi_builtin(Value::Int(IntValue::U64(u64::MAX))))
        .expect_err("strict mode rejects integer extension");
    assert_eq!(
        err.identifier(),
        COSPI_INTEGER_INPUT_EXTENSION.error_identifier
    );
    drop(_strict);
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    for (value, expected) in [
        (IntValue::I8(i8::MIN), 1.0),
        (IntValue::I16(i16::MIN), 1.0),
        (IntValue::I32(i32::MIN), 1.0),
        (IntValue::I64(i64::MIN), 1.0),
        (IntValue::U8(u8::MAX), -1.0),
        (IntValue::U16(u16::MAX), -1.0),
        (IntValue::U32(u32::MAX), -1.0),
        (IntValue::U64(u64::MAX), -1.0),
    ] {
        assert_eq!(
            expect_num(block_on(super::cospi_builtin(Value::Int(value))).unwrap()),
            expected
        );
    }

    let logical = LogicalArray::new(vec![0, 1], vec![1, 2]).unwrap();
    let Value::Tensor(out) = call(Value::LogicalArray(logical)).unwrap() else {
        panic!("expected tensor");
    };
    assert_eq!(out.materialize_f64(), vec![1.0, -1.0]);

    let Value::Tensor(out) = call(Value::CharArray(CharArray::new_row("AB"))).unwrap() else {
        panic!("expected character result tensor");
    };
    assert_eq!(out.shape(), &[1, 2]);
    assert_eq!(out.materialize_f64(), vec![-1.0, 1.0]);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn real_and_complex_single_preserve_class() {
    let Value::Tensor(real) = block_on(super::cospi_builtin(Value::Tensor(
        Tensor::from_f32(vec![0.0, 0.5], vec![2, 1]).unwrap(),
    )))
    .unwrap() else {
        panic!("expected single tensor")
    };
    assert_eq!(real.numeric_dtype(), NumericDType::F32);
    let Value::ComplexTensor(complex) = block_on(super::cospi_builtin(Value::ComplexTensor(
        ComplexTensor::from_f32(vec![(0.5, 1.0)], vec![1, 1]).unwrap(),
    )))
    .unwrap() else {
        panic!("expected complex tensor")
    };
    assert_eq!(complex.numeric_dtype(), NumericDType::F32);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn scalar_exact_values() {
    assert_eq!(expect_num(call(Value::Num(0.0)).unwrap()), 1.0);
    assert_eq!(expect_num(call(Value::Num(0.5)).unwrap()), 0.0);
    assert_eq!(expect_num(call(Value::Num(1.0)).unwrap()), -1.0);
    assert_eq!(expect_num(call(Value::Num(1.5)).unwrap()), 0.0);
    assert_eq!(expect_num(call(Value::Num(-0.5)).unwrap()), 0.0);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn tensor_preserves_shape_and_exact_values() {
    let tensor = Tensor::new(vec![0.0, 0.5, 1.0, 1.5, 2.0], vec![1, 5]).unwrap();
    let Value::Tensor(out) = call(Value::Tensor(tensor)).unwrap() else {
        panic!("expected tensor");
    };
    assert_eq!(out.shape(), &[1, 5]);
    assert_eq!(out.materialize_f64(), vec![1.0, 0.0, -1.0, 0.0, 1.0]);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn rank_zero_and_rank_one_real_and_complex_inputs_keep_projection() {
    assert_eq!(
        call(Value::Tensor(Tensor::new(vec![0.5], Vec::new()).unwrap())).unwrap(),
        Value::Num(0.0)
    );
    let Value::Tensor(real) =
        call(Value::Tensor(Tensor::new(vec![0.0, 0.5], vec![2]).unwrap())).unwrap()
    else {
        panic!("expected rank-one real tensor");
    };
    assert_eq!(real.shape(), &[2]);
    assert_eq!(real.materialize_f64(), vec![1.0, 0.0]);

    let Value::Complex(re, im) = call(Value::ComplexTensor(
        ComplexTensor::new(vec![(0.0, 0.0)], Vec::new()).unwrap(),
    ))
    .unwrap() else {
        panic!("expected complex scalar");
    };
    assert_eq!((re, im), (1.0, 0.0));
    let Value::ComplexTensor(complex) = call(Value::ComplexTensor(
        ComplexTensor::new(vec![(0.0, 0.0), (0.5, 0.0)], vec![2]).unwrap(),
    ))
    .unwrap() else {
        panic!("expected rank-one complex tensor");
    };
    assert_eq!(complex.shape(), &[2]);
    assert_eq!(complex.materialize_f64(), vec![(1.0, 0.0), (0.0, 0.0)]);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn complex_inputs_use_analytic_extension() {
    let Value::Complex(re, im) = call(Value::Complex(0.5, 1.0)).unwrap() else {
        panic!("expected complex");
    };
    assert_eq!(re, 0.0);
    assert!((im + std::f64::consts::PI.sinh()).abs() < 1e-12);
}

#[test]
fn complex_exact_zero_component_survives_overflowing_imaginary_scale() {
    let Value::Complex(re, im) = call(Value::Complex(0.5, f64::INFINITY)).unwrap() else {
        panic!("expected complex");
    };
    assert_eq!(re, 0.0);
    assert!(im.is_infinite() && im.is_sign_negative());
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn gpu_fallback_restores_output_to_owner() {
    assert_eq!(GPU_SPEC.residency, ResidencyPolicy::NewHandle);
    test_support::with_test_provider(|provider| {
        let tensor = Tensor::new(vec![0.0, 0.5, 1.0], vec![1, 3]).unwrap();
        let handle = provider
            .upload(&runmat_accelerate_api::HostTensorView {
                data: &tensor.materialize_f64(),
                shape: tensor.shape(),
            })
            .expect("upload");
        let Value::GpuTensor(out_handle) = call(Value::GpuTensor(handle)).unwrap() else {
            panic!("expected owner-resident tensor");
        };
        assert_eq!(out_handle.device_id(), provider.device_id());
        let out = test_support::gather(Value::GpuTensor(out_handle)).expect("gather output");
        assert_eq!(out.materialize_f64(), vec![1.0, 0.0, -1.0]);
    });
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn cospi_reads_typed_integer_tensor_storage_exactly() {
    let tensor = Tensor::new_integer(
        runmat_value::IntegerStorage::I16(vec![-1, 0, 2]),
        vec![3, 1],
    )
    .expect("integer tensor");

    match call(Value::Tensor(tensor)).expect("cospi") {
        Value::Tensor(out) => {
            assert_eq!(out.shape(), &[3, 1]);
            assert_eq!(out.materialize_f64(), vec![-1.0, 1.0, 1.0]);
            assert!(out.integer_storage().is_none());
        }
        other => panic!("expected tensor result, got {other:?}"),
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn strings_are_rejected() {
    let err = call(Value::String("0.5".to_string().into())).unwrap_err();
    assert_eq!(err.identifier.as_deref(), Some("RunMat:cospi:InvalidInput"));
}
