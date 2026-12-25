use super::*;
use crate::builtins::common::test_support;
use futures::executor::block_on;
use runmat_value::IntegerComplexStorage;

fn eval(args: &[Value], outputs: Option<usize>) -> BuiltinResult<NdgridEval> {
    block_on(evaluate(
        crate::call::FunctionArgumentView::from_slice(args),
        outputs,
    ))
}

fn output(eval: &NdgridEval, dim: usize) -> BuiltinResult<Value> {
    block_on(eval.output(dim))
}

fn call(args: Vec<Value>, outputs: Option<usize>) -> BuiltinResult<Value> {
    let _guard = crate::output_count::push_output_count(outputs).expect("output-count scope");
    block_on(ndgrid_builtin(
        crate::builtins::common::test_support::builtin_arguments(args),
    ))
}

fn tensor(data: Vec<f64>, shape: Vec<usize>) -> Tensor {
    Tensor::new(data, shape).unwrap()
}

#[test]
fn resident_logical_axes_preserve_producer_intent_without_transfers() {
    test_support::with_test_provider(|provider| {
        let x = provider
            .upload_logical(&runmat_accelerate_api::HostLogicalTensorView {
                data: &[1, 0],
                shape: &[1, 2],
            })
            .unwrap();
        let y = provider
            .upload_logical(&runmat_accelerate_api::HostLogicalTensorView {
                data: &[0, 1, 1],
                shape: &[1, 3],
            })
            .unwrap();
        provider.reset_telemetry();
        let grid = eval(
            &[Value::GpuTensor(x.clone()), Value::GpuTensor(y.clone())],
            Some(2),
        )
        .unwrap();
        let outputs = [output(&grid, 0).unwrap(), output(&grid, 1).unwrap()];
        let telemetry = provider.telemetry_snapshot();
        assert_eq!(telemetry.upload_bytes, 0);
        assert_eq!(telemetry.download_bytes, 0);
        for (value, expected) in outputs.into_iter().zip([
            vec![1.0, 0.0, 1.0, 0.0, 1.0, 0.0],
            vec![0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
        ]) {
            let Value::GpuTensor(handle) = &value else {
                panic!("resident output")
            };
            assert!(handle.view().is_logical());
            assert!(!handle.shares_allocation_with(&x));
            assert!(!handle.shares_allocation_with(&y));
            assert_eq!(handle.shape(), &[2, 3]);
            assert_eq!(
                test_support::gather(value).unwrap().materialize_f64(),
                expected
            );
        }
    });
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn ndgrid_single_output_is_column_vector() {
    let x = tensor(vec![1.0, 2.0, 3.0], vec![1, 3]);
    let eval = eval(&[Value::Tensor(x)], None).expect("ndgrid");
    assert_eq!(eval.outputs.len(), 1);
    let x_out = test_support::gather(output(&eval, 0).expect("X")).expect("host");
    assert_eq!(x_out.shape(), &[3, 1]);
    assert_eq!(x_out.materialize_f64(), vec![1.0, 2.0, 3.0]);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn ndgrid_single_input_uses_requested_output_count_as_rank() {
    let x = tensor(vec![10.0, 20.0], vec![1, 2]);
    let value = call(vec![Value::Tensor(x)], Some(3)).expect("ndgrid");
    let Value::OutputList(outputs) = value else {
        panic!("expected output list");
    };
    assert_eq!(outputs.len(), 3);

    let x1 = test_support::gather(outputs[0].clone()).expect("x1");
    assert_eq!(x1.shape(), &[2, 2, 2]);
    assert_eq!(
        x1.materialize_f64(),
        vec![10.0, 20.0, 10.0, 20.0, 10.0, 20.0, 10.0, 20.0]
    );
    let x2 = test_support::gather(outputs[1].clone()).expect("x2");
    assert_eq!(
        x2.materialize_f64(),
        vec![10.0, 10.0, 20.0, 20.0, 10.0, 10.0, 20.0, 20.0]
    );
    let x3 = test_support::gather(outputs[2].clone()).expect("x3");
    assert_eq!(
        x3.materialize_f64(),
        vec![10.0, 10.0, 10.0, 10.0, 20.0, 20.0, 20.0, 20.0]
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn ndgrid_rectangular_two_inputs() {
    let x = tensor(vec![1.0, 2.0, 3.0], vec![1, 3]);
    let y = tensor(vec![10.0, 20.0], vec![2, 1]);
    let eval = eval(&[Value::Tensor(x), Value::Tensor(y)], Some(2)).expect("ndgrid");
    assert_eq!(eval.outputs.len(), 2);

    let x_out = test_support::gather(output(&eval, 0).expect("X")).expect("host");
    assert_eq!(x_out.shape(), &[3, 2]);
    assert_eq!(x_out.materialize_f64(), vec![1.0, 2.0, 3.0, 1.0, 2.0, 3.0]);
    let y_out = test_support::gather(output(&eval, 1).expect("Y")).expect("host");
    assert_eq!(y_out.shape(), &[3, 2]);
    assert_eq!(
        y_out.materialize_f64(),
        vec![10.0, 10.0, 10.0, 20.0, 20.0, 20.0]
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn ndgrid_three_inputs_volume() {
    let x = tensor(vec![1.0, 2.0], vec![1, 2]);
    let y = tensor(vec![5.0, 6.0, 7.0], vec![3, 1]);
    let z = tensor(vec![0.0, 1.0], vec![1, 2]);
    let eval = eval(
        &[Value::Tensor(x), Value::Tensor(y), Value::Tensor(z)],
        Some(3),
    )
    .expect("ndgrid");
    assert_eq!(eval.outputs.len(), 3);

    let x_out = test_support::gather(output(&eval, 0).expect("X")).expect("host");
    assert_eq!(x_out.shape(), &[2, 3, 2]);
    assert_eq!(
        x_out.materialize_f64(),
        vec![1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0]
    );
    let z_out = test_support::gather(output(&eval, 2).expect("Z")).expect("host");
    assert_eq!(
        z_out.materialize_f64(),
        vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn ndgrid_complex_inputs_produce_complex_outputs() {
    let x = ComplexTensor::new(vec![(1.0, 2.0), (3.0, -4.0)], vec![1, 2]).unwrap();
    let y = tensor(vec![10.0], vec![1, 1]);
    let eval = eval(&[Value::ComplexTensor(x), Value::Tensor(y)], Some(2)).expect("ndgrid");
    let Value::ComplexTensor(out) = output(&eval, 0).expect("X") else {
        panic!("expected complex tensor");
    };
    assert_eq!(out.shape(), &[2, 1]);
    assert_eq!(out.materialize_f64(), vec![(1.0, 2.0), (3.0, -4.0)]);
}

#[test]
fn ndgrid_preserves_native_complex_single_storage() {
    let x = ComplexTensor::from_f32(vec![(1.25, -2.5), (3.75, 4.5)], vec![1, 2]).unwrap();
    let y = tensor(vec![10.0, 20.0], vec![1, 2]);
    let eval = eval(&[Value::ComplexTensor(x), Value::Tensor(y)], Some(2)).expect("ndgrid");
    let Value::ComplexTensor(output) = output(&eval, 0).expect("X") else {
        panic!("expected complex single output");
    };
    assert_eq!(output.numeric_dtype(), NumericDType::F32);
    assert_eq!(output.shape(), &[2, 2]);
    assert_eq!(
        output.as_f32_slice().map(|values| values
            .iter()
            .copied()
            .map(<(f32, f32)>::from)
            .collect::<Vec<_>>()),
        Some(vec![(1.25, -2.5), (3.75, 4.5), (1.25, -2.5), (3.75, 4.5),])
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn ndgrid_preserves_output_class_per_axis() {
    let x = ComplexTensor::new(vec![(1.0, 2.0), (3.0, 0.0)], vec![1, 2]).unwrap();
    let y = tensor(vec![10.0, 20.0], vec![1, 2]);
    let eval = eval(&[Value::ComplexTensor(x), Value::Tensor(y)], Some(2)).expect("ndgrid");

    let Value::ComplexTensor(x_out) = output(&eval, 0).expect("X") else {
        panic!("expected complex X");
    };
    assert_eq!(x_out.shape(), &[2, 2]);
    let Value::Tensor(y_out) = output(&eval, 1).expect("Y") else {
        panic!("expected real Y");
    };
    assert_eq!(y_out.shape(), &[2, 2]);
    assert_eq!(y_out.numeric_dtype(), NumericDType::F64);
    assert_eq!(y_out.materialize_f64(), vec![10.0, 10.0, 20.0, 20.0]);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn ndgrid_preserves_native_f32_and_exact_wide_u64_per_axis() {
    let x = Tensor::from_f32(vec![1.25, 2.5], vec![1, 2]).unwrap();
    let y_values = vec![9_007_199_254_740_993, u64::MAX];
    let y = Tensor::new_integer(IntegerStorage::U64(y_values.clone()), vec![1, 2]).unwrap();
    let eval = eval(&[Value::Tensor(x), Value::Tensor(y)], Some(2)).expect("ndgrid");

    let Value::Tensor(x_out) = output(&eval, 0).expect("X") else {
        panic!("expected single X");
    };
    assert_eq!(x_out.numeric_dtype(), NumericDType::F32);
    assert_eq!(
        x_out.into_numeric_storage().unwrap(),
        NumericStorage::F32(vec![1.25, 2.5, 1.25, 2.5])
    );
    let Value::Tensor(y_out) = output(&eval, 1).expect("Y") else {
        panic!("expected uint64 Y");
    };
    assert_eq!(y_out.numeric_dtype(), NumericDType::U64);
    assert_eq!(
        y_out.into_numeric_storage().unwrap(),
        NumericStorage::U64(vec![y_values[0], y_values[0], y_values[1], y_values[1],])
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn ndgrid_preserves_all_exact_integer_axis_classes() {
    let storages = [
        IntegerStorage::I8(vec![-2, 7]),
        IntegerStorage::I16(vec![-300, 400]),
        IntegerStorage::I32(vec![i32::MIN, i32::MAX]),
        IntegerStorage::I64(vec![i64::MIN, i64::MAX]),
        IntegerStorage::U8(vec![0, u8::MAX]),
        IntegerStorage::U16(vec![0, u16::MAX]),
        IntegerStorage::U32(vec![0, u32::MAX]),
        IntegerStorage::U64(vec![9_007_199_254_740_993, u64::MAX]),
    ];

    for storage in storages {
        let source_values = storage.exact_values();
        let expected = storage
            .from_exact_values_like(vec![
                source_values[0].clone(),
                source_values[1].clone(),
                source_values[0].clone(),
                source_values[1].clone(),
            ])
            .expect("expected storage");
        let expected_second = storage
            .from_exact_values_like(vec![
                source_values[0].clone(),
                source_values[0].clone(),
                source_values[1].clone(),
                source_values[1].clone(),
            ])
            .expect("second expected storage");
        let axis = Tensor::new_integer(storage, vec![1, 2]).expect("integer axis");
        let eval = eval(&[Value::Tensor(axis)], Some(2)).expect("ndgrid");
        let Value::Tensor(first_output) = output(&eval, 0).expect("grid output") else {
            panic!("expected exact integer tensor");
        };
        assert_eq!(first_output.shape(), &[2, 2]);
        assert_eq!(first_output.integer_storage(), Some(&expected));
        let Value::Tensor(second_output) = output(&eval, 1).expect("second grid output") else {
            panic!("expected second exact integer tensor");
        };
        assert_eq!(second_output.integer_storage(), Some(&expected_second));
    }
}

#[test]
fn ndgrid_automatic_integer_residency_gathers_exactly_but_explicit_rejects() {
    test_support::with_test_provider(|provider| {
        let axis = Tensor::new_integer(
            IntegerStorage::U64(vec![9_007_199_254_740_993, u64::MAX]),
            vec![1, 2],
        )
        .expect("axis");
        let automatic = gpu_helpers::upload_tensor(provider, &axis).expect("upload");
        let automatic = automatic
            .with_provenance(runmat_accelerate_api::GpuHandleProvenance::Automatic)
            .expect("validated fixture provenance");
        let evaluated = eval(&[Value::GpuTensor(automatic)], Some(1)).expect("automatic gather");
        let Value::Tensor(output) = output(&evaluated, 0).expect("host grid") else {
            panic!("automatic integer residency must return exact host output");
        };
        assert_eq!(
            output.integer_storage(),
            Some(&IntegerStorage::U64(vec![9_007_199_254_740_993, u64::MAX]))
        );

        let explicit = gpu_helpers::upload_tensor(provider, &axis).expect("upload");
        let explicit = explicit
            .with_provenance(runmat_accelerate_api::GpuHandleProvenance::Explicit)
            .expect("validated fixture provenance");
        let error = match eval(&[Value::GpuTensor(explicit)], Some(1)) {
            Ok(_) => panic!("explicit integer gpuArray must reject"),
            Err(error) => error,
        };
        assert!(error.message().contains("integer gpuArray axes"));
    });
}

#[test]
#[cfg(feature = "wgpu")]
fn ndgrid_wgpu_integer_residency_obeys_automatic_and_explicit_policy() {
    let _guard = test_support::accel_test_lock();
    let Ok(provider) = runmat_accelerate::backend::wgpu::provider::register_wgpu_provider(
        runmat_accelerate::backend::wgpu::provider::WgpuProviderOptions::default(),
    ) else {
        return;
    };
    let axis = Tensor::new_integer(
        IntegerStorage::U64(vec![9_007_199_254_740_993, u64::MAX]),
        vec![1, 2],
    )
    .expect("axis");

    let automatic = gpu_helpers::upload_tensor(provider, &axis).expect("automatic upload");
    let automatic = automatic
        .with_provenance(runmat_accelerate_api::GpuHandleProvenance::Automatic)
        .expect("validated fixture provenance");
    let evaluated = eval(&[Value::GpuTensor(automatic)], Some(1)).expect("automatic gather");
    let Value::Tensor(output) = output(&evaluated, 0).expect("exact host output") else {
        panic!("automatic integer residency must become host output");
    };
    assert_eq!(
        output.integer_storage(),
        Some(&IntegerStorage::U64(vec![9_007_199_254_740_993, u64::MAX]))
    );

    let explicit = gpu_helpers::upload_tensor(provider, &axis).expect("explicit upload");
    let explicit = explicit
        .with_provenance(runmat_accelerate_api::GpuHandleProvenance::Explicit)
        .expect("validated fixture provenance");
    let error = match eval(&[Value::GpuTensor(explicit)], Some(1)) {
        Ok(_) => panic!("explicit integer gpuArray must reject"),
        Err(error) => error,
    };
    assert!(error.message().contains("integer gpuArray axes"));
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn ndgrid_reads_typed_integer_axis_length_from_storage_without_mirror() {
    let axis = Tensor::new_integer(
        IntegerStorage::U64(vec![9_007_199_254_740_993, u64::MAX]),
        vec![1, 2],
    )
    .expect("axis");

    let eval = eval(&[Value::Tensor(axis)], Some(2)).expect("ndgrid");
    let Value::Tensor(first) = output(&eval, 0).expect("first grid") else {
        panic!("expected typed integer first grid");
    };
    let Value::Tensor(second) = output(&eval, 1).expect("second grid") else {
        panic!("expected typed integer second grid");
    };
    assert_eq!(first.shape(), &[2, 2]);
    assert_eq!(
        first.integer_storage(),
        Some(&IntegerStorage::U64(vec![
            9_007_199_254_740_993,
            u64::MAX,
            9_007_199_254_740_993,
            u64::MAX,
        ]))
    );
    assert_eq!(
        second.integer_storage(),
        Some(&IntegerStorage::U64(vec![
            9_007_199_254_740_993,
            9_007_199_254_740_993,
            u64::MAX,
            u64::MAX,
        ]))
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn ndgrid_reads_typed_complex_integer_axis_length_from_storage_without_mirror() {
    let storage = IntegerComplexStorage::new(
        IntegerStorage::I16(vec![-3, 5]),
        IntegerStorage::I16(vec![7, -11]),
    )
    .unwrap();
    let axis = ComplexTensor::new_integer(storage, vec![1, 2]).expect("axis");

    let eval = eval(&[Value::ComplexTensor(axis)], Some(2)).expect("ndgrid");
    let Value::ComplexTensor(first) = output(&eval, 0).expect("first grid") else {
        panic!("expected typed complex integer first grid");
    };
    assert_eq!(first.shape(), &[2, 2]);
    assert_eq!(
        first.integer_storage().cloned(),
        Some(
            IntegerComplexStorage::new(
                IntegerStorage::I16(vec![-3, 5, -3, 5]),
                IntegerStorage::I16(vec![7, -11, 7, -11]),
            )
            .unwrap()
        )
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn ndgrid_preserves_exact_integer_scalars() {
    let eval = eval(&[Value::Int(IntValue::U64(u64::MAX))], None).expect("ndgrid");
    assert_eq!(
        output(&eval, 0).expect("grid output"),
        Value::Int(IntValue::U64(u64::MAX))
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn ndgrid_preserves_logical_axis_outputs() {
    let logical = LogicalArray::new(vec![1, 0], vec![1, 2]).unwrap();
    let y = tensor(vec![10.0, 20.0, 30.0], vec![1, 3]);
    let eval = eval(&[Value::LogicalArray(logical), Value::Tensor(y)], Some(2)).expect("ndgrid");

    let Value::LogicalArray(x_out) = output(&eval, 0).expect("X") else {
        panic!("expected logical X");
    };
    assert_eq!(x_out.shape, vec![2, 3]);
    assert_eq!(x_out.data, vec![1, 0, 1, 0, 1, 0]);
    let y_out = test_support::gather(output(&eval, 1).expect("Y")).expect("Y host");
    assert_eq!(
        y_out.materialize_f64(),
        vec![10.0, 10.0, 20.0, 20.0, 30.0, 30.0]
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn ndgrid_default_multi_input_materializes_only_first_output() {
    let x = tensor(vec![1.0, 2.0], vec![1, 2]);
    let y = tensor(vec![10.0, 20.0, 30.0], vec![1, 3]);
    let z = tensor(vec![100.0, 200.0], vec![1, 2]);
    let eval = eval(
        &[Value::Tensor(x), Value::Tensor(y), Value::Tensor(z)],
        None,
    )
    .expect("ndgrid");
    assert_eq!(eval.outputs.len(), 1);

    let x_out = test_support::gather(output(&eval, 0).expect("X")).expect("host");
    assert_eq!(x_out.shape(), &[2, 3, 2]);
    assert_eq!(
        x_out.materialize_f64(),
        vec![1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0]
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn ndgrid_complex_class_is_preserved_for_zero_imaginary_inputs() {
    let x = ComplexTensor::new(vec![(1.0, 0.0), (2.0, 0.0)], vec![1, 2]).unwrap();
    let y = tensor(vec![10.0], vec![1, 1]);
    let eval = eval(&[Value::ComplexTensor(x), Value::Tensor(y)], Some(2)).expect("ndgrid");
    let Value::ComplexTensor(out) = output(&eval, 0).expect("X") else {
        panic!("expected complex tensor");
    };
    assert_eq!(out.shape(), &[2, 1]);
    assert_eq!(out.materialize_f64(), vec![(1.0, 0.0), (2.0, 0.0)]);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn ndgrid_complex_class_is_preserved_for_nan_imaginary_inputs() {
    let x = ComplexTensor::new(vec![(1.0, f64::NAN)], vec![1, 1]).unwrap();
    let eval = eval(&[Value::ComplexTensor(x)], None).expect("ndgrid");
    let Value::Complex(re, im) = output(&eval, 0).expect("X") else {
        panic!("expected complex scalar");
    };
    assert_eq!(re, 1.0);
    assert!(im.is_nan());
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn ndgrid_rejects_non_vector_input() {
    let matrix = tensor(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]);
    let err = match eval(&[Value::Tensor(matrix)], None) {
        Ok(_) => panic!("expected invalid axis"),
        Err(err) => err,
    };
    assert_eq!(err.identifier(), NDGRID_ERROR_INVALID_AXIS.identifier);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn ndgrid_rejects_too_many_outputs_for_multiple_inputs() {
    let x = tensor(vec![1.0, 2.0], vec![1, 2]);
    let y = tensor(vec![3.0, 4.0], vec![1, 2]);
    let err = match eval(&[Value::Tensor(x), Value::Tensor(y)], Some(3)) {
        Ok(_) => panic!("expected too many outputs"),
        Err(err) => err,
    };
    assert_eq!(err.identifier(), NDGRID_ERROR_TOO_MANY_OUTPUTS.identifier);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn ndgrid_zero_requested_outputs_returns_empty_list() {
    let x = tensor(vec![1.0, 2.0], vec![1, 2]);
    let value = call(vec![Value::Tensor(x)], Some(0)).expect("ndgrid");
    assert_eq!(value, Value::output_list(Vec::new()));
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn ndgrid_gpu_inputs_use_provider_resident_outputs() {
    test_support::with_test_provider(|provider| {
        let x = Tensor::from_f32(vec![1.25, 2.5], vec![1, 2]).expect("single x");
        let y = Tensor::from_f32(vec![10.0, 20.0, 30.0], vec![1, 3]).expect("single y");
        let x_handle = gpu_helpers::upload_tensor(provider, &x).expect("upload x");
        let y_handle = gpu_helpers::upload_tensor(provider, &y).expect("upload y");
        provider.reset_telemetry();
        let eval = eval(
            &[
                Value::GpuTensor(x_handle.clone()),
                Value::GpuTensor(y_handle.clone()),
            ],
            Some(2),
        )
        .expect("ndgrid");
        assert!(matches!(output(&eval, 0).expect("X"), Value::GpuTensor(_)));
        let y_out = output(&eval, 1).expect("Y");
        assert!(matches!(y_out, Value::GpuTensor(_)));
        let telemetry = provider.telemetry_snapshot();
        assert_eq!(telemetry.download_bytes, 0);
        assert_eq!(telemetry.upload_bytes, 0);
        let gathered = test_support::gather(y_out).expect("gather");
        assert_eq!(gathered.shape(), &[2, 3]);
        assert_eq!(gathered.numeric_dtype(), NumericDType::F32);
        assert_eq!(
            gathered.as_f32_slice(),
            Some(&[10.0, 10.0, 20.0, 20.0, 30.0, 30.0][..])
        );
    });
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn ndgrid_gpu_inputs_keep_original_handle_shapes() {
    test_support::with_test_provider(|provider| {
        let x = tensor(vec![1.0, 2.0], vec![1, 2]);
        let y = tensor(vec![10.0, 20.0, 30.0], vec![3, 1]);
        let x_handle = provider
            .upload(&HostTensorView {
                data: &x.materialize_f64(),
                shape: x.shape(),
            })
            .expect("upload x");
        let y_handle = provider
            .upload(&HostTensorView {
                data: &y.materialize_f64(),
                shape: y.shape(),
            })
            .expect("upload y");

        let eval = eval(
            &[
                Value::GpuTensor(x_handle.clone()),
                Value::GpuTensor(y_handle.clone()),
            ],
            None,
        )
        .expect("ndgrid");
        assert!(matches!(output(&eval, 0).expect("X"), Value::GpuTensor(_)));

        let x_after = test_support::gather(Value::GpuTensor(x_handle)).expect("gather original x");
        let y_after = test_support::gather(Value::GpuTensor(y_handle)).expect("gather original y");
        assert_eq!(x_after.shape(), &[1, 2]);
        assert_eq!(x_after.materialize_f64(), vec![1.0, 2.0]);
        assert_eq!(y_after.shape(), &[3, 1]);
        assert_eq!(y_after.materialize_f64(), vec![10.0, 20.0, 30.0]);
    });
}

#[test]
fn ndgrid_gpu_paired_complex_integer_axis_restores_exact_resident_output() {
    test_support::with_test_provider(|provider| {
        let wide = (1_u64 << 53) + 1;
        let axis = ComplexTensor::new_integer(
            IntegerComplexStorage::new(
                IntegerStorage::U64(vec![wide, u64::MAX]),
                IntegerStorage::U64(vec![u64::MAX, wide]),
            )
            .expect("paired axis storage"),
            vec![1, 2],
        )
        .expect("paired axis");
        let input = gpu_helpers::upload_complex_tensor(provider, &axis).expect("upload axis");
        let eval = eval(&[Value::GpuTensor(input.clone())], Some(2)).expect("ndgrid");
        let Value::GpuTensor(output) = output(&eval, 0).expect("first grid") else {
            panic!("expected resident paired grid");
        };
        assert_eq!(
            runmat_accelerate_api::handle_storage(&output),
            GpuTensorStorage::ComplexInterleaved
        );
        assert_eq!(
            runmat_accelerate_api::handle_integer_type(&output),
            Some(runmat_accelerate_api::IntegerElementType::U64)
        );
        let gathered = block_on(gpu_helpers::gather_value_async(&Value::GpuTensor(
            output.clone(),
        )))
        .expect("gather paired grid");
        let Value::ComplexTensor(gathered) = gathered else {
            panic!("expected paired tensor");
        };
        let storage = gathered.integer_storage().expect("paired storage");
        assert_eq!(
            storage.real(),
            &IntegerStorage::U64(vec![wide, u64::MAX, wide, u64::MAX])
        );
        assert_eq!(
            storage.imag(),
            &IntegerStorage::U64(vec![u64::MAX, wide, u64::MAX, wide])
        );
        drop(input);
        drop(output);
    });
}
