use super::*;
use runmat_value::{IntegerStorage, StringArray, Tensor};

fn data_tip_text_row_builtin(args: Vec<Value>) -> BuiltinResult<Value> {
    super::data_tip_text_row_builtin(
        None,
        crate::call::BuiltinArguments::from_borrowed(&args, None)?,
    )
}

fn handle_payload(value: Value) -> ObjectInstance {
    let Value::HandleObject(handle) = value else {
        panic!("expected handle object");
    };
    assert!(handle.class_name.is(CLASS_IDENTITY));
    let target = runmat_gc::gc_clone_value(&handle.target).expect("clone handle target");
    let Value::Object(object) = target else {
        panic!("expected object handle target");
    };
    object
}

#[test]
fn descriptor_signatures_cover_documented_forms() {
    let labels = DATA_TIP_TEXT_ROW_DESCRIPTOR
        .signatures
        .iter()
        .map(|sig| sig.label)
        .collect::<Vec<_>>();
    assert!(labels.contains(&"row = dataTipTextRow(label, value)"));
    assert!(labels.contains(&"row = dataTipTextRow(label, value, format)"));
}

#[test]
fn creates_data_tip_row_object_with_label_value_and_default_format() {
    let value = Value::Tensor(Tensor::new_2d(vec![10.0, 20.0], 1, 2).unwrap());
    let row = data_tip_text_row_builtin(vec![Value::String("Amplitude".into()), value.clone()])
        .expect("dataTipTextRow");
    let object = handle_payload(row);
    assert_eq!(
        object.properties().get("Label"),
        Some(&Value::String("Amplitude".into()))
    );
    assert_eq!(object.properties().get("Value"), Some(&value));
    assert_eq!(
        object.properties().get("Format"),
        Some(&Value::String("auto".into()))
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn preserves_low_rank_real_and_complex_value_sources() {
    let values = [
        Value::Tensor(Tensor::new(vec![7.0], Vec::new()).unwrap()),
        Value::ComplexTensor(
            runmat_value::ComplexTensor::new(vec![(1.0, 2.0), (3.0, 4.0)], vec![2]).unwrap(),
        ),
    ];
    for value in values {
        let row = data_tip_text_row_builtin(vec![Value::String("Value".into()), value.clone()])
            .expect("low-rank value source");
        let object = handle_payload(row);
        assert_eq!(object.properties().get("Value"), Some(&value));
    }
}

#[test]
fn accepts_char_and_scalar_string_array_text() {
    let label = Value::CharArray(CharArray::new_row("Speed"));
    let format = Value::StringArray(StringArray::new(vec!["%.2f".into()], vec![1, 1]).unwrap());
    let row = data_tip_text_row_builtin(vec![label, Value::String("YData".into()), format])
        .expect("dataTipTextRow");
    let object = handle_payload(row);
    assert_eq!(
        object.properties().get("Label"),
        Some(&Value::String("Speed".into()))
    );
    assert_eq!(
        object.properties().get("Value"),
        Some(&Value::String("YData".into()))
    );
    assert_eq!(
        object.properties().get("Format"),
        Some(&Value::String("%.2f".into()))
    );
}

#[test]
fn rejects_non_scalar_text_inputs() {
    let label =
        Value::StringArray(StringArray::new(vec!["a".into(), "b".into()], vec![1, 2]).unwrap());
    let err = data_tip_text_row_builtin(vec![label, Value::Num(1.0)])
        .expect_err("expected scalar string error");
    assert_eq!(err.identifier(), DATA_TIP_ERROR_INVALID_ARGUMENT.identifier);
}

#[test]
fn stores_gpu_value_without_gathering_or_replacing_handle() {
    let _extensions = crate::compatibility::push_runmat_extensions_enabled(true);
    let handle = runmat_accelerate_api::test_support::TestAllocationOwner::new()
        .allocate_zeroed(
            vec![1, 3],
            runmat_accelerate_api::NumericElementType::F64,
            runmat_accelerate_api::GpuTensorStorage::Real,
        )
        .unwrap()
        .handle;
    let row = data_tip_text_row_builtin(vec![
        Value::String("GPU".into()),
        Value::GpuTensor(handle.clone()),
    ])
    .expect("dataTipTextRow");
    let object = handle_payload(row);
    assert!(matches!(
        object.properties().get("Value"),
        Some(Value::GpuTensor(stored))
            if stored.shares_allocation_with(&handle)
    ));
}

#[test]
fn preserves_registered_resident_value_without_provider_access() {
    let _extensions = crate::compatibility::push_runmat_extensions_enabled(true);
    crate::builtins::common::test_support::with_test_provider(|provider| {
        let handle = provider
            .upload(&runmat_accelerate_api::HostTensorView {
                data: &[1.0, 2.0],
                shape: &[1, 2],
            })
            .unwrap();
        provider.reset_telemetry();
        let object = handle_payload(
            data_tip_text_row_builtin(vec![
                Value::String("GPU".into()),
                Value::GpuTensor(handle.clone()),
            ])
            .unwrap(),
        );
        assert!(matches!(
            object.properties().get("Value"),
            Some(Value::GpuTensor(stored)) if stored == &handle
        ));
        assert_eq!(provider.telemetry_snapshot().download_bytes, 0);
        let _ = handle.release();
    });
}

#[test]
fn preserves_all_inferred_integer_vector_classes_structurally() {
    for storage in [
        IntegerStorage::I8(vec![1, 2]),
        IntegerStorage::I16(vec![1, 2]),
        IntegerStorage::I32(vec![1, 2]),
        IntegerStorage::I64(vec![1, 2]),
        IntegerStorage::U8(vec![1, 2]),
        IntegerStorage::U16(vec![1, 2]),
        IntegerStorage::U32(vec![1, 2]),
        IntegerStorage::U64(vec![1, 2]),
    ] {
        let value = Value::Tensor(Tensor::new_integer(storage.clone(), vec![1, 2]).unwrap());
        let object = handle_payload(
            data_tip_text_row_builtin(vec![Value::String("Integer".into()), value]).unwrap(),
        );
        let Some(Value::Tensor(stored)) = object.properties().get("Value") else {
            panic!("integer vector storage");
        };
        assert_eq!(stored.integer_storage(), Some(&storage));
    }
    assert_eq!(
        DATA_TIP_TEXT_ROW_INTEGER_CAPABILITIES[0].inputs[0]
            .classes
            .len(),
        8
    );
    assert_eq!(
        DATA_TIP_TEXT_ROW_INTEGER_CAPABILITIES[0].computation_domain,
        BuiltinIntegerComputationDomain::FunctionSpecific
    );
    assert_eq!(
        DATA_TIP_TEXT_ROW_INTEGER_CAPABILITIES[0].overload,
        BuiltinIntegerOverloadKind::Multiple
    );
}

#[test]
fn resident_and_nonvector_value_extensions_are_gated_independently() {
    let strict = crate::compatibility::push_runmat_extensions_enabled(false);
    let matrix = Value::Tensor(Tensor::new(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]).unwrap());
    let error = data_tip_text_row_builtin(vec![Value::String("M".into()), matrix.clone()])
        .expect_err("nonvector gate");
    assert_eq!(
        error.identifier(),
        DATA_TIP_NONVECTOR_VALUE_EXTENSION.error_identifier
    );
    let handle = runmat_accelerate_api::test_support::TestAllocationOwner::new()
        .allocate_zeroed(
            vec![1, 2],
            runmat_accelerate_api::NumericElementType::F64,
            runmat_accelerate_api::GpuTensorStorage::Real,
        )
        .unwrap()
        .handle;
    let error = data_tip_text_row_builtin(vec![
        Value::String("GPU".into()),
        Value::GpuTensor(handle.clone()),
    ])
    .expect_err("resident gate");
    assert_eq!(
        error.identifier(),
        DATA_TIP_RESIDENT_VALUE_EXTENSION.error_identifier
    );
    drop(strict);

    let _extensions = crate::compatibility::push_runmat_extensions_enabled(true);
    assert!(data_tip_text_row_builtin(vec![Value::String("M".into()), matrix]).is_ok());
    assert!(
        data_tip_text_row_builtin(vec![Value::String("GPU".into()), Value::GpuTensor(handle)])
            .is_ok()
    );
}

#[test]
fn rejects_values_outside_documented_source_union() {
    let error = data_tip_text_row_builtin(vec![
        Value::String("Bad".into()),
        Value::Struct(runmat_value::StructValue::new()),
    ])
    .expect_err("unsupported source");
    assert_eq!(
        error.identifier(),
        DATA_TIP_ERROR_INVALID_ARGUMENT.identifier
    );
}
