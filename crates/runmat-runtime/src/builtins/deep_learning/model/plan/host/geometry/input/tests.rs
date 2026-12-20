use super::*;
use runmat_value::{ComplexTensor, IntegerComplexStorage, IntegerStorage, NumericStorage, Tensor};

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn feature_input_metadata_preserves_low_rank_axis_admission() {
    for (dimensions, admitted) in [(Vec::new(), false), (vec![2], true)] {
        let count = dimensions.iter().product();
        let input = Value::Tensor(Tensor::from_f32(vec![1.0; count], dimensions.clone()).unwrap());
        let (shape, precision, format, payload_kind) = metadata(&input, "forward").unwrap();
        assert_eq!(shape, dimensions.as_slice());
        assert_eq!(precision, NumericDType::F32);
        assert_eq!(payload_kind, InputPayloadKind::Real);
        let axis_plan = axes(
            &format,
            DeepLearningInputKind::Feature,
            shape,
            ChannelPolicy::Required,
            "forward",
        );
        assert_eq!(axis_plan.is_ok(), admitted);
        if let Ok(axis_plan) = axis_plan {
            assert_eq!(axis_plan.shape(), dimensions.as_slice());
            assert_eq!(axis_plan.layout().axes(), &[A::Channel]);
        }
    }
}

#[test]
fn all_integer_predictor_classes_enter_the_double_boundary_without_storage_mutation() {
    let storages = [
        NumericStorage::I8(vec![1, 2]),
        NumericStorage::I16(vec![1, 2]),
        NumericStorage::I32(vec![1, 2]),
        NumericStorage::I64(vec![1, 2]),
        NumericStorage::U8(vec![1, 2]),
        NumericStorage::U16(vec![1, 2]),
        NumericStorage::U32(vec![1, 2]),
        NumericStorage::U64(vec![1, 2]),
    ];
    for storage in storages {
        let tensor = Tensor::from_numeric_storage(storage, vec![1, 2]).unwrap();
        let original_dtype = tensor.numeric_dtype();
        let input = Value::Tensor(tensor);
        let (shape, precision, format, payload_kind) = metadata(&input, "forward").unwrap();
        assert_eq!(shape, &[1, 2]);
        assert_eq!(precision, NumericDType::F64);
        assert!(format.is_empty());
        assert_eq!(payload_kind, InputPayloadKind::Real);
        let Value::Tensor(tensor) = input else {
            unreachable!()
        };
        assert_eq!(tensor.numeric_dtype(), original_dtype);
    }
}

#[test]
fn integer_complex_input_is_rejected_before_any_host_projection() {
    let components = IntegerComplexStorage::new(
        IntegerStorage::I32(vec![1, 2]),
        IntegerStorage::I32(vec![3, 4]),
    )
    .unwrap();
    let input = Value::ComplexTensor(ComplexTensor::new_integer(components, vec![1, 2]).unwrap());
    assert!(metadata(&input, "forward").is_err());
}
