use super::*;

fn tensor(shape: Vec<usize>) -> Value {
    let count = shape.iter().product();
    Value::Tensor(Tensor::new(vec![1.0; count], shape).unwrap())
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn parameter_admission_retains_low_rank_geometry_and_checks_empty_storage_class() {
    let scalar = Value::Tensor(Tensor::from_f32(vec![1.0], vec![]).unwrap());
    assert!(numeric_payload_shape(&scalar, "Bias", "test")
        .unwrap()
        .is_empty());
    assert_eq!(floating_precision(&scalar), Some(NumericDType::F32));
    validate_parameter(
        &scalar,
        &ParameterShape::Elements(1),
        ParameterRole::Bias,
        "test",
    )
    .unwrap();

    let row = tensor(vec![2]);
    validate_parameter(
        &row,
        &ParameterShape::Matrix {
            rows: 1,
            columns: Some(2),
        },
        ParameterRole::Weights,
        "test",
    )
    .unwrap();
    assert!(validate_parameter(
        &row,
        &ParameterShape::Dimensions(vec![Some(1), Some(2)]),
        ParameterRole::Weights,
        "test",
    )
    .is_err());

    let empty = Value::Tensor(Tensor::from_f32(vec![], vec![0, 2]).unwrap());
    assert!(empty_parameter(&empty));
    assert_eq!(floating_precision(&empty), None);
    validate_parameter(
        &empty,
        &ParameterShape::Elements(1),
        ParameterRole::Bias,
        "test",
    )
    .unwrap();
    let logical = Value::LogicalArray(runmat_value::LogicalArray::new(vec![], vec![0, 2]).unwrap());
    assert!(validate_parameter(
        &logical,
        &ParameterShape::Elements(1),
        ParameterRole::Bias,
        "test",
    )
    .is_err());
}

#[test]
fn expanded_parameter_roles_enforce_native_geometry() {
    let convolution = ParameterShape::Dimensions(vec![Some(3), Some(2), Some(4)]);
    assert!(validate_parameter(
        &tensor(vec![3, 2, 4]),
        &convolution,
        ParameterRole::Weights,
        "test"
    )
    .is_ok());
    assert!(validate_parameter(
        &tensor(vec![3, 4, 2]),
        &convolution,
        ParameterRole::Weights,
        "test"
    )
    .is_err());

    let recurrent = ParameterShape::Matrix {
        rows: 12,
        columns: Some(2),
    };
    assert!(validate_parameter(
        &tensor(vec![12, 2]),
        &recurrent,
        ParameterRole::InputWeights,
        "test"
    )
    .is_ok());
    assert!(validate_parameter(
        &tensor(vec![12, 3]),
        &recurrent,
        ParameterRole::InputWeights,
        "test"
    )
    .is_err());

    let normalization = ParameterShape::Dimensions(vec![Some(2), Some(1)]);
    assert!(validate_parameter(
        &tensor(vec![2, 1]),
        &normalization,
        ParameterRole::Scale,
        "test"
    )
    .is_ok());
    assert!(validate_parameter(
        &tensor(vec![1, 2]),
        &normalization,
        ParameterRole::Scale,
        "test"
    )
    .is_err());
}

#[test]
fn empty_logical_and_malformed_axis_metadata_never_bypass_admission() {
    let shape = ParameterShape::Elements(2);
    assert!(validate_parameter(&Value::Bool(false), &shape, ParameterRole::Bias, "test").is_err());
    let mut wrapper = ObjectInstance::new(DLARRAY_CLASS.owned());
    wrapper
        .replace_dl_property("Data", tensor(vec![2, 1]))
        .expect("fixture property");
    wrapper
        .replace_dl_property("Format", Value::String("CU".into()))
        .expect("fixture property");
    wrapper
        .replace_dl_property("Labels", Value::String("UC".into()))
        .expect("fixture property");
    assert!(
        validate_parameter(&Value::Object(wrapper), &shape, ParameterRole::Bias, "test").is_err()
    );
}
