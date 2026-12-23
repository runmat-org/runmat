use super::*;

#[test]
fn dlarray_text_metadata_defaults_only_when_properties_are_absent() {
    use runmat_value::StringElement;
    for format in [
        None,
        Some(Value::from("")),
        Some(Value::from("CB")),
        Some(Value::from("<missing>")),
        Some(Value::String(StringElement::Missing)),
        Some(Value::Bool(false)),
    ] {
        for labels in [
            None,
            Some(Value::from("")),
            Some(Value::from("CB")),
            Some(Value::from("<missing>")),
            Some(Value::String(StringElement::Missing)),
            Some(Value::Bool(false)),
        ] {
            let mut object = ObjectInstance::new(super::super::DLARRAY_CLASS.to_owned());
            if let Some(format) = &format {
                object.replace_property_unbounded("Format".into(), format.clone());
            }
            if let Some(labels) = &labels {
                object.replace_property_unbounded("Labels".into(), labels.clone());
            }
            let expected_format = match &format {
                None => Some(""),
                Some(Value::String(text)) => text.as_str(),
                _ => None,
            };
            let expected_labels = match &labels {
                None => expected_format,
                Some(Value::String(text)) => text.as_str(),
                _ => None,
            };
            let result = dlarray_format(&Value::Object(object), "forward");
            match (expected_format, expected_labels) {
                (Some(format), Some(labels)) if format == labels => {
                    assert_eq!(result.unwrap(), format)
                }
                _ => assert!(result.is_err()),
            }
        }
    }
    assert_eq!(dlarray_format(&Value::Num(1.0), "forward").unwrap(), "");
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn host_transpose_preserves_dense_rank_one_matrix_geometry() {
    let row = Tensor::new(vec![1.0, 2.0, 3.0], vec![3]).unwrap();
    let transposed = transpose_2d(&row, "predict").expect("rank-one row transpose");
    assert_eq!(transposed.shape(), [3, 1]);
    assert_eq!(transposed.materialize_f64(), vec![1.0, 2.0, 3.0]);

    let scalar = Tensor::new(vec![1.0], Vec::new()).unwrap();
    assert_eq!(host_matrix_dimensions(&scalar), (0, 0));
    assert!(transpose_2d(&scalar, "predict").is_err());
}
