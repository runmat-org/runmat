use super::*;

pub(super) fn format_numeric_tensor_nested(tensor: &Tensor) -> Vec<String> {
    let len = tensor::tensor_element_len(tensor);
    if len == 0 {
        return Vec::new();
    }
    if len == 1 {
        return vec![format_tensor_value(tensor, 0)];
    }
    let shape = canonical_dims(tensor.shape());
    let class_name = tensor.numeric_dtype().class_name();
    vec![format!("[{} {class_name}]", dims_to_string(&shape))]
}

pub(super) fn format_tensor_value(tensor: &Tensor, index: usize) -> String {
    let value = tensor
        .numeric_value_at(index)
        .expect("index within authoritative numeric storage");
    if let Some(value) = value.into_int_value() {
        format_int(&value)
    } else {
        format_scalar_number(value.materialize_f64())
    }
}

pub(super) fn format_complex_tensor_nested(tensor: &ComplexTensor) -> Vec<String> {
    let len = tensor::complex_tensor_element_len(tensor);
    if len == 0 {
        return vec!["[]".to_string()];
    }
    if len == 1 {
        return vec![tensor.format_element(0)];
    }
    let shape = canonical_dims(tensor.shape());
    let class_name = tensor
        .integer_storage()
        .as_ref()
        .map(|storage| storage.class_name())
        .unwrap_or("double");
    vec![format!(
        "[{} complex {}]",
        dims_to_string(&shape),
        class_name
    )]
}

pub(super) fn format_logical_array_nested(logical: &LogicalArray) -> Vec<String> {
    if logical.data.is_empty() {
        return vec!["[]".to_string()];
    }
    if logical.data.len() == 1 {
        return vec![get_display_presentation()
            .logical(logical.data[0] != 0)
            .to_owned()];
    }
    let shape = canonical_dims(&logical.shape);
    vec![format!("[{} logical]", dims_to_string(&shape))]
}
