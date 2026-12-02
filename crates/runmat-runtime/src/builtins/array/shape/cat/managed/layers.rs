//! Class admission and exact typed slot publication for Layer concatenation.
use super::*;
use crate::execution::object_array::{is_current_builtin_layer_class, Class};
use runmat_types::{standard, ClassIdentity};
use runmat_value::ObjectArray;

fn layer_class(value: &Value) -> Option<&ClassIdentity> {
    let class = match value {
        Value::Object(layer) => layer.class_name(),
        Value::ObjectArray(array) => array.class_name(),
        _ => return None,
    };
    (standard::is_layer_array_class(class) || is_custom_layer(value)).then_some(class)
}

/// A custom layer: an object of a class derived from `nnet.layer.Layer`.
fn is_custom_layer(value: &Value) -> bool {
    runmat_value::BuiltinObjectArrayFamily::is_custom_layer(value)
}

pub(in crate::builtins::array::shape::cat) fn is_layer_value(value: &Value) -> bool {
    layer_class(value).is_some()
}

fn layer_values(value: &Value) -> &[Value] {
    match value {
        Value::ObjectArray(array) => array.data(),
        Value::Object(_) => std::slice::from_ref(value),
        _ => &[], // preflight admitted only neutral []
    }
}

pub(in crate::builtins::array::shape::cat) fn layers(
    runtime: Option<&RuntimeContext>,
    dim_zero: usize,
    values: FunctionArgumentView<'_>,
) -> BuiltinResult<Value> {
    let class_error = || cat_err("cat: all layer operands must be members of the Layer family");
    let mut empty_class = None;
    for value in values {
        let Some(class) = layer_class(value) else {
            if matches!(value, Value::Tensor(tensor)
                if tensor.shape() == [0, 0] && tensor.numeric_dtype() == NumericDType::F64)
            {
                continue;
            }
            return Err(class_error());
        };
        if !is_custom_layer(value) && !is_current_builtin_layer_class(runtime, class) {
            return Err(class_error());
        }
        if let Value::ObjectArray(array) = value {
            if array.is_empty() {
                if !array.selected_provenance().is_empty() {
                    return Err(class_error());
                }
                let class = standard::layer_array_leaf(class).unwrap_or(standard::LAYER_CLASS);
                empty_class = Some(match empty_class {
                    Some(other) if other != class => standard::LAYER_CLASS,
                    _ => class,
                });
            }
        }
    }
    let geometry = inspect_geometry(dim_zero, values)?;
    let class = if geometry.len == 0 {
        empty_class.unwrap_or(standard::LAYER_CLASS)
    } else {
        ObjectArray::common_builtin_layer_class(values.iter().flat_map(layer_values).map(Some))
            .ok_or_else(class_error)?
    };

    concatenate_objects(
        runtime,
        dim_zero,
        values,
        &geometry,
        Class::BuiltinFamily(runmat_value::BuiltinObjectArrayFamily::Layer, class),
        object_element,
    )
}
