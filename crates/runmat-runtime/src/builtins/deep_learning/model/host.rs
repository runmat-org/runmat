//! Output metadata and host parameter layout adaptation.
use super::*;

pub(super) fn dlarray_format(value: &Value, function: &'static str) -> BuiltinResult<String> {
    let Value::Object(object) = value else {
        return Ok(String::new());
    };
    if !object.class_name().is(super::DLARRAY_CLASS) {
        return Ok(String::new());
    }
    let format = match object.properties().get("Format") {
        None => "",
        Some(Value::String(runmat_value::StringElement::Text(text))) => text.as_str(),
        Some(_) => {
            return Err(deep_learning_error(
                function,
                format!("{function}: dlarray Format must be text"),
            ))
        }
    };
    let labels = match object.properties().get("Labels") {
        None => format,
        Some(Value::String(runmat_value::StringElement::Text(text))) => text.as_str(),
        Some(_) => {
            return Err(deep_learning_error(
                function,
                format!("{function}: dlarray Labels must be text"),
            ))
        }
    };
    if labels != format {
        return Err(deep_learning_error(
            function,
            format!("{function}: dlarray Format and Labels disagree"),
        ));
    }
    Ok(format.to_owned())
}

pub(super) fn elu_alpha(layer: &ObjectInstance, function: &'static str) -> BuiltinResult<f64> {
    Ok(layer
        .properties()
        .get("Alpha")
        .map(|value| super::super::numeric_scalar(value, function, "Alpha"))
        .transpose()?
        .unwrap_or(1.0))
}

fn host_matrix_dimensions(tensor: &Tensor) -> (usize, usize) {
    match tensor.shape() {
        [] => (0, 0),
        [columns] => (1, *columns),
        [rows, columns, ..] => (*rows, *columns),
    }
}

pub(super) fn transpose_2d(tensor: &Tensor, function: &'static str) -> BuiltinResult<Tensor> {
    if tensor.shape().len() > 2 {
        return Err(deep_learning_error(
            function,
            "predict: ObservationsIn='columns' requires a 2-D matrix",
        ));
    }
    let (rows, cols) = host_matrix_dimensions(tensor);
    let mut indices = vec![0usize; tensor::tensor_element_len(tensor)];
    for row in 0..rows {
        for col in 0..cols {
            indices[col + row * cols] = row + col * rows;
        }
    }
    let storage = tensor
        .clone()
        .into_numeric_storage()
        .map_err(|err| deep_learning_error(function, err))?
        .reorder(&indices)
        .map_err(|err| deep_learning_error(function, err))?;
    Tensor::from_numeric_storage(storage, vec![cols, rows])
        .map_err(|err| deep_learning_error(function, err))
}

#[cfg(test)]
mod tests;
