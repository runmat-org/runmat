mod cell;
mod character;
mod input;
mod string;
mod symbolic;

use runmat_builtins::{CELLSTR_CELL_INPUT_EXTENSION, CELLSTR_SYMBOLIC_INPUT_EXTENSION};
use runmat_value::Value;

pub(super) fn convert(value: Value) -> crate::BuiltinResult<Value> {
    if let Value::Object(object) = &value {
        if object.is_class(runmat_types::standard::CATEGORICAL)
            || object.is_class(runmat_types::standard::NOMINAL)
        {
            return categorical(object);
        }
    }
    match input::classify(value) {
        input::Input::Character(array) => character::convert(array),
        input::Input::String(text) => string::scalar(text),
        input::Input::StringArray(array) => string::array(array),
        // A cell array of character vectors comes back unaltered
        // (cellstr.html); string elements inside a cell are a RunMat extension.
        input::Input::Cell(array) if cell::is_cellstr(&array) => Ok(Value::Cell(array)),
        input::Input::Cell(array) => {
            crate::compatibility::ensure_builtin_extension_enabled(
                &CELLSTR_CELL_INPUT_EXTENSION,
                "cellstr",
            )?;
            cell::convert(array)
        }
        input::Input::Symbolic(expression) => {
            crate::compatibility::ensure_builtin_extension_enabled(
                &CELLSTR_SYMBOLIC_INPUT_EXTENSION,
                "cellstr",
            )?;
            symbolic::scalar(expression)
        }
        input::Input::SymbolicArray(array) => {
            crate::compatibility::ensure_builtin_extension_enabled(
                &CELLSTR_SYMBOLIC_INPUT_EXTENSION,
                "cellstr",
            )?;
            symbolic::array(array)
        }
        input::Input::Unsupported => Err(super::error::invalid_input()),
    }
}

/// cellstr(C) of a categorical or nominal array: each element's category
/// name as a character vector, '<undefined>' for undefined elements, in the
/// shape of C (www.mathworks.com/help/matlab/ref/cellstr.html).
fn categorical(object: &runmat_value::ObjectInstance) -> crate::BuiltinResult<Value> {
    let labels = crate::builtins::table::categorical_observation_labels(object)?;
    let shape = match object.property("Codes") {
        Some(Value::Tensor(codes)) => codes.shape().to_vec(),
        _ => vec![labels.len(), usize::from(!labels.is_empty())],
    };
    let cells = labels
        .into_iter()
        .map(|label| {
            Value::CharArray(runmat_value::CharArray::new_row(
                label.as_deref().unwrap_or("<undefined>"),
            ))
        })
        .collect();
    // Labels come in column-major element order (cellstr.html: same size as A).
    runmat_value::CellArray::from_column_major(cells, shape)
        .map(Value::Cell)
        .map_err(super::error::internal)
}
