use runmat_value::{CellArray, CharArray, StringArray, Value};

pub(super) fn scalar(text: runmat_value::StringElement) -> crate::BuiltinResult<Value> {
    CellArray::new(vec![character(&text)], 1, 1)
        .map(Value::Cell)
        .map_err(super::super::error::internal)
}

pub(super) fn array(array: StringArray) -> crate::BuiltinResult<Value> {
    let values = array.data().iter().map(character).collect::<Vec<_>>();
    CellArray::from_column_major(values, array.shape.as_slice().to_vec())
        .map(Value::Cell)
        .map_err(super::super::error::internal)
}

fn character(text: &runmat_value::StringElement) -> Value {
    Value::CharArray(CharArray::new_row(text.as_str().unwrap_or_default()))
}
