use runmat_value::Value;


/// cellstr(C) of a categorical or nominal array: each element's category
/// name as a character vector, '<undefined>' for undefined elements, in the
/// shape of C (www.mathworks.com/help/matlab/ref/cellstr.html).
pub(super) fn convert(object: &runmat_value::ObjectInstance) -> crate::BuiltinResult<Value> {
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
        .map_err(super::super::error::internal)
}
