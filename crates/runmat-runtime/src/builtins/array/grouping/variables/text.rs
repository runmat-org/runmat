use runmat_value::{StringArray, Value};

use super::{column::ColumnLayout, GroupColumn, VariableResult};

pub(super) fn string_columns(
    name: &str,
    value: StringArray,
    layout: ColumnLayout,
) -> VariableResult<Vec<GroupColumn>> {
    let rows = value.rows();
    let columns = value.cols();
    if !layout.split(value.shape(), value.data().len())? {
        let rows = value.data().len();
        let value = StringArray::from_shared_storage(
            value.into_parts().0,
            runmat_value::SharedShape::new_unmanaged(vec![rows, 1]),
        )?;
        return GroupColumn::vector(name, Value::StringArray(value)).map(|column| vec![column]);
    }
    (0..columns)
        .map(|column| {
            let data = (0..rows)
                .map(|row| {
                    value
                        .data()
                        .get(row + column * rows)
                        .cloned()
                        .ok_or_else(|| {
                            super::VariableError::from(
                                "string array shape does not match its storage",
                            )
                        })
                })
                .collect::<VariableResult<Vec<_>>>()?;
            let value = StringArray::from_elements_unbounded(data, vec![rows, 1])?;
            GroupColumn::vector(format!("{name}{}", column + 1), Value::StringArray(value))
        })
        .collect()
}
