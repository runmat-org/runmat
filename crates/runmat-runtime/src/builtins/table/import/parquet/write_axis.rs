//! Table row names and timetable row times as the columns parquetwrite
//! writes. Shared by every host; the reader's axis mapping is in timetable.rs.
use super::*;

// Optional identification in our writer's Arrow schema. The physical column
// is an ordinary TIMESTAMP or TIME column for readers that ignore the hint.
pub(in crate::builtins::table) const PARQUET_AXIS_METADATA: &str = "runmat.timetable.row_times.v1";

pub(in crate::builtins::table) struct ParquetWriteAxis<'a> {
    pub name: String,
    pub value: &'a Value,
}

/// Table row names as the column parquetwrite writes for them: "Table row
/// names ... are converted into a new table variable before being written"
/// (www.mathworks.com/help/matlab/ref/parquetwrite.html). The column takes
/// the first dimension name (`Row` by default).
pub(in crate::builtins::table) fn parquet_write_row_names(
    object: &ObjectInstance,
    height: usize,
) -> BuiltinResult<Option<(String, Vec<String>)>> {
    if object.is_class(TIMETABLE_CLASS) {
        return Ok(None);
    }
    let rows = (0..height).collect::<Vec<_>>();
    let Some(names) = crate::builtins::table::selected_row_names(object, &rows)? else {
        return Ok(None);
    };
    if names.len() != height {
        return Err(invalid_variable(
            "parquetwrite: table row names must have one name per row",
        ));
    }
    let props = table_public_properties(object)?;
    let name = props
        .fields
        .get(DIMENSION_NAMES)
        .map(string_list)
        .transpose()?
        .and_then(|dimensions| dimensions.into_iter().next())
        .filter(|name| !name.is_empty())
        .unwrap_or_else(|| "Row".to_owned());
    Ok(Some((name, names)))
}

pub(in crate::builtins::table) fn parquet_write_axis(
    object: &ObjectInstance,
    height: usize,
) -> BuiltinResult<Option<ParquetWriteAxis<'_>>> {
    if !object.is_class(TIMETABLE_CLASS) {
        return Ok(None);
    }
    let value = timetable_row_times_ref(object)?
        .ok_or_else(|| invalid_variable("parquetwrite: timetable has no row times"))?;
    validate_explicit_row_times(value, height)?;
    let props = table_public_properties(object)?;
    let dimensions = props
        .fields
        .get(DIMENSION_NAMES)
        .ok_or_else(|| invalid_variable("parquetwrite: timetable has no dimension names"))?;
    let dimensions = string_list(dimensions)?;
    let [name, _] = &dimensions[..] else {
        return Err(invalid_variable(
            "parquetwrite: timetable requires two dimension names",
        ));
    };
    if name.is_empty() {
        return Err(invalid_variable(
            "parquetwrite: row-time column name cannot be empty",
        ));
    }
    Ok(Some(ParquetWriteAxis {
        name: name.clone(),
        value,
    }))
}
