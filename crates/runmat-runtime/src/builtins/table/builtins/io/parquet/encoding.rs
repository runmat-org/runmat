use super::controls::{Encoding, Options, RowGroups};
use super::{invalid, scalar_text, BuiltinResult, StructValue, Value, NAME};
use crate::builtins::table::import::parquet_category;
use crate::builtins::table::import::parquet_temporal::{
    duration_days_to_micros, instant_to_micros,
};
use crate::builtins::table::import::{ParquetWriteAxis, PARQUET_AXIS_METADATA};
use arrow_array::{
    builder::LargeStringBuilder, ArrayRef, BooleanArray, Float32Array, Float64Array, Int16Array,
    Int32Array, Int64Array, Int8Array, LargeStringArray, RecordBatch, StructArray,
    Time64MicrosecondArray, TimestampMicrosecondArray, UInt16Array, UInt32Array, UInt64Array,
    UInt8Array,
};
use arrow_schema::{Field, Schema};
use parquet::arrow::arrow_writer::ArrowWriterOptions;
use parquet::arrow::{ArrowSchemaConverter, ArrowWriter};
use parquet::basic::{Compression, Type as PhysicalType};
use parquet::file::properties::{WriterProperties, WriterVersion};
use runmat_value::{
    zoned_datetime::{civil_serial, ZonedArray},
    IntegerStorage, ObjectInstance,
};
use std::sync::Arc;

pub(super) fn encode(
    height: usize,
    original_names: &[String],
    variables: &StructValue,
    options: Options,
    axis: Option<ParquetWriteAxis<'_>>,
    row_names: Option<(String, Vec<String>)>,
) -> BuiltinResult<Vec<u8>> {
    if original_names.is_empty() && axis.is_none() && row_names.is_none() {
        return Err(invalid("a Parquet file needs at least one variable"));
    }
    if original_names.len() != options.names.len() {
        return Err(invalid("Parquet column names do not match the table width"));
    }
    let legacy = options.version == WriterVersion::PARQUET_1_0;
    let mut analyzed = original_names
        .iter()
        .zip(&options.names)
        .map(|(original, name)| {
            let value = variables
                .fields
                .get(original)
                .ok_or_else(|| invalid(format!("missing table variable '{original}'")))?;
            let column_error = |cause: crate::RuntimeError| {
                invalid(format!("variable '{original}': {}", cause.message()))
            };
            field_and_column(name, value, height, legacy).map_err(column_error)
        })
        .collect::<BuiltinResult<Vec<_>>>()?;
    let axis_count = usize::from(axis.is_some()) + usize::from(row_names.is_some());
    if let Some((name, labels)) = row_names {
        if options.names.contains(&name) {
            return Err(invalid(
                "row-name column name conflicts with an exported variable name",
            ));
        }
        let array: ArrayRef = Arc::new(
            labels
                .iter()
                .map(|label| Some(label.as_str()))
                .collect::<LargeStringArray>(),
        );
        analyzed.insert(
            0,
            (Field::new(name, array.data_type().clone(), false), array),
        );
    }
    if let Some(axis) = axis {
        if options.names.contains(&axis.name) {
            return Err(invalid(
                "row-time column name conflicts with an exported variable name",
            ));
        }
        let array = column(axis.value, height, legacy)?;
        let field = Field::new(axis.name, array.data_type().clone(), array.is_nullable())
            .with_metadata(std::collections::HashMap::from([(
                PARQUET_AXIS_METADATA.to_owned(),
                "true".to_owned(),
            )]));
        analyzed.insert(0, (field, array));
    }
    let (fields, columns): (Vec<_>, Vec<_>) = analyzed.into_iter().unzip();
    let schema = Arc::new(Schema::new(fields));
    let batch = RecordBatch::try_new(schema.clone(), columns).map_err(codec_error)?;
    let mut props = WriterProperties::builder()
        .set_writer_version(options.version)
        // Explicit flush is the sole row-group boundary owner.
        .set_max_row_group_row_count(None);
    let physical = ArrowSchemaConverter::new()
        .convert(&schema)
        .map_err(codec_error)?;
    for (leaf, column) in physical.columns().iter().enumerate() {
        let index = physical.get_column_root_idx(leaf);
        let path = column.path().clone();
        let data_index = index.checked_sub(axis_count);
        let encoding = data_index.map_or(Encoding::Auto, |i| options.encoding[i]);
        let compression = data_index.map_or(Compression::SNAPPY, |i| options.compression[i]);
        let logical = column.physical_type() == PhysicalType::BOOLEAN;
        let dictionary = match encoding {
            Encoding::Auto => !logical,
            Encoding::Plain => false,
            Encoding::Dictionary if !logical => true,
            Encoding::Dictionary => {
                return Err(invalid(
                    "logical arrays do not support Parquet dictionary encoding",
                ))
            }
        };
        props = props
            .set_column_compression(path.clone(), compression)
            .set_column_dictionary_enabled(path, dictionary);
    }
    let writer_options = ArrowWriterOptions::new()
        .with_properties(props.build())
        .with_parquet_schema(physical);
    let mut writer = ArrowWriter::try_new_with_options(Vec::new(), schema, writer_options)
        .map_err(codec_error)?;
    match options.groups {
        RowGroups::Uniform(limit) => {
            for offset in (0..height).step_by(limit.get()) {
                writer
                    .write(&batch.slice(offset, limit.get().min(height - offset)))
                    .map_err(codec_error)?;
                writer.flush().map_err(codec_error)?;
            }
        }
        RowGroups::Exact(groups) => {
            let mut offset = 0;
            for size in groups {
                if size != 0 {
                    writer
                        .write(&batch.slice(offset, size))
                        .map_err(codec_error)?;
                    writer.flush().map_err(codec_error)?;
                    offset += size;
                }
            }
        }
    }
    writer.into_inner().map_err(codec_error)
}

fn codec_error(source: impl crate::runtime_error::RuntimeErrorSourceBound) -> crate::RuntimeError {
    crate::build_runtime_error(format!("{NAME}: Parquet encoding failed"))
        .with_builtin(NAME)
        .with_identifier("RunMat:parquetwrite:EncodeFailed")
        .with_source(source)
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}

fn column_shape(shape: &[usize], height: usize) -> bool {
    shape.first() == Some(&height) && shape.iter().skip(1).all(|&extent| extent == 1)
}

/// One table variable as an Arrow field and column. Categorical variables
/// keep their dictionary, ordinal flag and category metadata at any depth.
fn field_and_column(
    name: &str,
    value: &Value,
    height: usize,
    legacy: bool,
) -> BuiltinResult<(Field, ArrayRef)> {
    if let Value::Object(object) = value {
        if object.is_class(runmat_types::standard::CATEGORICAL) {
            let categories = parquet_category::encode(object, height)?;
            let field = Field::new(
                name,
                categories.array.data_type().clone(),
                categories.array.is_nullable(),
            )
            .with_dict_is_ordered(categories.ordinal)
            .with_metadata(categories.metadata);
            return Ok((field, categories.array));
        }
    }
    let array = column(value, height, legacy)?;
    Ok((
        Field::new(name, array.data_type().clone(), array.is_nullable()),
        array,
    ))
}

fn column(value: &Value, height: usize, legacy: bool) -> BuiltinResult<ArrayRef> {
    column_inner(value, height, legacy)
}

fn column_inner(value: &Value, height: usize, legacy: bool) -> BuiltinResult<ArrayRef> {
    let array: ArrayRef = match value {
        Value::Num(value) if height == 1 => {
            Arc::new(Float64Array::from(vec![(!value.is_nan()).then_some(*value)]))
        }
        Value::Int(value) if height == 1 => {
            integer(&IntegerStorage::from_scalar(value.clone()), legacy)
        }
        Value::Bool(value) if height == 1 => Arc::new(BooleanArray::from(vec![*value])),
        Value::Tensor(value) if column_shape(value.shape(), height) => {
            if let Some(values) = value.as_f64_slice() {
                Arc::new(
                    values.iter().copied().map(|value| (!value.is_nan()).then_some(value))
                        .collect::<Float64Array>(),
                )
            } else if let Some(values) = value.as_f32_slice() {
                Arc::new(
                    values.iter().copied().map(|value| (!value.is_nan()).then_some(value))
                        .collect::<Float32Array>(),
                )
            } else if let Some(values) = value.integer_storage() {
                integer(values, legacy)
            } else {
                return Err(invalid("expected a real numeric column"));
            }
        }
        Value::LogicalArray(value) if column_shape(&value.shape, height) => {
            Arc::new(BooleanArray::from(
                value
                    .data
                    .iter()
                    .map(|&value| value != 0)
                    .collect::<Vec<_>>(),
            ))
        }
        Value::String(value) if height == 1 => {
            Arc::new(LargeStringArray::from(vec![value.as_str()]))
        }
        Value::StringArray(value) if column_shape(value.shape(), height) => Arc::new(
            value
                .data()
                .iter()
                .map(|value| value.as_str())
                .collect::<LargeStringArray>(),
        ),
        Value::CharArray(value) if value.rows == height => {
            value.validate_layout().map_err(invalid)?;
            if value.shape.iter().skip(2).any(|&extent| extent != 1) {
                return Err(invalid("character columns must contain one matrix of rows"));
            }
            let rows = super::super::char_rows(value)?;
            Arc::new(
                rows.iter()
                    .map(|row| Some(row.as_str()))
                    .collect::<LargeStringArray>(),
            )
        }
        Value::Cell(value) if column_shape(&value.shape, height) => {
            if value.data().iter().any(|item| !matches!(item, Value::CharArray(_))) {
                return list_column(value.data(), legacy);
            }
            let mut text = LargeStringBuilder::new();
            for item in value.data() {
                let Value::CharArray(chars) = item else {
                    return Err(invalid("cellstr columns require character vectors"));
                };
                chars.validate_layout().map_err(invalid)?;
                if chars.rows != 1 || chars.shape.iter().skip(2).any(|&extent| extent != 1) {
                    return Err(invalid("cellstr columns require character row vectors"));
                }
                text.append_value(scalar_text(item, "cellstr entry")?);
            }
            Arc::new(text.finish())
        }
        Value::Object(object)
            if object.is_class(runmat_types::standard::TABLE)
                || object.is_class(runmat_types::standard::TIMETABLE) =>
        {
            nested_table_column(object, height, legacy)?
        }
        _ if crate::builtins::duration::is_duration_object(value) => {
            duration_column(value, height)?
        }
        Value::Object(object) if object.is_class(runmat_types::standard::DATETIME) => {
            datetime_column(object, height)?
        }
        _ => {
            return Err(invalid(
                "expected a host real numeric, logical, character, string, cellstr, duration, or datetime column",
            ))
        }
    };
    Ok(array)
}

/// MATLAB cells other than cellstr become Arrow LargeList arrays
/// (www.mathworks.com/help/matlab/import_export/datatype-mappings-matlab-parquet.html,
/// "cell"): each cell holds one list element, a vector of one type, a string
/// array, or a nested cell for a list of lists. Missing strings and NaN
/// values are null list items; an empty array is an empty list.
fn list_column(cells: &[Value], legacy: bool) -> BuiltinResult<ArrayRef> {
    let mut children = Vec::with_capacity(cells.len());
    for item in cells {
        children.push(list_item(item, legacy)?);
    }
    let child_type = children
        .iter()
        .find(|child| !child.is_empty())
        .or_else(|| children.first())
        .map(|child| child.data_type().clone())
        .unwrap_or(arrow_schema::DataType::Float64);
    let mut offsets = Vec::with_capacity(children.len() + 1);
    offsets.push(0_i64);
    let mut parts: Vec<ArrayRef> = Vec::with_capacity(children.len());
    for child in children {
        let child = if child.data_type() == &child_type {
            child
        } else if child.is_empty() {
            arrow_array::new_empty_array(&child_type)
        } else {
            return Err(invalid(format!(
                "LIST cells must hold one element type; found {} and {}",
                child_type,
                child.data_type()
            )));
        };
        let last = *offsets.last().expect("first offset");
        offsets.push(last + child.len() as i64);
        parts.push(child);
    }
    let refs = parts.iter().map(|part| part.as_ref()).collect::<Vec<_>>();
    let values = if refs.is_empty() {
        arrow_array::new_empty_array(&child_type)
    } else {
        arrow_select::concat::concat(&refs).map_err(codec_error)?
    };
    let field = Arc::new(Field::new_list_field(child_type, true));
    Ok(Arc::new(
        arrow_array::LargeListArray::try_new(
            field,
            arrow_buffer::OffsetBuffer::new(offsets.into()),
            values,
            None,
        )
        .map_err(codec_error)?,
    ))
}

fn list_item(item: &Value, legacy: bool) -> BuiltinResult<ArrayRef> {
    let vector = |shape: &[usize]| {
        let count: usize = shape.iter().product();
        let non_unit = shape.iter().filter(|&&extent| extent != 1).count();
        (non_unit <= 1 || count == 0).then_some(count)
    };
    let len = match item {
        Value::Cell(cell) => return list_column(cell.data(), legacy),
        Value::Num(_) | Value::Int(_) | Value::Bool(_) | Value::String(_) => Some(1),
        Value::CharArray(chars) if chars.rows <= 1 => {
            let text = if chars.cols == 0 {
                String::new()
            } else {
                scalar_text(item, "LIST text")?
            };
            return Ok(Arc::new(LargeStringArray::from(vec![text.as_str()])));
        }
        Value::Tensor(value) => vector(value.shape()),
        Value::LogicalArray(value) => vector(&value.shape),
        Value::StringArray(value) => vector(value.shape()),
        _ => None,
    }
    .ok_or_else(|| {
        invalid("LIST cells must hold vectors, string arrays, character vectors, or cells")
    })?;
    if len == 0 && matches!(item, Value::Tensor(_)) {
        return Ok(arrow_array::new_empty_array(
            &arrow_schema::DataType::Float64,
        ));
    }
    flat_values(item, len, legacy)
}

/// A vector of `len` values in column-major order, whatever its orientation.
fn flat_values(item: &Value, len: usize, legacy: bool) -> BuiltinResult<ArrayRef> {
    match item {
        Value::Tensor(value) => {
            let column = value.clone().reshape(vec![len, 1]).map_err(invalid)?;
            column_inner(&Value::Tensor(column), len, legacy)
        }
        Value::LogicalArray(value) => Ok(Arc::new(BooleanArray::from(
            value.data.iter().map(|&bit| bit != 0).collect::<Vec<_>>(),
        ))),
        Value::StringArray(value) => Ok(Arc::new(
            value
                .data()
                .iter()
                .map(|text| text.as_str())
                .collect::<LargeStringArray>(),
        )),
        other => column_inner(other, len, legacy),
    }
}

/// A nested table or timetable becomes an Arrow Struct. Its row names, or a
/// nested timetable's row times, are a leading field named for the first
/// dimension (www.mathworks.com/help/matlab/import_export/datatype-mappings-matlab-parquet.html,
/// "nested table" and "nested timetable"). Children may be any supported
/// variable, including further tables and LIST cells.
fn nested_table_column(
    object: &ObjectInstance,
    height: usize,
    legacy: bool,
) -> BuiltinResult<ArrayRef> {
    use crate::builtins::table::{
        table_height, table_variable_names_from_object, table_variables_ref,
    };
    if object.selected_class().is_some()
        || object.has_native_payload()
        || table_height(object)? != height
    {
        return Err(invalid(
            "nested tables must have the same height as the table",
        ));
    }
    let names = table_variable_names_from_object(object)?;
    let variables =
        table_variables_ref(object)?.ok_or_else(|| invalid("missing nested variable storage"))?;
    let mut fields = Vec::with_capacity(names.len() + 1);
    let mut columns = Vec::with_capacity(names.len() + 1);
    if let Some(axis) = crate::builtins::table::import::parquet_write_axis(object, height)
        .map_err(|cause| invalid(cause.message()))?
    {
        let array = column(axis.value, height, legacy)?;
        fields.push(Field::new(
            axis.name,
            array.data_type().clone(),
            array.is_nullable(),
        ));
        columns.push(array);
    }
    if let Some((name, labels)) =
        crate::builtins::table::import::parquet_write_row_names(object, height)
            .map_err(|cause| invalid(cause.message()))?
    {
        let array: ArrayRef = Arc::new(
            labels
                .iter()
                .map(|label| Some(label.as_str()))
                .collect::<LargeStringArray>(),
        );
        fields.push(Field::new(name, array.data_type().clone(), false));
        columns.push(array);
    }
    for name in names {
        let value = variables
            .fields
            .get(&name)
            .ok_or_else(|| invalid("missing nested table variable"))?;
        let (field, array) = field_and_column(&name, value, height, legacy)
            .map_err(|cause| invalid(format!("nested variable '{name}': {}", cause.message())))?;
        fields.push(field);
        columns.push(array);
    }
    if fields.is_empty() {
        return Err(invalid(
            "a nested Parquet table needs at least one variable",
        ));
    }
    Ok(Arc::new(
        StructArray::try_new(fields.into(), columns, None).map_err(codec_error)?,
    ))
}

fn datetime_column(column: &ObjectInstance, height: usize) -> BuiltinResult<ArrayRef> {
    if column.selected_class().is_some() || column.has_native_payload() {
        return Err(invalid(
            "datetime columns require built-in datetime storage",
        ));
    }
    if let Some(instants) = ZonedArray::from_object(column).map_err(invalid)? {
        if !column_shape(instants.shape(), height) {
            return Err(invalid("expected a single datetime column"));
        }
        let ticks = (0..height)
            .map(|row| {
                instants
                    .at(row)
                    .map_err(invalid)?
                    .map(|instant| {
                        instant_to_micros(instant).ok_or_else(|| {
                            invalid("datetime exceeds the Parquet microsecond range")
                        })
                    })
                    .transpose()
            })
            .collect::<BuiltinResult<Vec<_>>>()?;
        // Values are already UTC instants. The Arrow field carries their
        // original zone without a second conversion or local host lookup.
        return Ok(Arc::new(
            TimestampMicrosecondArray::from(ticks).with_timezone(instants.zone()),
        ));
    }
    let civil_micros = |days| {
        if f64::is_nan(days) {
            return Ok(None);
        }
        let civil = crate::builtins::datetime::naive_from_datenum(days)
            .map_err(|cause| invalid(cause.message()))?;
        // Unix civil epoch arithmetic; the Arrow field has no TimeZone.
        Ok(Some(civil.and_utc().timestamp_micros()))
    };
    let ticks = match civil_serial(column).map_err(invalid)? {
        Some(Value::Num(days)) if height == 1 => vec![civil_micros(*days)?],
        Some(Value::Tensor(days)) if column_shape(days.shape(), height) => days
            .as_f64_slice()
            .ok_or_else(|| invalid("datetime columns require host civil serial storage"))?
            .iter()
            .copied()
            .map(civil_micros)
            .collect::<BuiltinResult<Vec<_>>>()?,
        _ => return Err(invalid("expected a single datetime column")),
    };
    Ok(Arc::new(TimestampMicrosecondArray::from(ticks)))
}

fn duration_column(value: &Value, height: usize) -> BuiltinResult<ArrayRef> {
    let micros = |days| duration_days_to_micros(days).map_err(invalid);
    let ticks = match crate::builtins::duration::duration_host_component(value)? {
        Value::Num(days) if height == 1 => vec![micros(*days)?],
        Value::Tensor(days) if column_shape(days.shape(), height) => {
            if let Some(values) = days.as_f64_slice() {
                values
                    .iter()
                    .copied()
                    .map(micros)
                    .collect::<BuiltinResult<_>>()?
            } else if let Some(values) = days.as_f32_slice() {
                values
                    .iter()
                    .copied()
                    .map(f64::from)
                    .map(micros)
                    .collect::<BuiltinResult<_>>()?
            } else {
                return Err(invalid("duration values require real host day storage"));
            }
        }
        _ => return Err(invalid("expected a single duration column")),
    };
    // No adjusted_to_utc field metadata: Arrow emits Parquet TIME(MICROS,false).
    Ok(Arc::new(Time64MicrosecondArray::from(ticks)))
}

fn integer(values: &IntegerStorage, legacy: bool) -> ArrayRef {
    match values {
        IntegerStorage::I8(v) => Arc::new(Int8Array::from(v.to_vec())),
        IntegerStorage::I16(v) => Arc::new(Int16Array::from(v.to_vec())),
        IntegerStorage::I32(v) => Arc::new(Int32Array::from(v.to_vec())),
        IntegerStorage::I64(v) => Arc::new(Int64Array::from(v.to_vec())),
        IntegerStorage::U8(v) => Arc::new(UInt8Array::from(v.to_vec())),
        IntegerStorage::U16(v) => Arc::new(UInt16Array::from(v.to_vec())),
        IntegerStorage::U32(v) if legacy => Arc::new(Int64Array::from(
            v.iter().map(|value| i64::from(*value)).collect::<Vec<_>>(),
        )),
        IntegerStorage::U32(v) => Arc::new(UInt32Array::from(v.to_vec())),
        IntegerStorage::U64(v) => Arc::new(UInt64Array::from(v.to_vec())),
    }
}

#[cfg(test)]
mod tests;
