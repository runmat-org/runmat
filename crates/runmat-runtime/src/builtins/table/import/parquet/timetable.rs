//! Map an ordinary Parquet time column to a canonical timetable row axis.
use super::controls::{ParquetReadOptions, ParquetRowTimes};
use super::*;
use arrow_schema::{DataType, Schema, TimeUnit};

// Optional identification in our writer's Arrow schema. The physical column
// is an ordinary TIMESTAMP or TIME column for readers that ignore the hint.
pub(in crate::builtins::table) const PARQUET_AXIS_METADATA: &str = "runmat.timetable.row_times.v1";

pub(in crate::builtins::table) struct ParquetWriteAxis<'a> {
    pub name: String,
    pub value: &'a Value,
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

pub(super) fn is_time_field(data: &DataType) -> bool {
    matches!(
        data,
        DataType::Date32
            | DataType::Date64
            | DataType::Timestamp(..)
            | DataType::Time32(TimeUnit::Millisecond)
            | DataType::Time64(TimeUnit::Microsecond | TimeUnit::Nanosecond)
    )
}

pub(super) fn select_axis_column(
    schema: &Schema,
    selected: &[String],
    options: &ParquetReadOptions,
) -> BuiltinResult<Option<String>> {
    if !options.timetable_requested() {
        return Ok(None);
    }
    if let Some(ParquetRowTimes::Variable(name)) = &options.row_times {
        let (_, field) = schema.column_with_name(name).ok_or_else(|| {
            invalid_argument(format!("parquetread: unknown RowTimes variable '{name}'"))
        })?;
        if !is_time_field(field.data_type()) {
            return Err(invalid_argument(
                "parquetread: RowTimes variable must contain datetime or duration values",
            ));
        }
        return Ok(Some(name.clone()));
    }
    if options.row_times.is_some() || options.sample_rate.is_some() || options.time_step.is_some() {
        return Ok(None);
    }
    let mut marked = schema.fields().iter().filter(|field| {
        field
            .metadata()
            .get(PARQUET_AXIS_METADATA)
            .is_some_and(|value| value == "true")
    });
    if let Some(field) = marked.next() {
        if marked.next().is_some() || !is_time_field(field.data_type()) {
            return Err(invalid_argument(
                "parquetread: invalid timetable row-time metadata",
            ));
        }
        return Ok(Some(field.name().clone()));
    }
    selected.iter().find(|name| {
        schema.column_with_name(name).is_some_and(|(_, field)| is_time_field(field.data_type()))
    }).cloned().map(Some).ok_or_else(|| invalid_argument(
        "parquetread: timetable output needs a datetime/duration column, RowTimes, SampleRate, or TimeStep",
    ))
}

pub(super) fn publish(
    runtime: Option<&crate::context::RuntimeContext>,
    mut names: Vec<String>,
    mut columns: Vec<Value>,
    height: usize,
    axis: Option<String>,
    options: &ParquetReadOptions,
) -> BuiltinResult<Value> {
    let times = if let Some(name) = &axis {
        let index = names
            .iter()
            .position(|column| column == name)
            .ok_or_else(|| invalid_variable("parquetread: missing decoded row-time column"))?;
        names.remove(index);
        columns.remove(index)
    } else if let Some(ParquetRowTimes::Vector(times)) = &options.row_times {
        explicit_axis(runtime, times, height)?
    } else {
        array2timetable_row_times(
            &Array2TimetableOptions {
                sample_rate: options.sample_rate.clone(),
                time_step: options.time_step.clone(),
                start_time: options.start_time.clone(),
                ..Array2TimetableOptions::default()
            },
            height,
        )?
    };
    validate_explicit_row_times(&times, height)?;
    let mut reserved = names.clone();
    reserved.push(axis.unwrap_or_else(|| "Time".to_owned()));
    reserved.push(DEFAULT_VARIABLE_DIM_NAME.to_owned());
    let dimensions = make_unique_names(reserved).split_off(names.len());
    let mut result = table_from_retained_columns_with_class_and_height(
        runtime,
        TIMETABLE_CLASS,
        names,
        columns.iter(),
        None,
        Some(height),
    )?;
    let Value::Object(object) = &mut result else {
        unreachable!("canonical timetable constructor")
    };
    set_timetable_row_times(runtime, object, Some(times))?;
    if dimensions != ["Time", DEFAULT_VARIABLE_DIM_NAME] {
        let properties = table_public_properties(object)?;
        let dimensions =
            Value::StringArray(StringArray::new(dimensions, vec![1, 2]).map_err(invalid_variable)?);
        let (properties, _roots) =
            replace_struct_fields(runtime, &properties, &[(DIMENSION_NAMES, dimensions)])?;
        sync_table_properties(runtime, object, properties)?;
    }
    Ok(result)
}

fn explicit_axis(
    runtime: Option<&crate::context::RuntimeContext>,
    times: &Value,
    height: usize,
) -> BuiltinResult<Value> {
    if validate_explicit_row_times(times, height).is_ok() {
        return Ok(times.clone());
    }
    let datetime = crate::builtins::datetime::is_datetime_object(times);
    let tensor = if datetime {
        crate::builtins::datetime::serials_from_datetime_value(times)?
    } else {
        crate::builtins::duration::duration_tensor_from_duration_value(times)?
    };
    let shape = tensor.shape();
    if tensor.len() != height
        || shape.first() != Some(&1)
        || shape.get(1) != Some(&height)
        || shape.iter().skip(2).any(|&extent| extent != 1)
    {
        return Err(invalid_argument(format!(
            "parquetread: RowTimes must be a datetime or duration vector with {height} elements"
        )));
    }
    let tensor = tensor.reshape(vec![height, 1]).map_err(invalid_variable)?;
    if datetime {
        crate::builtins::datetime::datetime_object_from_serial_tensor(
            runtime,
            tensor,
            crate::builtins::datetime::datetime_format_from_value(times)?,
        )
    } else {
        crate::builtins::duration::duration_object_from_days_tensor(
            runtime,
            tensor,
            crate::builtins::duration::duration_format_from_value(times)?,
        )
    }
}
