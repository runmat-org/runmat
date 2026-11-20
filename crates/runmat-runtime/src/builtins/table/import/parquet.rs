use super::*;
use runmat_value::{IntValue, IntegerStorage, NumericScalar};

mod controls;
#[cfg(not(target_arch = "wasm32"))]
mod naming;
#[cfg(not(target_arch = "wasm32"))]
mod timetable;
#[cfg(not(target_arch = "wasm32"))]
use super::parquet_category::{self, CategoryColumn};
pub(in crate::builtins::table) use controls::ParquetReadOptions;
#[cfg(not(target_arch = "wasm32"))]
pub(in crate::builtins::table) use timetable::{
    parquet_write_axis, ParquetWriteAxis, PARQUET_AXIS_METADATA,
};

pub(in crate::builtins::table) async fn read_parquet_table(
    runtime: Option<&crate::context::RuntimeContext>,
    path: &Path,
    options: &ParquetReadOptions,
) -> BuiltinResult<Value> {
    read_parquet_table_impl(runtime, path, options).await
}

pub(in crate::builtins::table) async fn parquet_file_info(path: &Path) -> BuiltinResult<Value> {
    parquet_file_info_impl(path).await
}

#[cfg(target_arch = "wasm32")]
async fn read_parquet_table_impl(
    _runtime: Option<&crate::context::RuntimeContext>,
    _path: &Path,
    _options: &ParquetReadOptions,
) -> BuiltinResult<Value> {
    Err(table_error(
        &TABLE_ERROR_UNSUPPORTED_FILE,
        "parquetread: Parquet decoding is available in native host runtimes",
    ))
}

#[cfg(target_arch = "wasm32")]
async fn parquet_file_info_impl(_path: &Path) -> BuiltinResult<Value> {
    Err(table_error(
        &TABLE_ERROR_UNSUPPORTED_FILE,
        "parquetinfo: Parquet metadata inspection is available in native host runtimes",
    ))
}

#[cfg(not(target_arch = "wasm32"))]
async fn read_parquet_table_impl(
    runtime: Option<&crate::context::RuntimeContext>,
    path: &Path,
    options: &ParquetReadOptions,
) -> BuiltinResult<Value> {
    use super::parquet_temporal::{
        time_to_duration_days, timestamp_to_instant, MICROS_PER_DAY, MILLIS_PER_DAY, NANOS_PER_DAY,
    };
    use ::parquet::arrow::{arrow_reader::ParquetRecordBatchReaderBuilder, ProjectionMask};
    use ::parquet::basic::LogicalType;
    use arrow_array::{
        types::{Date32Type, Date64Type},
        Array, BooleanArray, Float32Array, Float64Array, Int16Array, Int32Array, Int64Array,
        Int8Array, LargeStringArray, RecordBatch, StringArray as ArrowStringArray,
        Time32MillisecondArray, Time64MicrosecondArray, Time64NanosecondArray,
        TimestampMicrosecondArray, TimestampMillisecondArray, TimestampNanosecondArray,
        TimestampSecondArray, UInt16Array, UInt32Array, UInt64Array, UInt8Array,
    };
    use arrow_schema::{DataType, TimeUnit};

    let authority_error = |source| {
        crate::context::host_allocation::host_allocation_runtime_error(
            runtime,
            "RunMat:parquetread:HostAllocation",
            "parquetread: the selected Arrow workspace changed",
            source,
        )
    };
    let capture_workspace = |purpose| -> BuiltinResult<_> {
        crate::context::host_allocation::require_unbounded_workspace(
            runtime,
            "parquetread",
            purpose,
        )?;
        let selected = runtime
            .map(crate::context::host_allocation::CapturedHostAllocation::capture)
            .transpose()
            .map_err(authority_error)?;
        if selected.as_ref().is_some_and(|owner| owner.is_managed()) {
            return Err(authority_error(
                crate::context::host_allocation::HostAllocationError::StaleAuthority,
            ));
        }
        Ok(selected)
    };
    let timetable_requested = options.timetable_requested();
    let timetable_workspace = if timetable_requested {
        capture_workspace("timetable decoding requires an unrestricted Arrow workspace")?
    } else {
        None
    };
    let bytes = bytes::Bytes::from(read_file_bytes(path).await?);
    if let Some((runtime, selected)) = runtime.zip(timetable_workspace.as_ref()) {
        selected.check(runtime).map_err(authority_error)?;
    }
    let builder = ParquetRecordBatchReaderBuilder::try_new(bytes).map_err(|err| {
        table_error_with_source(
            &TABLE_ERROR_UNSUPPORTED_FILE,
            format!(
                "parquetread: unable to read parquet schema '{}': {err}",
                path.display()
            ),
            err,
        )
    })?;
    let schema = builder.schema().clone();
    let (mut selected_indices, mut selected_names) =
        selected_columns(schema.fields().iter().map(|field| field.name()), options)?;
    let axis_name = timetable::select_axis_column(schema.as_ref(), &selected_names, options)?;
    if let Some(name) = axis_name
        .as_ref()
        .filter(|name| !selected_names.contains(name))
    {
        let (index, _) = schema
            .column_with_name(name)
            .expect("selected timetable field");
        selected_indices.push(index);
        selected_names.push(name.clone());
    }
    let published_names = naming::project(
        schema.fields().iter().map(|field| field.name().as_str()),
        &selected_names,
        options.naming_rule,
    )?;
    let published_axis = axis_name.map(|axis| {
        published_names[selected_names
            .iter()
            .position(|name| *name == axis)
            .expect("the projected axis is a decoded column")]
        .clone()
    });
    let selected_projection =
        ProjectionMask::roots(builder.parquet_schema(), selected_indices.to_vec());
    let row_groups = selected_row_groups(builder.metadata().num_row_groups(), options)?;
    let categorical = selected_indices
        .iter()
        .any(|&index| parquet_category::supports(schema.field(index).data_type()));
    if categorical {
        crate::context::host_allocation::require_unbounded_workspace(
            runtime,
            "parquetread",
            "categorical Parquet decoding requires an unrestricted Arrow workspace",
        )?;
    }
    let mut columns = selected_names
        .iter()
        .map(|name| {
            let (_, field) = schema.column_with_name(name).ok_or_else(|| {
                invalid_variable(format!(
                    "parquetread: schema is missing projected column '{name}'"
                ))
            })?;
            let adjusted_to_utc = match field.data_type() {
                DataType::Timestamp(..) => builder
                    .parquet_schema()
                    .columns()
                    .iter()
                    .find(|column| column.path().parts() == std::slice::from_ref(name))
                    .and_then(|column| match column.logical_type_ref() {
                        Some(LogicalType::Timestamp(timestamp)) => {
                            Some(timestamp.is_adjusted_to_u_t_c)
                        }
                        _ => None,
                    }),
                _ => None,
            };
            ParquetColumnBuilder::from_arrow(field, adjusted_to_utc)
        })
        .collect::<BuiltinResult<Vec<_>>>()?;
    let zoned = columns
        .iter()
        .any(|column| matches!(column, ParquetColumnBuilder::ZonedDateTime { .. }));
    let selected = if timetable_requested {
        timetable_workspace
    } else if zoned || categorical {
        capture_workspace("typed Parquet decoding requires an unrestricted Arrow workspace")?
    } else {
        None
    };
    let check_authority = || -> BuiltinResult<()> {
        if let Some((runtime, selected)) = runtime.zip(selected.as_ref()) {
            selected.check(runtime).map_err(authority_error)?;
        }
        Ok(())
    };
    let mut batch_reader = builder
        .with_projection(selected_projection)
        .with_row_groups(row_groups)
        .build()
        .map_err(|err| {
            table_error_with_source(
                &TABLE_ERROR_UNSUPPORTED_FILE,
                format!(
                    "parquetread: unable to decode parquet file '{}': {err}",
                    path.display()
                ),
                err,
            )
        })?;

    let mut height = 0usize;
    loop {
        check_authority()?;
        let Some(batch) = batch_reader.next() else {
            break;
        };
        let batch = batch.map_err(|err| {
            table_error_with_source(
                &TABLE_ERROR_UNSUPPORTED_FILE,
                format!(
                    "parquetread: unable to decode record batch '{}': {err}",
                    path.display()
                ),
                err,
            )
        })?;
        height = height
            .checked_add(batch.num_rows())
            .ok_or_else(|| invalid_variable("parquetread: row count exceeds platform limits"))?;
        check_authority()?;
        append_record_batch(&batch, &selected_names, &mut columns)?;
    }

    let mut values = Vec::with_capacity(columns.len());
    let mut roots = Vec::with_capacity(if zoned { columns.len() } else { 0 });
    for column in columns {
        check_authority()?;
        let value = column.into_value(runtime).await?;
        check_authority()?;
        if zoned {
            // Another canonical zoned constructor can suspend. Keep the
            // already completed columns alive through that suspension.
            let (value, lease) =
                crate::execution::RootedValue::in_optional_context(value, runtime)?
                    .into_value_and_lease();
            roots.push(lease);
            values.push(value);
        } else {
            values.push(value);
        }
    }
    let table = if timetable_requested {
        timetable::publish(
            runtime,
            published_names,
            values,
            height,
            published_axis,
            options,
        )?
    } else {
        table_from_columns_with_properties(published_names, values, None)?
    };
    check_authority()?;
    return Ok(table);

    fn append_record_batch(
        batch: &RecordBatch,
        column_names: &[String],
        columns: &mut [ParquetColumnBuilder],
    ) -> BuiltinResult<()> {
        let batch_schema = batch.schema();
        for (name, builder) in column_names.iter().zip(columns.iter_mut()) {
            let (idx, _) = batch_schema.column_with_name(name).ok_or_else(|| {
                invalid_variable(format!(
                    "parquetread: decoded batch is missing projected column '{name}'"
                ))
            })?;
            let array = batch.column(idx).as_ref();
            match array.data_type() {
                DataType::Boolean => {
                    let values = array
                        .as_any()
                        .downcast_ref::<BooleanArray>()
                        .ok_or_else(|| invalid_variable("parquetread: invalid boolean column"))?;
                    for row in 0..values.len() {
                        builder.push_bool((!values.is_null(row)).then(|| values.value(row)));
                    }
                }
                DataType::Int8 => push_integer::<Int8Array>(
                    array,
                    builder,
                    |a, i| IntValue::I8(a.value(i)),
                    IntValue::I8(0),
                )?,
                DataType::Int16 => push_integer::<Int16Array>(
                    array,
                    builder,
                    |a, i| IntValue::I16(a.value(i)),
                    IntValue::I16(0),
                )?,
                DataType::Int32 => push_integer::<Int32Array>(
                    array,
                    builder,
                    |a, i| IntValue::I32(a.value(i)),
                    IntValue::I32(0),
                )?,
                DataType::Int64 => push_integer::<Int64Array>(
                    array,
                    builder,
                    |a, i| IntValue::I64(a.value(i)),
                    IntValue::I64(0),
                )?,
                DataType::UInt8 => push_integer::<UInt8Array>(
                    array,
                    builder,
                    |a, i| IntValue::U8(a.value(i)),
                    IntValue::U8(0),
                )?,
                DataType::UInt16 => push_integer::<UInt16Array>(
                    array,
                    builder,
                    |a, i| IntValue::U16(a.value(i)),
                    IntValue::U16(0),
                )?,
                DataType::UInt32 => push_integer::<UInt32Array>(
                    array,
                    builder,
                    |a, i| IntValue::U32(a.value(i)),
                    IntValue::U32(0),
                )?,
                DataType::UInt64 => push_integer::<UInt64Array>(
                    array,
                    builder,
                    |a, i| IntValue::U64(a.value(i)),
                    IntValue::U64(0),
                )?,
                DataType::Float32 => {
                    push_numeric::<Float32Array>(array, builder, |a, i| a.value(i) as f64)?
                }
                DataType::Float64 => {
                    push_numeric::<Float64Array>(array, builder, |a, i| a.value(i))?
                }
                DataType::Utf8 => {
                    let values = array
                        .as_any()
                        .downcast_ref::<ArrowStringArray>()
                        .ok_or_else(|| invalid_variable("parquetread: invalid string column"))?;
                    for row in 0..values.len() {
                        builder.push_text(
                            (!values.is_null(row)).then(|| values.value(row).to_string()),
                        );
                    }
                }
                DataType::LargeUtf8 => {
                    let values = array
                        .as_any()
                        .downcast_ref::<LargeStringArray>()
                        .ok_or_else(|| {
                            invalid_variable("parquetread: invalid large string column")
                        })?;
                    for row in 0..values.len() {
                        builder.push_text(
                            (!values.is_null(row)).then(|| values.value(row).to_string()),
                        );
                    }
                }
                DataType::Date32 => push_temporal::<arrow_array::PrimitiveArray<Date32Type>>(
                    array,
                    builder,
                    |a, i| days_since_unix_to_datenum(a.value(i) as f64),
                )?,
                DataType::Date64 => push_temporal::<arrow_array::PrimitiveArray<Date64Type>>(
                    array,
                    builder,
                    |a, i| millis_since_unix_to_datenum(a.value(i) as f64),
                )?,
                DataType::Time32(TimeUnit::Millisecond) => push_duration::<Time32MillisecondArray>(
                    array,
                    builder,
                    MILLIS_PER_DAY,
                    |a, i| i64::from(a.value(i)),
                )?,
                DataType::Time64(TimeUnit::Microsecond) => push_duration::<Time64MicrosecondArray>(
                    array,
                    builder,
                    MICROS_PER_DAY,
                    |a, i| a.value(i),
                )?,
                DataType::Time64(TimeUnit::Nanosecond) => push_duration::<Time64NanosecondArray>(
                    array,
                    builder,
                    NANOS_PER_DAY,
                    |a, i| a.value(i),
                )?,
                DataType::Timestamp(unit, _) => match unit {
                    TimeUnit::Second => {
                        push_timestamp::<TimestampSecondArray>(array, builder, 1, |a, i| {
                            a.value(i)
                        })?
                    }
                    TimeUnit::Millisecond => push_timestamp::<TimestampMillisecondArray>(
                        array,
                        builder,
                        1_000,
                        |a, i| a.value(i),
                    )?,
                    TimeUnit::Microsecond => push_timestamp::<TimestampMicrosecondArray>(
                        array,
                        builder,
                        1_000_000,
                        |a, i| a.value(i),
                    )?,
                    TimeUnit::Nanosecond => push_timestamp::<TimestampNanosecondArray>(
                        array,
                        builder,
                        1_000_000_000,
                        |a, i| a.value(i),
                    )?,
                },
                DataType::Dictionary(key, _) if parquet_category::supports(array.data_type()) => {
                    let ParquetColumnBuilder::Categorical(builder) = builder else {
                        return Err(invalid_variable(
                            "parquetread: expected categorical dictionary storage",
                        ));
                    };
                    builder.append(array, key)?;
                }
                other => {
                    return Err(invalid_variable(format!(
                        "parquetread: unsupported parquet column type {other:?}"
                    )));
                }
            }
        }
        Ok(())
    }

    fn push_numeric<A>(
        array: &dyn Array,
        builder: &mut ParquetColumnBuilder,
        value_at: impl Fn(&A, usize) -> f64,
    ) -> BuiltinResult<()>
    where
        A: Array + 'static,
    {
        let values = array
            .as_any()
            .downcast_ref::<A>()
            .ok_or_else(|| invalid_variable("parquetread: invalid numeric column"))?;
        for row in 0..values.len() {
            builder.push_number((!values.is_null(row)).then(|| value_at(values, row)));
        }
        Ok(())
    }

    fn push_integer<A>(
        array: &dyn Array,
        builder: &mut ParquetColumnBuilder,
        value_at: impl Fn(&A, usize) -> IntValue,
        missing: IntValue,
    ) -> BuiltinResult<()>
    where
        A: Array + 'static,
    {
        let values = array
            .as_any()
            .downcast_ref::<A>()
            .ok_or_else(|| invalid_variable("parquetread: invalid integer column"))?;
        builder.ensure_integer(&missing);
        for row in 0..values.len() {
            builder.push_integer(
                (!values.is_null(row)).then(|| value_at(values, row)),
                &missing,
            );
        }
        Ok(())
    }

    fn push_temporal<A>(
        array: &dyn Array,
        builder: &mut ParquetColumnBuilder,
        value_at: impl Fn(&A, usize) -> f64,
    ) -> BuiltinResult<()>
    where
        A: Array + 'static,
    {
        let values = array
            .as_any()
            .downcast_ref::<A>()
            .ok_or_else(|| invalid_variable("parquetread: invalid temporal column"))?;
        for row in 0..values.len() {
            builder.push_datetime((!values.is_null(row)).then(|| value_at(values, row)));
        }
        Ok(())
    }

    fn push_duration<A: Array + 'static>(
        array: &dyn Array,
        builder: &mut ParquetColumnBuilder,
        ticks_per_day: i64,
        value_at: impl Fn(&A, usize) -> i64,
    ) -> BuiltinResult<()> {
        let array = array
            .as_any()
            .downcast_ref::<A>()
            .ok_or_else(|| invalid_variable("parquetread: invalid TIME column"))?;
        let ParquetColumnBuilder::Duration { days } = builder else {
            return Err(invalid_variable(
                "parquetread: expected duration storage for TIME",
            ));
        };
        for row in 0..array.len() {
            if array.is_null(row) {
                days.push(f64::NAN);
            } else {
                days.push(
                    time_to_duration_days(value_at(array, row), ticks_per_day).ok_or_else(
                        || invalid_variable("parquetread: TIME value is outside [0, 24 hours)"),
                    )?,
                );
            }
        }
        Ok(())
    }

    fn push_timestamp<A: Array + 'static>(
        array: &dyn Array,
        builder: &mut ParquetColumnBuilder,
        per_second: i64,
        value_at: impl Fn(&A, usize) -> i64,
    ) -> BuiltinResult<()> {
        let array = array
            .as_any()
            .downcast_ref::<A>()
            .ok_or_else(|| invalid_variable("parquetread: invalid TIMESTAMP column"))?;
        for row in 0..array.len() {
            let ticks = (!array.is_null(row)).then(|| value_at(array, row));
            if let ParquetColumnBuilder::ZonedDateTime { instants, .. } = builder {
                let instant = ticks
                    .map(|ticks| {
                        timestamp_to_instant(ticks, per_second).ok_or_else(|| {
                            invalid_variable("parquetread: invalid TIMESTAMP instant")
                        })
                    })
                    .transpose()?;
                instants.push(instant);
            } else {
                builder.push_datetime(
                    ticks.map(|ticks| {
                        seconds_since_unix_to_datenum(ticks as f64 / per_second as f64)
                    }),
                );
            }
        }
        Ok(())
    }
}

#[cfg(not(target_arch = "wasm32"))]
async fn parquet_file_info_impl(path: &Path) -> BuiltinResult<Value> {
    use ::parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    use ::parquet::basic::{Compression, Encoding};

    let bytes = read_file_bytes(path).await?;
    let file_size = bytes.len() as f64;
    let builder =
        ParquetRecordBatchReaderBuilder::try_new(bytes::Bytes::from(bytes)).map_err(|err| {
            table_error_with_source(
                &TABLE_ERROR_UNSUPPORTED_FILE,
                format!(
                    "parquetinfo: unable to open parquet file '{}': {err}",
                    path.display()
                ),
                err,
            )
        })?;
    let metadata = builder.metadata();
    let file_metadata = metadata.file_metadata();
    let schema_descr = file_metadata.schema_descr();
    let row_group_count = metadata.num_row_groups();
    let column_count = schema_descr.num_columns();

    let mut info = runmat_value::UnboundedStructValueBuilder::new();
    info.insert(
        "Filename",
        Value::string(path.to_string_lossy().to_string()),
    );
    info.insert("FileSize", Value::Num(file_size));
    info.insert("NumRows", Value::Num(file_metadata.num_rows() as f64));
    info.insert("NumRowGroups", Value::Num(row_group_count as f64));
    info.insert("NumVariables", Value::Num(column_count as f64));
    info.insert(
        "VariableNames",
        string_array_value(
            (0..column_count)
                .map(|idx| schema_descr.column(idx).name().to_string())
                .collect(),
            "parquetinfo",
        )?,
    );
    info.insert(
        "VariableTypes",
        string_array_value(
            (0..column_count)
                .map(|idx| schema_descr.column(idx).physical_type().to_string())
                .collect(),
            "parquetinfo",
        )?,
    );
    info.insert("Version", Value::Num(file_metadata.version() as f64));
    info.insert(
        "CreatedBy",
        Value::string(file_metadata.created_by().unwrap_or("").to_string()),
    );
    info.insert("RowGroups", parquet_row_group_info(metadata)?);
    info.insert(
        "Compression",
        parquet_column_property(metadata, compression_label)?,
    );
    info.insert(
        "Encoding",
        parquet_column_property(metadata, encoding_label)?,
    );
    return Ok(Value::Struct(info.finish()));

    fn parquet_row_group_info(
        metadata: &::parquet::file::metadata::ParquetMetaData,
    ) -> BuiltinResult<Value> {
        let mut row_groups = runmat_value::UnboundedStructValueBuilder::new();
        for idx in 0..metadata.num_row_groups() {
            let group = metadata.row_group(idx);
            let mut fields = runmat_value::UnboundedStructValueBuilder::new();
            fields.insert("NumRows", Value::Num(group.num_rows() as f64));
            fields.insert("TotalByteSize", Value::Num(group.total_byte_size() as f64));
            fields.insert("NumColumns", Value::Num(group.num_columns() as f64));
            row_groups.insert(
                format!("RowGroup{}", idx + 1),
                Value::Struct(fields.finish()),
            );
        }
        Ok(Value::Struct(row_groups.finish()))
    }

    fn parquet_column_property(
        metadata: &::parquet::file::metadata::ParquetMetaData,
        label: impl Fn(&::parquet::file::metadata::ColumnChunkMetaData) -> String,
    ) -> BuiltinResult<Value> {
        let mut labels = Vec::new();
        if metadata.num_row_groups() == 0 {
            return string_array_value(labels, "parquetinfo");
        }
        let row_group = metadata.row_group(0);
        for idx in 0..row_group.num_columns() {
            labels.push(label(row_group.column(idx)));
        }
        string_array_value(labels, "parquetinfo")
    }

    fn compression_label(column: &::parquet::file::metadata::ColumnChunkMetaData) -> String {
        match column.compression() {
            Compression::UNCOMPRESSED => "UNCOMPRESSED",
            Compression::SNAPPY => "SNAPPY",
            Compression::GZIP(_) => "GZIP",
            Compression::LZO => "LZO",
            Compression::BROTLI(_) => "BROTLI",
            Compression::LZ4 => "LZ4",
            Compression::ZSTD(_) => "ZSTD",
            Compression::LZ4_RAW => "LZ4_RAW",
        }
        .to_string()
    }

    fn encoding_label(column: &::parquet::file::metadata::ColumnChunkMetaData) -> String {
        column
            .encodings()
            .next()
            .unwrap_or(Encoding::PLAIN)
            .to_string()
    }
}

enum ParquetColumnBuilder {
    Number {
        values: Vec<f64>,
    },
    Integer {
        storage: IntegerStorage,
    },
    Logical {
        values: Vec<u8>,
    },
    Text {
        values: Vec<String>,
    },
    #[cfg(not(target_arch = "wasm32"))]
    Categorical(CategoryColumn),
    DateTime {
        values: Vec<f64>,
    },
    #[cfg(not(target_arch = "wasm32"))]
    ZonedDateTime {
        zone: std::sync::Arc<str>,
        instants: Vec<Option<runmat_value::zoned_datetime::PosixInstant>>,
    },
    #[cfg(not(target_arch = "wasm32"))]
    Duration {
        days: Vec<f64>,
    },
}

impl ParquetColumnBuilder {
    #[cfg(not(target_arch = "wasm32"))]
    fn from_arrow(
        field: &arrow_schema::Field,
        adjusted_to_utc: Option<bool>,
    ) -> BuiltinResult<Self> {
        use arrow_schema::DataType;
        let data_type = field.data_type();
        let integer = match data_type {
            DataType::Int8 => Some(IntValue::I8(0)),
            DataType::Int16 => Some(IntValue::I16(0)),
            DataType::Int32 => Some(IntValue::I32(0)),
            DataType::Int64 => Some(IntValue::I64(0)),
            DataType::UInt8 => Some(IntValue::U8(0)),
            DataType::UInt16 => Some(IntValue::U16(0)),
            DataType::UInt32 => Some(IntValue::U32(0)),
            DataType::UInt64 => Some(IntValue::U64(0)),
            _ => None,
        };
        if let Some(prototype) = integer {
            return Ok(Self::Integer {
                storage: empty_integer_storage_for(&prototype),
            });
        }
        Ok(match data_type {
            DataType::Float32 | DataType::Float64 => Self::Number { values: Vec::new() },
            DataType::Boolean => Self::Logical { values: Vec::new() },
            DataType::Utf8 | DataType::LargeUtf8 => Self::Text { values: Vec::new() },
            data_type if parquet_category::supports(data_type) => {
                Self::Categorical(CategoryColumn::new(field)?)
            }
            DataType::Timestamp(_, zone) => {
                let zone = zone.as_ref().filter(|zone| !zone.is_empty());
                match (adjusted_to_utc, zone) {
                    (Some(false), Some(_)) => {
                        return Err(invalid_variable(
                            "parquetread: timezone metadata conflicts with a local TIMESTAMP",
                        ))
                    }
                    (Some(true), None) => Self::ZonedDateTime {
                        zone: "UTC".into(),
                        instants: Vec::new(),
                    },
                    (_, Some(zone)) => Self::ZonedDateTime {
                        zone: zone.clone(),
                        instants: Vec::new(),
                    },
                    (_, None) => Self::DateTime { values: Vec::new() },
                }
            }
            DataType::Date32 | DataType::Date64 => Self::DateTime { values: Vec::new() },
            DataType::Time32(arrow_schema::TimeUnit::Millisecond)
            | DataType::Time64(
                arrow_schema::TimeUnit::Microsecond | arrow_schema::TimeUnit::Nanosecond,
            ) => Self::Duration { days: Vec::new() },
            other => {
                return Err(invalid_variable(format!(
                    "parquetread: unsupported parquet column type {other:?}"
                )))
            }
        })
    }

    fn push_number(&mut self, value: Option<f64>) {
        self.push_cell(value.map(ParquetCell::Number));
    }

    fn push_integer(&mut self, value: Option<IntValue>, missing: &IntValue) {
        let value = value.unwrap_or_else(|| missing.clone());
        match self {
            Self::Integer { storage } => push_integer_value(storage, value),
            _ => unreachable!("parquetread column kind changed within one Arrow array"),
        }
    }

    fn ensure_integer(&mut self, prototype: &IntValue) {
        match self {
            Self::Integer { storage } if storage.numeric_dtype() == prototype.numeric_dtype() => {}
            _ => unreachable!("parquetread column kind changed within one Arrow array"),
        }
    }

    fn push_bool(&mut self, value: Option<bool>) {
        self.push_cell(value.map(ParquetCell::Logical));
    }

    fn push_text(&mut self, value: Option<String>) {
        self.push_cell(value.map(ParquetCell::Text));
    }

    fn push_datetime(&mut self, value: Option<f64>) {
        self.push_cell(value.map(ParquetCell::DateTime));
    }

    fn push_cell(&mut self, cell: Option<ParquetCell>) {
        match self {
            Self::Number { values, .. } => match cell {
                Some(ParquetCell::Number(value)) => values.push(value),
                None => values.push(f64::NAN),
                _ => unreachable!("parquetread column kind changed within one Arrow array"),
            },
            Self::Integer { .. } => {
                unreachable!("parquetread integer columns use push_integer")
            }
            Self::Logical { values, .. } => match cell {
                Some(ParquetCell::Logical(value)) => values.push(u8::from(value)),
                None => values.push(0),
                _ => unreachable!("parquetread column kind changed within one Arrow array"),
            },
            Self::Text { values, .. } => match cell {
                Some(ParquetCell::Text(value)) => values.push(value),
                None => values.push(String::new()),
                _ => unreachable!("parquetread column kind changed within one Arrow array"),
            },
            #[cfg(not(target_arch = "wasm32"))]
            Self::Categorical(..) => {
                unreachable!("parquetread categorical columns use typed dictionary keys")
            }
            Self::DateTime { values, .. } => match cell {
                Some(ParquetCell::DateTime(value)) => values.push(value),
                None => values.push(f64::NAN),
                _ => unreachable!("parquetread column kind changed within one Arrow array"),
            },
            #[cfg(not(target_arch = "wasm32"))]
            Self::ZonedDateTime { .. } => {
                unreachable!("parquetread zoned timestamps use push_timestamp")
            }
            #[cfg(not(target_arch = "wasm32"))]
            Self::Duration { .. } => {
                unreachable!("parquetread duration columns use push_duration")
            }
        }
    }

    async fn into_value(
        self,
        runtime: Option<&crate::context::RuntimeContext>,
    ) -> BuiltinResult<Value> {
        match self {
            Self::Number { values } => Tensor::new(values.clone(), vec![values.len(), 1])
                .map(Value::Tensor)
                .map_err(|err| invalid_variable(format!("parquetread: {err}"))),
            Self::Integer { storage } => {
                let len = storage.len();
                Tensor::new_integer(storage, vec![len, 1])
                    .map(Value::Tensor)
                    .map_err(|err| invalid_variable(format!("parquetread: {err}")))
            }
            Self::Logical { values } => LogicalArray::new(values.clone(), vec![values.len(), 1])
                .map(Value::LogicalArray)
                .map_err(|err| invalid_variable(format!("parquetread: {err}"))),
            Self::Text { values } => StringArray::new(values.clone(), vec![values.len(), 1])
                .map(Value::StringArray)
                .map_err(|err| invalid_variable(format!("parquetread: {err}"))),
            #[cfg(not(target_arch = "wasm32"))]
            Self::Categorical(column) => column.finish(runtime),
            Self::DateTime { values } => {
                let tensor = Tensor::new(values.clone(), vec![values.len(), 1])
                    .map_err(|err| invalid_variable(format!("parquetread: {err}")))?;
                crate::builtins::datetime::datetime_object_from_serial_tensor(
                    runtime,
                    tensor,
                    "yyyy-MM-dd HH:mm:ss",
                )
            }
            #[cfg(not(target_arch = "wasm32"))]
            Self::ZonedDateTime { zone, instants } => {
                crate::builtins::datetime::datetime_object_from_zoned_instants(
                    runtime, &zone, &instants,
                )
                .await
            }
            #[cfg(not(target_arch = "wasm32"))]
            Self::Duration { days } => {
                let len = days.len();
                let tensor = Tensor::new(days, vec![len, 1])
                    .map_err(|err| invalid_variable(format!("parquetread: {err}")))?;
                crate::builtins::duration::duration_object_from_days_tensor(
                    runtime,
                    tensor,
                    crate::builtins::duration::DEFAULT_DURATION_FORMAT,
                )
            }
        }
    }
}

enum ParquetCell {
    Number(f64),
    Logical(bool),
    Text(String),
    DateTime(f64),
}

fn push_integer_value(storage: &mut IntegerStorage, value: IntValue) {
    match (storage, value) {
        (IntegerStorage::I8(values), IntValue::I8(value)) => values.push(value),
        (IntegerStorage::I16(values), IntValue::I16(value)) => values.push(value),
        (IntegerStorage::I32(values), IntValue::I32(value)) => values.push(value),
        (IntegerStorage::I64(values), IntValue::I64(value)) => values.push(value),
        (IntegerStorage::U8(values), IntValue::U8(value)) => values.push(value),
        (IntegerStorage::U16(values), IntValue::U16(value)) => values.push(value),
        (IntegerStorage::U32(values), IntValue::U32(value)) => values.push(value),
        (IntegerStorage::U64(values), IntValue::U64(value)) => values.push(value),
        _ => unreachable!("parquetread integer column changed storage class"),
    }
}

fn empty_integer_storage_for(value: &IntValue) -> IntegerStorage {
    match value {
        IntValue::I8(_) => IntegerStorage::I8(Vec::new()),
        IntValue::I16(_) => IntegerStorage::I16(Vec::new()),
        IntValue::I32(_) => IntegerStorage::I32(Vec::new()),
        IntValue::I64(_) => IntegerStorage::I64(Vec::new()),
        IntValue::U8(_) => IntegerStorage::U8(Vec::new()),
        IntValue::U16(_) => IntegerStorage::U16(Vec::new()),
        IntValue::U32(_) => IntegerStorage::U32(Vec::new()),
        IntValue::U64(_) => IntegerStorage::U64(Vec::new()),
    }
}

fn selected_columns<'a>(
    names: impl Iterator<Item = &'a String>,
    options: &ParquetReadOptions,
) -> BuiltinResult<(Vec<usize>, Vec<String>)> {
    let all_names = names.cloned().collect::<Vec<_>>();
    let Some(selected) = &options.selected_variable_names else {
        return Ok(((0..all_names.len()).collect(), all_names));
    };
    let requested = selected.iter().cloned().collect::<HashSet<_>>();
    for name in selected {
        if !all_names.iter().any(|candidate| candidate == name) {
            return Err(invalid_argument(format!(
                "parquetread: SelectedVariableNames contains unknown variable '{name}'"
            )));
        }
    }
    let projection_indices = all_names
        .iter()
        .enumerate()
        .filter_map(|(idx, name)| requested.contains(name).then_some(idx))
        .collect();
    Ok((projection_indices, selected.clone()))
}

fn selected_row_groups(
    available: usize,
    options: &ParquetReadOptions,
) -> BuiltinResult<Vec<usize>> {
    let Some(row_groups) = &options.row_groups else {
        return Ok((0..available).collect());
    };
    for index in row_groups {
        if *index >= available {
            return Err(invalid_argument(format!(
                "parquetread: RowGroups index {} exceeds number of row groups {}",
                index + 1,
                available
            )));
        }
    }
    Ok(row_groups.clone())
}

fn one_based_indices(value: &Value, context: &str) -> BuiltinResult<Vec<usize>> {
    match value {
        Value::Int(integer) => integer
            .try_to_usize()
            .and_then(|index| index.checked_sub(1))
            .map(|idx| vec![idx])
            .ok_or_else(|| {
                invalid_argument(format!(
                    "parquetread: {context} entries must be positive integers"
                ))
            }),
        Value::Num(number) => one_based_index_from_number(*number, context).map(|idx| vec![idx]),
        Value::Tensor(tensor) => {
            let len = crate::builtins::common::tensor::tensor_element_len(tensor);
            let mut out = Vec::with_capacity(len);
            for idx in 0..len {
                let value = tensor.numeric_value_at(idx).ok_or_else(|| {
                    invalid_argument(format!(
                        "parquetread: {context} entries must be positive integers"
                    ))
                })?;
                match value {
                    NumericScalar::F64(value) => {
                        out.push(one_based_index_from_number(value, context)?)
                    }
                    NumericScalar::F32(value) => {
                        out.push(one_based_index_from_number(f64::from(value), context)?)
                    }
                    value => {
                        let Some(parsed) = value
                            .into_int_value()
                            .and_then(|value| value.try_to_usize())
                        .and_then(|index| index.checked_sub(1))
                        else {
                            return Err(invalid_argument(format!(
                                "parquetread: {context} entries must be positive integers"
                            )));
                        };
                        out.push(parsed);
                    }
                }
            }
            Ok(out)
        }
        other => Err(invalid_argument(format!(
            "parquetread: {context} must be a positive integer scalar or numeric vector, got {other:?}"
        ))),
    }
}

fn one_based_index_from_number(value: f64, context: &str) -> BuiltinResult<usize> {
    if !value.is_finite() || value.fract() != 0.0 || value < 1.0 {
        return Err(invalid_argument(format!(
            "parquetread: {context} entries must be positive integers"
        )));
    }
    if value > usize::MAX as f64 || (usize::BITS == 64 && value == usize::MAX as f64) {
        return Err(invalid_argument(format!(
            "parquetread: {context} entries exceed platform limits"
        )));
    }
    Ok(value as usize - 1)
}

fn days_since_unix_to_datenum(days: f64) -> f64 {
    719_529.0 + days
}

fn millis_since_unix_to_datenum(millis: f64) -> f64 {
    seconds_since_unix_to_datenum(millis / 1_000.0)
}

fn seconds_since_unix_to_datenum(seconds: f64) -> f64 {
    719_529.0 + seconds / 86_400.0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn integer_storages(values: &[u64]) -> Vec<IntegerStorage> {
        vec![
            IntegerStorage::I8(values.iter().map(|&value| value as i8).collect()),
            IntegerStorage::I16(values.iter().map(|&value| value as i16).collect()),
            IntegerStorage::I32(values.iter().map(|&value| value as i32).collect()),
            IntegerStorage::I64(values.iter().map(|&value| value as i64).collect()),
            IntegerStorage::U8(values.iter().map(|&value| value as u8).collect()),
            IntegerStorage::U16(values.iter().map(|&value| value as u16).collect()),
            IntegerStorage::U32(values.iter().map(|&value| value as u32).collect()),
            IntegerStorage::U64(values.to_vec()),
        ]
    }

    #[test]
    fn parquet_one_based_indices_read_typed_integer_storage_exactly() {
        let exact = (1_u64 << 53) + 1;
        let row_groups =
            Tensor::new_integer(IntegerStorage::U64(vec![exact]), vec![1, 1]).expect("groups");

        let parsed = one_based_indices(&Value::Tensor(row_groups), "RowGroups");
        if usize::BITS == 64 {
            assert_eq!(parsed.unwrap(), vec![exact as usize - 1]);
        } else {
            assert!(parsed.is_err());
        }

        let invalid =
            Tensor::new_integer(IntegerStorage::I16(vec![0]), vec![1, 1]).expect("groups");
        assert!(one_based_indices(&Value::Tensor(invalid), "RowGroups").is_err());
    }

    #[test]
    fn parquet_index_parser_ignores_poisoned_mirrors_for_every_integer_class() {
        for storage in integer_storages(&[1, 2]) {
            let indices = Tensor::new_integer(storage, vec![1, 2]).unwrap();
            assert_eq!(
                one_based_indices(&Value::Tensor(indices), "RowGroups").unwrap(),
                vec![0, 1]
            );
        }
    }

    #[test]
    fn parquet_one_based_indices_reject_unrepresentable_double_bounds() {
        let boundary = one_based_indices(&Value::Num(usize::MAX as f64), "RowGroups");
        if usize::BITS == 64 {
            assert!(boundary.is_err());
        } else {
            assert_eq!(boundary.unwrap(), vec![usize::MAX - 1]);
        }
        assert!(one_based_indices(&Value::Num((usize::MAX as f64) + 1.0), "RowGroups").is_err());

        let vector = Tensor::new(vec![1.0, usize::MAX as f64], vec![1, 2]).expect("groups");
        let parsed = one_based_indices(&Value::Tensor(vector), "RowGroups");
        if usize::BITS == 64 {
            assert!(parsed.is_err());
        } else {
            assert_eq!(parsed.unwrap(), vec![0, usize::MAX - 1]);
        }
    }
}
