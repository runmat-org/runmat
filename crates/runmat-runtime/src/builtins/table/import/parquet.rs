use super::*;
use runmat_value::{IntValue, IntegerStorage, NumericScalar, StringElement};

mod controls;
mod datastore;
#[cfg(not(target_arch = "wasm32"))]
mod filter;
#[cfg(not(target_arch = "wasm32"))]
pub(in crate::builtins::table) use datastore::partition_method;
pub(in crate::builtins::table) use datastore::DatastoreProjectionOptions;
#[cfg(not(target_arch = "wasm32"))]
mod datastore_binding;
#[cfg(not(target_arch = "wasm32"))]
pub(in crate::builtins::table) use datastore_binding::ParquetDatastoreBinding;
#[cfg(not(target_arch = "wasm32"))]
mod naming;
#[cfg(not(target_arch = "wasm32"))]
mod nested;
#[cfg(not(target_arch = "wasm32"))]
pub(in crate::builtins::table) use nested::plain_nested_parquet_field;
#[cfg(not(target_arch = "wasm32"))]
mod projection;
#[cfg(not(target_arch = "wasm32"))]
mod selected;
#[cfg(all(test, not(target_arch = "wasm32")))]
pub(in crate::builtins::table) use selected::read_admitted_range;
#[cfg(not(target_arch = "wasm32"))]
pub(in crate::builtins::table) use selected::{
    ParquetParallelFile, PinnedParquetBatches, PreparedParquetInput, ReadSelection, ReadUnit,
};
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

pub(in crate::builtins::table) async fn parquet_file_info(
    runtime: Option<&crate::context::RuntimeContext>,
    path: &Path,
) -> BuiltinResult<Value> {
    parquet_file_info_impl(runtime, path).await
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
async fn parquet_file_info_impl(
    _runtime: Option<&crate::context::RuntimeContext>,
    _path: &Path,
) -> BuiltinResult<Value> {
    Err(table_error(
        &TABLE_ERROR_UNSUPPORTED_FILE,
        "parquetinfo: Parquet metadata inspection is available in native host runtimes",
    ))
}

#[cfg(not(target_arch = "wasm32"))]
struct ParquetWorkspace<'a> {
    selected: Option<(
        &'a crate::context::RuntimeContext,
        crate::context::host_allocation::CapturedHostAllocation,
    )>,
    caller: &'static str,
}

#[cfg(not(target_arch = "wasm32"))]
impl<'a> ParquetWorkspace<'a> {
    fn capture(
        runtime: Option<&'a crate::context::RuntimeContext>,
        caller: &'static str,
    ) -> BuiltinResult<Self> {
        use crate::context::host_allocation::{
            require_unbounded_workspace, CapturedHostAllocation, HostAllocationError,
        };

        // Every Arrow input creates ordinary storage, including an empty
        // footer or a plain numeric table. Refuse before any file ingress.
        require_unbounded_workspace(
            runtime,
            caller,
            "decoding requires an unrestricted Arrow workspace",
        )?;
        let selected = if let Some(runtime) = runtime {
            let allocation = CapturedHostAllocation::capture(runtime)
                .map_err(|source| Self::error(runtime, caller, source))?;
            if allocation.is_managed() {
                return Err(Self::error(
                    runtime,
                    caller,
                    HostAllocationError::StaleAuthority,
                ));
            }
            Some((runtime, allocation))
        } else {
            None
        };
        let workspace = Self { selected, caller };
        workspace.check()?;
        Ok(workspace)
    }

    fn check(&self) -> BuiltinResult<()> {
        if let Some((runtime, allocation)) = &self.selected {
            allocation
                .check(runtime)
                .map_err(|source| Self::error(runtime, self.caller, source))?;
        }
        Ok(())
    }

    fn error(
        runtime: &crate::context::RuntimeContext,
        caller: &'static str,
        source: crate::context::host_allocation::HostAllocationError,
    ) -> crate::RuntimeError {
        crate::context::host_allocation::host_allocation_runtime_error(
            Some(runtime),
            &format!("RunMat:{caller}:HostAllocation"),
            format!("{caller}: the selected Arrow workspace changed"),
            source,
        )
    }
}

#[cfg(not(target_arch = "wasm32"))]
async fn read_parquet_table_impl(
    runtime: Option<&crate::context::RuntimeContext>,
    path: &Path,
    options: &ParquetReadOptions,
) -> BuiltinResult<Value> {
    use ::parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

    let workspace = ParquetWorkspace::capture(runtime, "parquetread")?;
    let check_authority = || workspace.check();
    let bytes = bytes::Bytes::from(read_file_bytes_checked(path, &check_authority).await?);
    check_authority()?;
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
    let projection =
        projection::TableProjection::new(builder.schema(), builder.parquet_schema(), options)?;
    let row_groups = selected_row_groups(builder.metadata().num_row_groups(), options)?;
    let mut columns = projection.columns()?;
    let zoned = projection.supports_zoned(&columns);
    let mut batch_reader = builder
        .with_projection(projection.mask())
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
        let batch = projection
            .retain_matching(runtime, &batch, &check_authority)
            .await?;
        height = height
            .checked_add(batch.num_rows())
            .ok_or_else(|| invalid_variable("parquetread: row count exceeds platform limits"))?;
        check_authority()?;
        projection.append(&batch, &mut columns)?;
    }

    let output = projection
        .finish(runtime, options, columns, height, zoned, &check_authority)
        .await?;
    check_authority()?;
    Ok(output)
}

#[cfg(not(target_arch = "wasm32"))]
async fn parquet_file_info_impl(
    runtime: Option<&crate::context::RuntimeContext>,
    path: &Path,
) -> BuiltinResult<Value> {
    use ::parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    use ::parquet::basic::{Compression, Encoding};

    let workspace = ParquetWorkspace::capture(runtime, "parquetinfo")?;
    let bytes = read_file_bytes_checked(path, &|| workspace.check()).await?;
    workspace.check()?;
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
    let output = Value::Struct(info.finish());
    workspace.check()?;
    return Ok(output);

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
    #[cfg(not(target_arch = "wasm32"))]
    Single(Vec<f32>),
    Integer {
        storage: IntegerStorage,
    },
    Logical {
        values: Vec<u8>,
    },
    Text {
        values: Vec<StringElement>,
    },
    #[cfg(not(target_arch = "wasm32"))]
    StringLists(Vec<Value>),
    #[cfg(not(target_arch = "wasm32"))]
    NestedTable(nested::StructColumn),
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
            DataType::Float32 => Self::Single(Vec::new()),
            DataType::Float64 => Self::Number { values: Vec::new() },
            DataType::Boolean => Self::Logical { values: Vec::new() },
            DataType::Utf8 | DataType::LargeUtf8 => Self::Text { values: Vec::new() },
            DataType::List(item) | DataType::LargeList(item)
                if matches!(item.data_type(), DataType::Utf8 | DataType::LargeUtf8) =>
            {
                Self::StringLists(Vec::new())
            }
            DataType::Struct(fields) => Self::NestedTable(nested::StructColumn::new(fields)?),
            data_type if parquet_category::supports(data_type) => {
                Self::Categorical(CategoryColumn::new(field)?)
            }
            DataType::Timestamp(_, zone) => match timestamp_zone(zone.as_ref(), adjusted_to_utc)? {
                Some(zone) => Self::ZonedDateTime {
                    zone,
                    instants: Vec::new(),
                },
                None => Self::DateTime { values: Vec::new() },
            },
            DataType::Date32 | DataType::Date64 => Self::DateTime { values: Vec::new() },
            DataType::Time32(arrow_schema::TimeUnit::Millisecond)
            | DataType::Time64(
                arrow_schema::TimeUnit::Microsecond | arrow_schema::TimeUnit::Nanosecond,
            ) => Self::Duration { days: Vec::new() },
            other => {
                return Err(invalid_variable(format!(
                    "parquetread: unsupported parquet column type {__vt_other}",
                    __vt_other = crate::value_text!(other)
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
            #[cfg(not(target_arch = "wasm32"))]
            Self::Single(_) => unreachable!("parquetread single columns use typed Arrow values"),
            Self::Integer { .. } => {
                unreachable!("parquetread integer columns use push_integer")
            }
            Self::Logical { values, .. } => match cell {
                Some(ParquetCell::Logical(value)) => values.push(u8::from(value)),
                None => values.push(0),
                _ => unreachable!("parquetread column kind changed within one Arrow array"),
            },
            Self::Text { values, .. } => match cell {
                Some(ParquetCell::Text(value)) => values.push(StringElement::text(value)),
                None => values.push(StringElement::Missing),
                _ => unreachable!("parquetread column kind changed within one Arrow array"),
            },
            #[cfg(not(target_arch = "wasm32"))]
            Self::StringLists(_) | Self::NestedTable(_) => {
                unreachable!("parquetread nested columns do not accept scalar cells")
            }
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
        _naming_rule: runmat_builtins::ParquetVariableNamingRule,
    ) -> BuiltinResult<Value> {
        match self {
            Self::Number { values } => Tensor::new(values.clone(), vec![values.len(), 1])
                .map(Value::Tensor)
                .map_err(|err| invalid_variable(format!("parquetread: {err}"))),
            #[cfg(not(target_arch = "wasm32"))]
            Self::Single(values) => {
                let rows = values.len();
                Tensor::from_f32(values, vec![rows, 1])
                    .map(Value::Tensor)
                    .map_err(|err| invalid_variable(format!("parquetread: {err}")))
            }
            Self::Integer { storage } => {
                let len = storage.len();
                Tensor::new_integer(storage, vec![len, 1])
                    .map(Value::Tensor)
                    .map_err(|err| invalid_variable(format!("parquetread: {err}")))
            }
            Self::Logical { values } => LogicalArray::new(values.clone(), vec![values.len(), 1])
                .map(Value::LogicalArray)
                .map_err(|err| invalid_variable(format!("parquetread: {err}"))),
            Self::Text { values } => {
                let len = values.len();
                StringArray::from_elements_unbounded(values, vec![len, 1])
                    .map(Value::StringArray)
                    .map_err(|err| invalid_variable(format!("parquetread: {err}")))
            }
            #[cfg(not(target_arch = "wasm32"))]
            Self::StringLists(values) => {
                let len = values.len();
                CellArray::new(values, len, 1)
                    .map(Value::Cell)
                    .map_err(invalid_variable)
            }
            #[cfg(not(target_arch = "wasm32"))]
            Self::NestedTable(table) => table.finish(runtime, _naming_rule).await,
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

#[cfg(not(target_arch = "wasm32"))]
fn timestamp_zone(
    zone: Option<&std::sync::Arc<str>>,
    adjusted_to_utc: Option<bool>,
) -> BuiltinResult<Option<std::sync::Arc<str>>> {
    let zone = zone.filter(|name| !name.is_empty());
    match (adjusted_to_utc, zone) {
        (Some(false), Some(_)) => Err(invalid_variable(
            "parquetread: timezone metadata conflicts with a local TIMESTAMP",
        )),
        (Some(true), None) => Ok(Some("UTC".into())),
        (_, zone) => Ok(zone.cloned()),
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
    // The physical mask can read columns in file order, but the retained
    // field types and output names must follow the same requested order.
    let projection_indices = selected
        .iter()
        .map(|name| {
            all_names
                .iter()
                .position(|candidate| candidate == name)
                .ok_or_else(|| {
                    invalid_argument(format!(
                        "parquetread: SelectedVariableNames contains unknown variable '{name}'"
                    ))
                })
        })
        .collect::<BuiltinResult<Vec<_>>>()?;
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
            "parquetread: {context} must be a positive integer scalar or numeric vector, got {__vt_other}", __vt_other = crate::value_text!(other)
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
