use super::controls::{Encoding, Options, RowGroups};
use super::{invalid, scalar_text, BuiltinResult, StructValue, Value, NAME};
use crate::builtins::table::import::parquet_category;
use crate::builtins::table::import::parquet_temporal::{
    duration_days_to_micros, instant_to_micros,
};
use crate::builtins::table::import::{ParquetWriteAxis, PARQUET_AXIS_METADATA};
use arrow_array::{
    builder::{LargeListBuilder, LargeStringBuilder},
    ArrayRef, BooleanArray, Float32Array, Float64Array, Int16Array, Int32Array, Int64Array,
    Int8Array, LargeStringArray, RecordBatch, StructArray, Time64MicrosecondArray,
    TimestampMicrosecondArray, UInt16Array, UInt32Array, UInt64Array, UInt8Array,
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
) -> BuiltinResult<Vec<u8>> {
    if original_names.is_empty() && axis.is_none() {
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
            if let Value::Object(object) = value {
                if object.is_class(runmat_types::standard::CATEGORICAL) {
                    let categories =
                        parquet_category::encode(object, height).map_err(column_error)?;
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
            let array = column(value, height, legacy).map_err(column_error)?;
            Ok((
                Field::new(name, array.data_type().clone(), array.is_nullable()),
                array,
            ))
        })
        .collect::<BuiltinResult<Vec<_>>>()?;
    let axis_count = usize::from(axis.is_some());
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

fn column(value: &Value, height: usize, legacy: bool) -> BuiltinResult<ArrayRef> {
    column_inner(value, height, legacy, true)
}

fn column_inner(
    value: &Value,
    height: usize,
    legacy: bool,
    allow_nested: bool,
) -> BuiltinResult<ArrayRef> {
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
                if !allow_nested {
                    return Err(invalid("nested table children must be flat columns"));
                }
                return string_list_column(value.data());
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
        Value::Object(object) if allow_nested && object.is_class(runmat_types::standard::TABLE) => {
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

fn string_list_column(cells: &[Value]) -> BuiltinResult<ArrayRef> {
    let mut lists = LargeListBuilder::new(LargeStringBuilder::new());
    for item in cells {
        match item {
            Value::String(value) => lists.values().append_option(value.as_str()),
            Value::StringArray(values) if column_shape(values.shape(), values.data().len()) => {
                for value in values.data() {
                    lists.values().append_option(value.as_str());
                }
            }
            _ => {
                return Err(invalid(
                    "LIST cells must contain string scalars or string column vectors",
                ))
            }
        }
        // An empty typed vector still produces a present list of length zero.
        lists.append(true);
    }
    Ok(Arc::new(lists.finish()))
}

fn nested_table_column(
    object: &ObjectInstance,
    height: usize,
    legacy: bool,
) -> BuiltinResult<ArrayRef> {
    use crate::builtins::table::{
        selected_row_names, table_height, table_variable_names_from_object, table_variables_ref,
    };
    if object.selected_class().is_some()
        || object.has_native_payload()
        || table_height(object)? != height
        || selected_row_names(object, &[])?.is_some()
    {
        return Err(invalid(
            "nested tables must have the same height and no row names",
        ));
    }
    let names = table_variable_names_from_object(object)?;
    let variables =
        table_variables_ref(object)?.ok_or_else(|| invalid("missing nested variable storage"))?;
    if names.is_empty() {
        return Err(invalid(
            "a nested Parquet table needs at least one variable",
        ));
    }
    let mut fields = Vec::with_capacity(names.len());
    let mut columns = Vec::with_capacity(names.len());
    for name in names {
        let value = variables
            .fields
            .get(&name)
            .ok_or_else(|| invalid("missing nested table variable"))?;
        let array = column_inner(value, height, legacy, false)?;
        if !crate::builtins::table::import::plain_nested_parquet_field(array.data_type()) {
            return Err(invalid(
                "nested tables require supported flat string, double, integer, or logical columns",
            ));
        }
        fields.push(Field::new(
            name,
            array.data_type().clone(),
            array.is_nullable(),
        ));
        columns.push(array);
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
mod tests {
    use super::*;
    use crate::builtins::datetime::{
        datetime_object_from_serial_tensor, datetime_object_from_zoned_instants,
    };
    use crate::builtins::duration::{
        duration_host_component, duration_object_from_days_tensor, is_duration_object,
    };
    use crate::builtins::table::import::{
        parquet_temporal::MICROS_PER_DAY, read_parquet_table, ParquetReadOptions,
    };
    use crate::call::BuiltinArguments;
    use crate::execution::RootedValues;
    use arrow_array::Array;
    use arrow_schema::{DataType, TimeUnit};
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    use parquet::basic::{LogicalType, TimeUnit as ParquetTimeUnit};
    use runmat_value::{zoned_datetime::PosixInstant, NumericStorage, StringElement, Tensor};

    #[test]
    fn parquetwrite_emits_exact_columns_and_row_groups() {
        // Real files written and read back: keep a mock provider installed by
        // another test off this thread.
        let _files = crate::builtins::common::test_support::filesystem::native_files();
        let exact = vec![u64::MAX, 1 << 55, 7];
        let data =
            Tensor::from_numeric_storage(NumericStorage::U64(exact.clone()), vec![3, 1]).unwrap();
        let day = MICROS_PER_DAY as f64;
        let days = vec![11.0 / day, f64::NAN, 6_543_210.75 / day];
        let elapsed = duration_object_from_days_tensor(
            None,
            Tensor::new(days, vec![3, 1]).unwrap(),
            "hh:mm:ss",
        )
        .unwrap();
        let civil_days = [719_528.5, f64::NAN, 719_529.75];
        let civil = datetime_object_from_serial_tensor(
            None,
            Tensor::new(civil_days.to_vec(), vec![3, 1]).unwrap(),
            "yyyy-MM-dd",
        )
        .unwrap();
        let zone = "America/New_York";
        let instants = [
            PosixInstant::new(-1, 999_999_999),
            None,
            PosixInstant::new(1_730_611_800, 123_456_789),
        ];
        let zoned =
            futures::executor::block_on(datetime_object_from_zoned_instants(None, zone, &instants))
                .unwrap();
        let category_arguments: BuiltinArguments = RootedValues::new(vec![
            Value::StringArray(
                runmat_value::StringArray::from_elements_unbounded(
                    vec![
                        StringElement::text("late"),
                        StringElement::Missing,
                        StringElement::text("early"),
                    ],
                    vec![3, 1],
                )
                .unwrap(),
            ),
            Value::StringArray(
                runmat_value::StringArray::new(
                    ["early", "unused", "late"].map(str::to_owned).to_vec(),
                    vec![1, 3],
                )
                .unwrap(),
            ),
            Value::string("Ordinal"),
            Value::Bool(true),
        ])
        .unwrap()
        .into();
        let category =
            crate::builtins::table::categorical_from_args(category_arguments.view()).unwrap();
        let vars = StructValue::from_fields_unbounded([
            ("original".into(), Value::Tensor(data)),
            ("elapsed".into(), elapsed),
            ("civil".into(), civil),
            ("zoned".into(), zoned),
            ("category".into(), category),
        ]);
        let args: BuiltinArguments = RootedValues::new(vec![
            Value::string("VariableNames"),
            Value::StringArray(
                runmat_value::StringArray::new(
                    ["μ count", "elapsed", "civil", "zoned", "category"]
                        .map(str::to_owned)
                        .to_vec(),
                    vec![1, 5],
                )
                .unwrap(),
            ),
            Value::string("VariableCompression"),
            Value::string("gzip"),
            Value::string("VariableEncoding"),
            Value::string("plain"),
            Value::string("RowGroupHeights"),
            Value::Tensor(Tensor::new(vec![1.0, 2.0], vec![1, 2]).unwrap()),
            Value::string("Version"),
            Value::string("2.0"),
        ])
        .unwrap()
        .into();
        let names = ["original", "elapsed", "civil", "zoned", "category"]
            .map(str::to_owned)
            .to_vec();
        let opts = Options::parse(args.view(), names.clone(), 3).unwrap();
        let encoded = encode(3, &names, &vars, opts, None).unwrap();
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("time.parquet");
        std::fs::write(&path, &encoded).unwrap();
        let reader = ParquetRecordBatchReaderBuilder::try_new(bytes::Bytes::from(encoded)).unwrap();
        assert_eq!(reader.schema().field(0).name(), "μ count");
        assert_eq!(reader.schema().field(0).data_type(), &DataType::UInt64);
        assert_eq!(
            reader.schema().field(1).data_type(),
            &DataType::Time64(TimeUnit::Microsecond)
        );
        assert_eq!(
            reader.parquet_schema().column(1).logical_type_ref(),
            Some(&LogicalType::time(false, ParquetTimeUnit::MICROS)),
        );
        for (column, tz) in [(2, None), (3, Some(zone))] {
            assert_eq!(
                reader.schema().field(column).data_type(),
                &DataType::Timestamp(TimeUnit::Microsecond, tz.map(Arc::from)),
            );
            assert_eq!(
                reader.parquet_schema().column(column).logical_type_ref(),
                Some(&LogicalType::timestamp(
                    tz.is_some(),
                    ParquetTimeUnit::MICROS
                )),
            );
        }
        assert_eq!(
            reader.parquet_schema().column(4).logical_type_ref(),
            Some(&LogicalType::String),
        );
        let category_field = reader.schema().field(4);
        assert_eq!(
            category_field.data_type(),
            &DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
        );
        assert_eq!(category_field.dict_is_ordered(), Some(true));
        let groups = reader.metadata().row_groups();
        assert_eq!(
            groups
                .iter()
                .map(|group| group.num_rows())
                .collect::<Vec<_>>(),
            [1, 2]
        );
        assert!(groups
            .iter()
            .all(|group| group.column(0).compression() == Compression::GZIP(Default::default())));
        let mut actual = Vec::new();
        let mut times = Vec::new();
        let mut civil_ticks = Vec::new();
        let mut utc_ticks = Vec::new();
        for batch in reader.build().unwrap() {
            let batch = batch.unwrap();
            actual.extend_from_slice(
                batch
                    .column(0)
                    .as_any()
                    .downcast_ref::<UInt64Array>()
                    .unwrap()
                    .values(),
            );
            let column = batch
                .column(1)
                .as_any()
                .downcast_ref::<Time64MicrosecondArray>()
                .unwrap();
            times.extend(
                (0..column.len())
                    .map(|index| (!column.is_null(index)).then(|| column.value(index))),
            );
            for (column, ticks) in [(2, &mut civil_ticks), (3, &mut utc_ticks)] {
                let values = batch
                    .column(column)
                    .as_any()
                    .downcast_ref::<TimestampMicrosecondArray>()
                    .unwrap();
                ticks.extend(
                    (0..values.len())
                        .map(|index| (!values.is_null(index)).then(|| values.value(index))),
                );
            }
        }
        assert_eq!(actual, exact);
        assert_eq!(times, [Some(11), None, Some(6_543_210)]);
        assert_eq!(
            civil_ticks,
            [Some(-43_200_000_000), None, Some(64_800_000_000)]
        );
        assert_eq!(utc_ticks, [Some(-1), None, Some(1_730_611_800_123_456)]);

        let imported = futures::executor::block_on(read_parquet_table(
            None,
            &path,
            &ParquetReadOptions::default(),
        ))
        .unwrap();
        let Value::Object(imported) = imported else {
            panic!("expected a table");
        };
        let values = crate::builtins::table::table_variables_ref(&imported)
            .unwrap()
            .unwrap();
        let duration = &values.fields["elapsed"];
        assert!(is_duration_object(duration));
        let Value::Tensor(days) = duration_host_component(duration).unwrap() else {
            panic!("expected canonical duration days");
        };
        assert_eq!(days.shape(), &[3, 1]);
        let days = days.as_f64_slice().unwrap();
        assert_eq!(days[0], 11.0 / day);
        assert!(days[1].is_nan());
        assert_eq!(days[2], 6_543_210.0 / day);
        let Value::Object(civil) = &values.fields["civil"] else {
            panic!("expected civil datetime");
        };
        assert!(ZonedArray::from_object(civil).unwrap().is_none());
        let Some(Value::Tensor(serials)) = civil_serial(civil).unwrap() else {
            panic!("expected serial datetime storage");
        };
        let serials = serials.as_f64_slice().unwrap();
        assert_eq!(serials[0], civil_days[0]);
        assert!(serials[1].is_nan());
        assert_eq!(serials[2], civil_days[2]);
        let Value::Object(zoned) = &values.fields["zoned"] else {
            panic!("expected zoned datetime");
        };
        let instants = ZonedArray::from_object(zoned).unwrap().unwrap();
        assert_eq!(instants.zone(), zone);
        assert_eq!(instants.shape(), &[3, 1]);
        assert_eq!(instants.at(0).unwrap(), PosixInstant::new(-1, 999_999_000));
        assert_eq!(instants.at(1).unwrap(), None);
        assert_eq!(
            instants.at(2).unwrap(),
            PosixInstant::new(1_730_611_800, 123_456_000)
        );
        let Value::Object(category) = &values.fields["category"] else {
            panic!("expected typed categorical");
        };
        assert!(category.is_class(runmat_types::standard::CATEGORICAL));
        let view = crate::builtins::table::categorical_label_view(category).unwrap();
        assert!(view.is_ordinal());
        assert_eq!(view.shape(), &[3, 1]);
        assert_eq!(category.property("Protected"), Some(&Value::Bool(true)));
        assert_eq!(
            crate::builtins::table::categorical_categories(category).unwrap(),
            ["early", "unused", "late"],
        );
        assert_eq!(
            [0, 1, 2].map(|row| view.observation_label_at(row).unwrap()),
            [Some("late"), None, Some("early")],
        );
        for invalid_days in [-1.0 / day, 1.0, f64::INFINITY] {
            let duration = duration_object_from_days_tensor(
                None,
                Tensor::new(vec![invalid_days], vec![1, 1]).unwrap(),
                "hh:mm:ss",
            )
            .unwrap();
            assert!(matches!(
                column(&duration, 1, false),
                Err(error) if error.identifier() == Some("RunMat:parquetwrite:InvalidArgument")
            ));
        }
        check_text_and_nested_round_trip(directory.path());
        check_timetable_forms(directory.path(), &path);
    }

    fn check_text_and_nested_round_trip(directory: &std::path::Path) {
        use crate::builtins::table::{
            object::table_from_retained_columns_with_class_and_height, table_height,
            table_variable_names_from_object, table_variables_ref, TABLE_CLASS,
        };
        use runmat_value::{CellArray, CharArray};

        let strings = Value::StringArray(
            runmat_value::StringArray::from_elements_unbounded(
                vec![
                    StringElement::text("é"),
                    StringElement::text(""),
                    StringElement::Missing,
                ],
                vec![3, 1],
            )
            .unwrap(),
        );
        let characters = Value::CharArray(
            CharArray::from_unicode_scalars(vec!['α', ' ', 'B', 'B', ' ', ' '], 3, 2).unwrap(),
        );
        let cellstr = Value::Cell(
            CellArray::new(
                ["𐍈", " ", ""]
                    .into_iter()
                    .map(CharArray::new_row)
                    .map(Value::CharArray)
                    .collect(),
                3,
                1,
            )
            .unwrap(),
        );
        let score = Value::Tensor(Tensor::new(vec![1.0, f64::NAN, 3.0], vec![3, 1]).unwrap());
        let people = table_from_retained_columns_with_class_and_height(
            None,
            TABLE_CLASS,
            vec!["FirstName".into(), "LastName".into(), "Score".into()],
            [&strings, &characters, &score].into_iter(),
            None,
            Some(3),
        )
        .unwrap();
        let vector = |items: Vec<StringElement>| {
            let rows = items.len();
            Value::StringArray(
                runmat_value::StringArray::from_elements_unbounded(items, vec![rows, 1]).unwrap(),
            )
        };
        let courses = Value::Cell(
            CellArray::new(
                vec![
                    Value::string("Math"),
                    vector(Vec::new()),
                    vector(vec![StringElement::text("Art"), StringElement::Missing]),
                ],
                3,
                1,
            )
            .unwrap(),
        );
        let columns = [strings, characters, cellstr, people, courses];
        let names = ["strings", "characters", "cellstr", "people", "courses"];
        let source = table_from_retained_columns_with_class_and_height(
            None,
            TABLE_CLASS,
            names.map(str::to_owned).to_vec(),
            columns.iter(),
            None,
            Some(3),
        )
        .unwrap();
        let path = directory.join("text.parquet");
        let args: BuiltinArguments = RootedValues::new(vec![
            source,
            Value::string("RowGroupHeights"),
            Value::Num(2.0),
            Value::string("VariableCompression"),
            Value::StringArray(
                runmat_value::StringArray::new(
                    ["snappy", "snappy", "snappy", "gzip", "brotli"]
                        .map(str::to_owned)
                        .to_vec(),
                    vec![1, names.len()],
                )
                .unwrap(),
            ),
        ])
        .unwrap()
        .into();
        futures::executor::block_on(super::super::parquetwrite_builtin(
            None,
            Value::string(path.to_string_lossy().into_owned()),
            args,
        ))
        .unwrap();
        let bytes = bytes::Bytes::from(std::fs::read(&path).unwrap());
        let reader = ParquetRecordBatchReaderBuilder::try_new(bytes).unwrap();
        for index in 0..3 {
            assert_eq!(
                reader.schema().field(index).data_type(),
                &DataType::LargeUtf8
            );
            assert_eq!(
                reader.parquet_schema().column(index).logical_type_ref(),
                Some(&LogicalType::String)
            );
        }
        let schema = reader.schema();
        let DataType::Struct(children) = schema.field(3).data_type() else {
            panic!("nested table must have a STRUCT physical group");
        };
        assert_eq!(
            children
                .iter()
                .map(|field| field.name().as_str())
                .collect::<Vec<_>>(),
            ["FirstName", "LastName", "Score"]
        );
        assert!(children[2].is_nullable());
        assert!(matches!(
            schema.field(4).data_type(),
            DataType::LargeList(item) if item.data_type() == &DataType::LargeUtf8
        ));
        assert_eq!(reader.metadata().num_row_groups(), 2);
        for group in reader.metadata().row_groups() {
            assert_eq!(
                group.column(3).compression(),
                Compression::GZIP(Default::default())
            );
            assert_eq!(
                group.column(4).compression(),
                Compression::GZIP(Default::default())
            );
            assert_eq!(
                group.column(5).compression(),
                Compression::GZIP(Default::default())
            );
            assert_eq!(
                group.column(6).compression(),
                Compression::BROTLI(Default::default())
            );
        }
        let first = reader.build().unwrap().next().unwrap().unwrap();
        let physical_people = first
            .column(3)
            .as_any()
            .downcast_ref::<StructArray>()
            .unwrap();
        assert!(physical_people.column(2).is_null(1));
        let physical_courses = first
            .column(4)
            .as_any()
            .downcast_ref::<arrow_array::LargeListArray>()
            .unwrap();
        assert!(!physical_courses.is_null(1));
        assert_eq!(physical_courses.value_length(1), 0);
        let Value::Object(imported) = futures::executor::block_on(read_parquet_table(
            None,
            &path,
            &ParquetReadOptions::default(),
        ))
        .unwrap() else {
            panic!("expected an imported text table");
        };
        let variables = table_variables_ref(&imported).unwrap().unwrap();
        for (name, expected) in [
            ("strings", [Some("é"), Some(""), None]),
            ("characters", [Some("α "), Some("BB"), Some("  ")]),
            ("cellstr", [Some("𐍈"), Some(" "), Some("")]),
        ] {
            let Value::StringArray(values) = &variables.fields[name] else {
                panic!("expected text in {name}");
            };
            assert_eq!(values.shape(), &[3, 1]);
            assert_eq!(
                [0, 1, 2].map(|index| values.data()[index].as_str()),
                expected
            );
        }
        let Value::Object(people) = &variables.fields["people"] else {
            panic!("expected imported nested table");
        };
        assert!(people.is_class(TABLE_CLASS));
        assert_eq!(table_height(people).unwrap(), 3);
        assert_eq!(
            table_variable_names_from_object(people).unwrap(),
            ["FirstName", "LastName", "Score"]
        );
        let nested = table_variables_ref(people).unwrap().unwrap();
        assert_eq!(nested.fields["FirstName"], variables.fields["strings"]);
        assert_eq!(nested.fields["LastName"], variables.fields["characters"]);
        let Value::Tensor(scores) = &nested.fields["Score"] else {
            panic!("expected a nested double column");
        };
        let scores = scores.as_f64_slice().unwrap();
        assert_eq!(scores[0], 1.0);
        assert!(scores[1].is_nan());
        assert_eq!(scores[2], 3.0);
        let Value::Cell(courses) = &variables.fields["courses"] else {
            panic!("expected imported cell column of string vectors");
        };
        assert_eq!(courses.shape(), &[3, 1]);
        for (row, expected) in [&["Math"].map(Some)[..], &[], &[Some("Art"), None]]
            .into_iter()
            .enumerate()
        {
            let Some(Value::StringArray(strings)) = courses.get_column_major(row) else {
                panic!("expected string vector in LIST row {row}");
            };
            assert_eq!(strings.shape(), &[expected.len(), 1]);
            assert_eq!(
                strings
                    .data()
                    .iter()
                    .map(StringElement::as_str)
                    .collect::<Vec<_>>(),
                expected
            );
        }
        let wrong_element = Value::Cell(CellArray::new(vec![Value::Num(1.0)], 1, 1).unwrap());
        assert!(matches!(
            column(&wrong_element, 1, false),
            Err(error) if error.identifier() == Some("RunMat:parquetwrite:InvalidArgument")
        ));
    }

    fn check_timetable_forms(directory: &std::path::Path, ordinary_file: &std::path::Path) {
        use crate::builtins::table::{
            containers::set_timetable_row_times,
            object::{
                replace_struct_fields, sync_table_properties,
                table_from_retained_columns_with_class_and_height, table_public_properties,
            },
            table_height, table_variable_names_from_object, timetable_row_times, TIMETABLE_CLASS,
        };
        let row_times = duration_object_from_days_tensor(
            None,
            Tensor::new(vec![0.125, 0.25, 0.375], vec![3, 1]).unwrap(),
            "hh:mm:ss",
        )
        .unwrap();
        let numbers = Value::Tensor(Tensor::new(vec![4., 5., 6.], vec![3, 1]).unwrap());
        let mut source = table_from_retained_columns_with_class_and_height(
            None,
            TIMETABLE_CLASS,
            vec!["sample".into()],
            std::iter::once(&numbers),
            None,
            Some(3),
        )
        .unwrap();
        let Value::Object(object) = &mut source else {
            panic!("expected timetable");
        };
        set_timetable_row_times(None, object, Some(row_times)).unwrap();
        let properties = table_public_properties(object).unwrap();
        let dimensions = Value::StringArray(
            runmat_value::StringArray::new(
                vec!["Capture Time".into(), "Variables".into()],
                vec![1, 2],
            )
            .unwrap(),
        );
        let (properties, _roots) =
            replace_struct_fields(None, &properties, &[("DimensionNames", dimensions)]).unwrap();
        sync_table_properties(None, object, properties).unwrap();
        let path = directory.join("timetable.parquet");
        let args: BuiltinArguments = RootedValues::new(vec![
            source,
            Value::string("RowGroupHeights"),
            Value::Num(1.),
        ])
        .unwrap()
        .into();
        futures::executor::block_on(super::super::parquetwrite_builtin(
            None,
            Value::string(path.to_string_lossy().into_owned()),
            args,
        ))
        .unwrap();
        let read = |path: &std::path::Path, args: &[Value]| {
            let options = futures::executor::block_on(ParquetReadOptions::parse(
                crate::call::FunctionArgumentView::from_slice(args),
            ))
            .unwrap();
            let value =
                futures::executor::block_on(read_parquet_table(None, path, &options)).unwrap();
            let Value::Object(value) = value else {
                panic!("expected tabular result");
            };
            value
        };
        let text = Value::string;
        let plain = read(&path, &[]);
        assert_eq!(
            table_variable_names_from_object(&plain).unwrap(),
            ["Capture_Time", "sample"]
        );
        let preserved = read(
            &path,
            &[
                text("VariableNamingRule"),
                text("preserve"),
                text("SelectedVariableNames"),
                text("Capture Time"),
            ],
        );
        assert_eq!(
            table_variable_names_from_object(&preserved).unwrap(),
            ["Capture Time"]
        );
        let modified = read(
            ordinary_file,
            &[
                text("VariableNamingRule"),
                text("modify"),
                text("SelectedVariableNames"),
                text("μ count"),
            ],
        );
        assert_eq!(
            table_variable_names_from_object(&modified).unwrap(),
            ["Var1"]
        );
        let preserved = read(
            ordinary_file,
            &[
                text("VariableNamingRule"),
                text("preserve"),
                text("SelectedVariableNames"),
                text("μ count"),
            ],
        );
        assert_eq!(
            table_variable_names_from_object(&preserved).unwrap(),
            ["μ count"]
        );
        let projected = read(
            &path,
            &[
                text("OutputType"),
                text("timetable"),
                text("SelectedVariableNames"),
                text("sample"),
                text("RowGroups"),
                Value::Num(2.),
            ],
        );
        assert!(projected.is_class(TIMETABLE_CLASS));
        assert_eq!(
            table_variable_names_from_object(&projected).unwrap(),
            ["sample"]
        );
        assert_eq!(table_height(&projected).unwrap(), 1);
        let row_times = timetable_row_times(&projected).unwrap().unwrap();
        let Value::Tensor(days) = duration_host_component(&row_times).unwrap() else {
            panic!("typed duration");
        };
        assert_eq!(days.as_f64_slice().unwrap(), &[0.25]);
        assert_eq!(
            table_public_properties(&projected)
                .unwrap()
                .fields
                .get("DimensionNames"),
            Some(&Value::StringArray(
                runmat_value::StringArray::new(
                    vec!["Capture_Time".into(), "Variables".into()],
                    vec![1, 2],
                )
                .unwrap()
            )),
        );
        let named = read(
            ordinary_file,
            &[
                text("RowTimes"),
                text("civil"),
                text("SelectedVariableNames"),
                text("elapsed"),
            ],
        );
        assert_eq!(
            table_variable_names_from_object(&named).unwrap(),
            ["elapsed"]
        );
        let properties = table_public_properties(&named).unwrap();
        let Value::StringArray(dims) = &properties.fields["DimensionNames"] else {
            panic!("dimension names");
        };
        assert_eq!(dims.data()[0].as_str(), Some("civil"));
        let explicit = duration_object_from_days_tensor(
            None,
            Tensor::new(vec![0.25, 0.125, 0.25], vec![1, 3]).unwrap(),
            "hh:mm:ss",
        )
        .unwrap();
        let explicit = read(
            &path,
            &[
                text("RowTimes"),
                explicit,
                text("SelectedVariableNames"),
                text("sample"),
            ],
        );
        let axis = timetable_row_times(&explicit).unwrap().unwrap();
        let Value::Tensor(days) = duration_host_component(&axis).unwrap() else {
            panic!("typed duration");
        };
        assert_eq!(days.shape(), &[3, 1]);
        assert_eq!(days.as_f64_slice().unwrap(), &[0.25, 0.125, 0.25]);
        let generated = read(
            &path,
            &[
                text("SampleRate"),
                Value::Num(2.),
                text("SelectedVariableNames"),
                text("sample"),
            ],
        );
        let axis = timetable_row_times(&generated).unwrap().unwrap();
        let Value::Tensor(days) = duration_host_component(&axis).unwrap() else {
            panic!("typed duration");
        };
        assert_eq!(
            days.as_f64_slice().unwrap(),
            &[0., 1. / 172_800., 2. / 172_800.]
        );
        let duration_scalar = |days| {
            duration_object_from_days_tensor(
                None,
                Tensor::new(vec![days], vec![1, 1]).unwrap(),
                "hh:mm:ss",
            )
            .unwrap()
        };
        let generated = read(
            &path,
            &[
                text("TimeStep"),
                duration_scalar(0.125),
                text("StartTime"),
                duration_scalar(0.25),
                text("SelectedVariableNames"),
                text("sample"),
            ],
        );
        let axis = timetable_row_times(&generated).unwrap().unwrap();
        let Value::Tensor(days) = duration_host_component(&axis).unwrap() else {
            panic!("typed duration");
        };
        assert_eq!(days.as_f64_slice().unwrap(), &[0.25, 0.375, 0.5]);
        check_zoned_timetable_round_trip(directory, &path, read);
    }

    fn check_zoned_timetable_round_trip(
        directory: &std::path::Path,
        input: &std::path::Path,
        read: impl Fn(&std::path::Path, &[Value]) -> ObjectInstance,
    ) {
        use crate::builtins::datetime::datetime_format_from_value;
        use crate::builtins::table::{table_variable_names_from_object, timetable_row_times};
        use runmat_types::standard::{
            DATETIME_INSTANT_NANOS_PROPERTY, DATETIME_INSTANT_SECONDS_PROPERTY,
        };

        let zone = "America/New_York";
        let instants = [
            PosixInstant::new(1_730_615_400, 123_456_789),
            PosixInstant::new(1_730_611_800, 123_456_789),
            PosixInstant::new(1_730_615_400, 123_456_789),
        ];
        let mut authored =
            futures::executor::block_on(datetime_object_from_zoned_instants(None, zone, &instants))
                .unwrap();
        let Value::Object(object) = &mut authored else {
            panic!("expected zoned datetime");
        };
        for field in [
            DATETIME_INSTANT_SECONDS_PROPERTY,
            DATETIME_INSTANT_NANOS_PROPERTY,
        ] {
            let Some(Value::Tensor(tensor)) = object.property(field) else {
                panic!("expected canonical instant plane");
            };
            let tensor = tensor.clone().reshape(vec![1, 3]).unwrap();
            assert!(object
                .replace_property_unbounded(field.to_owned(), Value::Tensor(tensor))
                .is_some());
        }
        let format = "dd-MMM-yyyy HH:mm:ss.SSS";
        assert!(object
            .replace_property_unbounded("Format".into(), Value::string(format))
            .is_some());
        let check_axis = |value: &Value, shape: &[usize], expected: &[Option<PosixInstant>]| {
            let Value::Object(axis) = value else {
                panic!("expected zoned row axis");
            };
            let axis = ZonedArray::from_object(axis).unwrap().unwrap();
            assert_eq!(axis.shape(), shape);
            assert_eq!(axis.zone(), zone);
            assert_eq!(
                (0..axis.len())
                    .map(|i| axis.at(i).unwrap())
                    .collect::<Vec<_>>(),
                expected,
            );
        };
        let text = Value::string;
        let timetable = read(
            input,
            &[
                text("RowTimes"),
                authored.clone(),
                text("SelectedVariableNames"),
                text("sample"),
            ],
        );
        let axis = timetable_row_times(&timetable).unwrap().unwrap();
        check_axis(&axis, &[3, 1], &instants);
        check_axis(&authored, &[1, 3], &instants);
        assert_eq!(datetime_format_from_value(&axis).unwrap(), format);
        let wrong_height = [
            text("RowTimes"),
            authored,
            text("RowGroups"),
            Value::Num(2.),
        ];
        let options = futures::executor::block_on(ParquetReadOptions::parse(
            crate::call::FunctionArgumentView::from_slice(&wrong_height),
        ))
        .unwrap();
        assert!(matches!(
            futures::executor::block_on(read_parquet_table(None, input, &options)),
            Err(error) if error.message().contains("imported row count (1)")
        ));

        let output = directory.join("zoned-timetable.parquet");
        let args: BuiltinArguments = RootedValues::new(vec![Value::Object(timetable)])
            .unwrap()
            .into();
        futures::executor::block_on(super::super::parquetwrite_builtin(
            None,
            Value::string(output.to_string_lossy().into_owned()),
            args,
        ))
        .unwrap();
        let footer =
            ParquetRecordBatchReaderBuilder::try_new(std::fs::File::open(&output).unwrap())
                .unwrap();
        let field = footer.schema().field(0);
        assert_eq!(field.name(), "Time");
        assert_eq!(
            field.data_type(),
            &DataType::Timestamp(TimeUnit::Microsecond, Some(Arc::from(zone)))
        );
        assert_eq!(
            footer.parquet_schema().column(0).logical_type_ref(),
            Some(&LogicalType::timestamp(true, ParquetTimeUnit::MICROS))
        );
        drop(footer);
        let expected = instants.map(|instant| {
            instant.and_then(|instant| {
                let (seconds, nanos) = instant.parts();
                PosixInstant::new(seconds, (nanos / 1_000) * 1_000)
            })
        });
        for controls in [
            [text("OutputType"), text("timetable")],
            [text("RowTimes"), text("Time")],
        ] {
            let result = read(&output, &controls);
            assert_eq!(
                table_variable_names_from_object(&result).unwrap(),
                ["sample"]
            );
            check_axis(
                &timetable_row_times(&result).unwrap().unwrap(),
                &[3, 1],
                &expected,
            );
        }
    }
}
