use super::controls::{Encoding, Options, RowGroups};
use super::{invalid, BuiltinResult, StructValue, Value, NAME};
use crate::builtins::table::import::parquet_temporal::duration_days_to_micros;
use arrow_array::{
    ArrayRef, BooleanArray, Float32Array, Float64Array, Int16Array, Int32Array, Int64Array,
    Int8Array, RecordBatch, StringArray, Time64MicrosecondArray, UInt16Array, UInt32Array,
    UInt64Array, UInt8Array,
};
use arrow_schema::{DataType, Field, Schema};
use parquet::arrow::ArrowWriter;
use parquet::file::properties::{WriterProperties, WriterVersion};
use parquet::schema::types::ColumnPath;
use runmat_value::IntegerStorage;
use std::sync::Arc;

pub(super) fn encode(
    height: usize,
    original_names: &[String],
    variables: &StructValue,
    options: Options,
) -> BuiltinResult<Vec<u8>> {
    if original_names.is_empty() {
        return Err(invalid("a Parquet file needs at least one variable"));
    }
    let legacy = options.version == WriterVersion::PARQUET_1_0;
    let columns = original_names
        .iter()
        .map(|name| {
            let value = variables
                .fields
                .get(name)
                .ok_or_else(|| invalid(format!("missing table variable '{name}'")))?;
            column(value, height, legacy)
                .map_err(|err| invalid(format!("variable '{name}': {}", err.message())))
        })
        .collect::<BuiltinResult<Vec<_>>>()?;
    let schema = Arc::new(Schema::new(
        options
            .names
            .iter()
            .zip(&columns)
            .map(|(name, column)| {
                Field::new(name, column.data_type().clone(), column.is_nullable())
            })
            .collect::<Vec<_>>(),
    ));
    let batch = RecordBatch::try_new(schema.clone(), columns).map_err(codec_error)?;
    let mut props = WriterProperties::builder()
        .set_writer_version(options.version)
        // Explicit flush is the sole row-group boundary owner.
        .set_max_row_group_row_count(None);
    for (index, field) in schema.fields().iter().enumerate() {
        let path = ColumnPath::new(vec![field.name().clone()]);
        let dictionary = match options.encoding[index] {
            Encoding::Auto => field.data_type() != &DataType::Boolean,
            Encoding::Plain => false,
            Encoding::Dictionary if field.data_type() != &DataType::Boolean => true,
            Encoding::Dictionary => {
                return Err(invalid(
                    "logical arrays do not support Parquet dictionary encoding",
                ))
            }
        };
        props = props
            .set_column_compression(path.clone(), options.compression[index])
            .set_column_dictionary_enabled(path, dictionary);
    }
    let mut writer =
        ArrowWriter::try_new(Vec::new(), schema, Some(props.build())).map_err(codec_error)?;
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
    let array: ArrayRef = match value {
        Value::Num(value) if height == 1 => Arc::new(Float64Array::from(vec![*value])),
        Value::Int(value) if height == 1 => {
            integer(&IntegerStorage::from_scalar(value.clone()), legacy)
        }
        Value::Bool(value) if height == 1 => Arc::new(BooleanArray::from(vec![*value])),
        Value::Tensor(value) if column_shape(value.shape(), height) => {
            if let Some(values) = value.as_f64_slice() {
                Arc::new(Float64Array::from(values.to_vec()))
            } else if let Some(values) = value.as_f32_slice() {
                Arc::new(Float32Array::from(values.to_vec()))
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
        Value::String(value) if height == 1 => Arc::new(StringArray::from(vec![value.as_str()])),
        Value::StringArray(value) if column_shape(value.shape(), height) => Arc::new(
            value
                .data()
                .iter()
                .map(|value| value.as_str())
                .collect::<StringArray>(),
        ),
        Value::CharArray(value) if value.rows == height => {
            let rows = super::super::char_rows(value)?;
            Arc::new(
                rows.iter()
                    .map(|row| Some(row.as_str()))
                    .collect::<StringArray>(),
            )
        }
        _ if crate::builtins::duration::is_duration_object(value) => {
            duration_column(value, height)?
        }
        _ => {
            return Err(invalid(
                "expected a host real numeric, logical, character, string, or duration column",
            ))
        }
    };
    Ok(array)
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
    use crate::builtins::duration::{
        duration_host_component, duration_object_from_days_tensor, is_duration_object,
    };
    use crate::builtins::table::import::{
        parquet_temporal::MICROS_PER_DAY, read_parquet_table, ParquetReadOptions,
    };
    use crate::call::BuiltinArguments;
    use crate::execution::RootedValues;
    use arrow_array::Array;
    use arrow_schema::TimeUnit;
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    use parquet::basic::{Compression, LogicalType, TimeUnit as ParquetTimeUnit};
    use runmat_value::{NumericStorage, Tensor};

    #[test]
    fn parquetwrite_emits_exact_columns_and_row_groups() {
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
        let vars = StructValue::from_fields_unbounded([
            ("original".into(), Value::Tensor(data)),
            ("elapsed".into(), elapsed),
        ]);
        let args: BuiltinArguments = RootedValues::new(vec![
            Value::string("VariableNames"),
            Value::StringArray(
                runmat_value::StringArray::new(
                    vec!["μ count".to_owned(), "elapsed".to_owned()],
                    vec![1, 2],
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
        let names = vec!["original".to_owned(), "elapsed".to_owned()];
        let opts = Options::parse(args.view(), names.clone(), 3).unwrap();
        let encoded = encode(3, &names, &vars, opts).unwrap();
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
            reader.parquet_schema().column(1).logical_type(),
            Some(LogicalType::time(false, ParquetTimeUnit::MICROS)),
        );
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
        }
        assert_eq!(actual, exact);
        assert_eq!(times, [Some(11), None, Some(6_543_210)]);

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
    }
}
