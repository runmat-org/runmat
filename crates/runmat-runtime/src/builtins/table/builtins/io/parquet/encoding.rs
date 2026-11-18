use super::controls::{Encoding, Options, RowGroups};
use super::{invalid, BuiltinResult, StructValue, Value, NAME};
use arrow_array::{
    ArrayRef, BooleanArray, Float32Array, Float64Array, Int16Array, Int32Array, Int64Array,
    Int8Array, RecordBatch, StringArray, UInt16Array, UInt32Array, UInt64Array, UInt8Array,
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
        _ => {
            return Err(invalid(
                "expected a host real numeric, logical, character, or string column",
            ))
        }
    };
    Ok(array)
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
    use crate::call::BuiltinArguments;
    use crate::execution::RootedValues;
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    use parquet::basic::Compression;
    use runmat_value::{NumericStorage, Tensor};

    #[test]
    fn parquetwrite_emits_exact_columns_and_row_groups() {
        let exact = vec![u64::MAX, 1 << 55, 7];
        let data =
            Tensor::from_numeric_storage(NumericStorage::U64(exact.clone()), vec![3, 1]).unwrap();
        let vars = StructValue::from_fields_unbounded([("original".into(), Value::Tensor(data))]);
        let args: BuiltinArguments = RootedValues::new(vec![
            Value::string("VariableNames"),
            Value::string("μ count"),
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
        let names = vec!["original".to_owned()];
        let opts = Options::parse(args.view(), names.clone(), 3).unwrap();
        let encoded = encode(3, &names, &vars, opts).unwrap();
        let reader = ParquetRecordBatchReaderBuilder::try_new(bytes::Bytes::from(encoded)).unwrap();
        assert_eq!(reader.schema().field(0).name(), "μ count");
        assert_eq!(reader.schema().field(0).data_type(), &DataType::UInt64);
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
        let actual = reader
            .build()
            .unwrap()
            .flat_map(|batch| {
                let batch = batch.unwrap();
                batch
                    .column(0)
                    .as_any()
                    .downcast_ref::<UInt64Array>()
                    .unwrap()
                    .values()
                    .to_vec()
            })
            .collect::<Vec<_>>();
        assert_eq!(actual, exact);
    }
}
