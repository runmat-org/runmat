//! The shared Arrow-to-RunMat projection. Batch sources can accumulate a
//! whole table or publish each bounded observation window.
use super::super::parquet_temporal::{
    time_to_duration_days, timestamp_to_instant, MICROS_PER_DAY, MILLIS_PER_DAY, NANOS_PER_DAY,
};
use super::*;
use ::parquet::basic::LogicalType;
use ::parquet::{arrow::ProjectionMask, schema::types::SchemaDescriptor};
use arrow_array::{
    types::{Date32Type, Date64Type},
    Array, BooleanArray, Float32Array, Float64Array, Int16Array, Int32Array, Int64Array, Int8Array,
    LargeStringArray, RecordBatch, StringArray as ArrowStringArray, Time32MillisecondArray,
    Time64MicrosecondArray, Time64NanosecondArray, TimestampMicrosecondArray,
    TimestampMillisecondArray, TimestampNanosecondArray, TimestampSecondArray, UInt16Array,
    UInt32Array, UInt64Array, UInt8Array,
};
use arrow_schema::{DataType, TimeUnit};
use arrow_schema::{FieldRef, SchemaRef};
use std::borrow::Cow;

pub(super) fn timestamp_adjustment(
    field: &arrow_schema::Field,
    schema: &SchemaDescriptor,
) -> Option<bool> {
    if !matches!(field.data_type(), DataType::Timestamp(..)) {
        return None;
    }
    schema
        .columns()
        .iter()
        .find(|column| column.path().parts() == std::slice::from_ref(field.name()))
        .and_then(|column| match column.logical_type_ref() {
            Some(LogicalType::Timestamp(timestamp)) => Some(timestamp.is_adjusted_to_u_t_c),
            _ => None,
        })
}

#[derive(Clone)]
pub(super) struct TableProjection {
    source_names: Vec<String>,
    names: Vec<String>,
    axis: Option<String>,
    fields: Vec<(FieldRef, Option<bool>)>,
    mask: ProjectionMask,
    filter: Option<filter::BoundFilter>,
}

impl TableProjection {
    pub(super) fn new(
        schema: &SchemaRef,
        parquet_schema: &SchemaDescriptor,
        options: &ParquetReadOptions,
    ) -> BuiltinResult<Self> {
        let (mut indices, mut source_names) =
            selected_columns(schema.fields().iter().map(|field| field.name()), options)?;
        let axis = timetable::select_axis_column(schema.as_ref(), &source_names, options)?;
        if let Some(axis) = axis.as_ref().filter(|name| !source_names.contains(name)) {
            let (index, _) = schema
                .column_with_name(axis)
                .expect("selected timetable field");
            indices.push(index);
            source_names.push(axis.clone());
        }
        let names = naming::project(
            schema.fields().iter().map(|field| field.name().as_str()),
            &source_names,
            options.naming_rule,
        )?;
        let axis = axis.map(|axis| {
            names[source_names
                .iter()
                .position(|name| *name == axis)
                .expect("projected timetable field")]
            .clone()
        });
        Self::bound(
            schema,
            parquet_schema,
            indices,
            names,
            axis,
            options.row_filter.as_ref(),
            |name| {
                schema
                    .index_of(name)
                    .map_err(|_| invalid_argument(format!("RowFilter: unknown variable '{name}'")))
            },
        )
    }

    pub(super) fn bound(
        schema: &SchemaRef,
        parquet_schema: &SchemaDescriptor,
        indices: Vec<usize>,
        names: Vec<String>,
        axis: Option<String>,
        row_filter: Option<&Value>,
        resolve_filter: impl Fn(&str) -> BuiltinResult<usize>,
    ) -> BuiltinResult<Self> {
        let source_names = indices
            .iter()
            .map(|&index| schema.field(index).name().clone())
            .collect();
        let fields = indices
            .iter()
            .map(|&index| {
                let field = schema.fields()[index].clone();
                let adjusted_to_utc = timestamp_adjustment(&field, parquet_schema);
                (field, adjusted_to_utc)
            })
            .collect();
        let mut decode_indices = indices;
        let filter = row_filter
            .map(crate::builtins::table::builtins::row_filter::program)
            .transpose()?
            .map(|predicate| {
                filter::BoundFilter::bind(
                    schema,
                    parquet_schema,
                    predicate,
                    resolve_filter,
                    &mut decode_indices,
                )
            })
            .transpose()?;
        Ok(Self {
            source_names,
            names,
            axis,
            fields,
            mask: ProjectionMask::roots(parquet_schema, decode_indices),
            filter,
        })
    }

    pub(super) fn mask(&self) -> ProjectionMask {
        self.mask.clone()
    }

    pub(super) fn supports_zoned(&self, columns: &[ParquetColumnBuilder]) -> bool {
        columns
            .iter()
            .any(|column| matches!(column, ParquetColumnBuilder::ZonedDateTime { .. }))
    }

    pub(super) fn columns(&self) -> BuiltinResult<Vec<ParquetColumnBuilder>> {
        self.fields
            .iter()
            .map(|(field, adjusted)| ParquetColumnBuilder::from_arrow(field, *adjusted))
            .collect()
    }

    pub(super) fn append(
        &self,
        batch: &RecordBatch,
        columns: &mut [ParquetColumnBuilder],
    ) -> BuiltinResult<()> {
        append_record_batch(batch, &self.source_names, columns)
    }

    pub(super) async fn retain_matching<'a>(
        &self,
        runtime: Option<&crate::context::RuntimeContext>,
        batch: &'a RecordBatch,
        check: &impl Fn() -> BuiltinResult<()>,
    ) -> BuiltinResult<Cow<'a, RecordBatch>> {
        let Some(filter) = &self.filter else {
            return Ok(Cow::Borrowed(batch));
        };
        let mask = filter.mask(runtime, batch, check).await?;
        let schema = batch.schema();
        let outputs = self
            .source_names
            .iter()
            .map(|name| {
                schema
                    .index_of(name)
                    .map_err(|err| invalid_variable(err.to_string()))
            })
            .collect::<BuiltinResult<Vec<_>>>()?;
        // Predicate-only columns are never copied into a filtered output.
        let output = batch
            .project(&outputs)
            .map_err(|err| invalid_variable(err.to_string()))?;
        check()?;
        let filtered = arrow_select::filter::filter_record_batch(&output, &mask)
            .map_err(|err| invalid_variable(err.to_string()))?;
        check()?;
        Ok(Cow::Owned(filtered))
    }

    pub(super) async fn finish(
        &self,
        runtime: Option<&crate::context::RuntimeContext>,
        options: &ParquetReadOptions,
        columns: Vec<ParquetColumnBuilder>,
        height: usize,
        zoned: bool,
        check_authority: &impl Fn() -> BuiltinResult<()>,
    ) -> BuiltinResult<Value> {
        let mut values = Vec::with_capacity(columns.len());
        let mut roots = Vec::with_capacity(if zoned { columns.len() } else { 0 });
        for column in columns {
            check_authority()?;
            let value = column.into_value(runtime, options.naming_rule).await?;
            check_authority()?;
            if zoned {
                // A later constructor can suspend while these columns are retained.
                let (value, lease) =
                    crate::execution::RootedValue::in_optional_context(value, runtime)?
                        .into_value_and_lease();
                roots.push(lease);
                values.push(value);
            } else {
                values.push(value);
            }
        }
        let output = if options.timetable_requested() {
            timetable::publish(
                runtime,
                self.names.clone(),
                values,
                height,
                self.axis.clone(),
                options,
            )?
        } else {
            table_from_retained_columns_with_class(
                runtime,
                TABLE_CLASS,
                self.names.clone(),
                values.iter(),
                None,
            )?
        };
        check_authority()?;
        Ok(output)
    }
}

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
        append_array(batch.column(idx).as_ref(), builder)?;
    }
    Ok(())
}

pub(super) fn append_array(
    array: &dyn Array,
    builder: &mut ParquetColumnBuilder,
) -> BuiltinResult<()> {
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
            let input = array
                .as_any()
                .downcast_ref::<Float32Array>()
                .ok_or_else(|| invalid_variable("parquetread: invalid single column"))?;
            let ParquetColumnBuilder::Single(output) = builder else {
                return Err(invalid_variable(
                    "parquetread: expected single column storage",
                ));
            };
            output.extend(input.iter().map(|value| value.unwrap_or(f32::NAN)));
        }
        DataType::Float64 => push_numeric::<Float64Array>(array, builder, |a, i| a.value(i))?,
        DataType::Utf8 => {
            let values = array
                .as_any()
                .downcast_ref::<ArrowStringArray>()
                .ok_or_else(|| invalid_variable("parquetread: invalid string column"))?;
            for row in 0..values.len() {
                builder.push_text((!values.is_null(row)).then(|| values.value(row).to_string()));
            }
        }
        DataType::LargeUtf8 => {
            let values = array
                .as_any()
                .downcast_ref::<LargeStringArray>()
                .ok_or_else(|| invalid_variable("parquetread: invalid large string column"))?;
            for row in 0..values.len() {
                builder.push_text((!values.is_null(row)).then(|| values.value(row).to_string()));
            }
        }
        DataType::Date32 => {
            push_temporal::<arrow_array::PrimitiveArray<Date32Type>>(array, builder, |a, i| {
                days_since_unix_to_datenum(a.value(i) as f64)
            })?
        }
        DataType::Date64 => {
            push_temporal::<arrow_array::PrimitiveArray<Date64Type>>(array, builder, |a, i| {
                millis_since_unix_to_datenum(a.value(i) as f64)
            })?
        }
        DataType::Time32(TimeUnit::Millisecond) => {
            push_duration::<Time32MillisecondArray>(array, builder, MILLIS_PER_DAY, |a, i| {
                i64::from(a.value(i))
            })?
        }
        DataType::Time64(TimeUnit::Microsecond) => {
            push_duration::<Time64MicrosecondArray>(array, builder, MICROS_PER_DAY, |a, i| {
                a.value(i)
            })?
        }
        DataType::Time64(TimeUnit::Nanosecond) => {
            push_duration::<Time64NanosecondArray>(array, builder, NANOS_PER_DAY, |a, i| {
                a.value(i)
            })?
        }
        DataType::Timestamp(unit, _) => match unit {
            TimeUnit::Second => {
                push_timestamp::<TimestampSecondArray>(array, builder, 1, |a, i| a.value(i))?
            }
            TimeUnit::Millisecond => {
                push_timestamp::<TimestampMillisecondArray>(array, builder, 1_000, |a, i| {
                    a.value(i)
                })?
            }
            TimeUnit::Microsecond => {
                push_timestamp::<TimestampMicrosecondArray>(array, builder, 1_000_000, |a, i| {
                    a.value(i)
                })?
            }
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
        DataType::List(_) | DataType::LargeList(_) => {
            let ParquetColumnBuilder::StringLists(values) = builder else {
                return Err(invalid_variable(
                    "parquetread: expected a string LIST column",
                ));
            };
            if matches!(array.data_type(), DataType::List(_)) {
                nested::append_lists::<i32>(array, values)?;
            } else {
                nested::append_lists::<i64>(array, values)?;
            }
        }
        DataType::Struct(_) => {
            let ParquetColumnBuilder::NestedTable(table) = builder else {
                return Err(invalid_variable(
                    "parquetread: expected a nested table column",
                ));
            };
            table.append(array)?;
        }
        other => {
            return Err(invalid_variable(format!(
                "parquetread: unsupported parquet column type {__vt_other}",
                __vt_other = crate::value_text!(other)
            )));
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
                time_to_duration_days(value_at(array, row), ticks_per_day).ok_or_else(|| {
                    invalid_variable("parquetread: TIME value is outside [0, 24 hours)")
                })?,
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
                    timestamp_to_instant(ticks, per_second)
                        .ok_or_else(|| invalid_variable("parquetread: invalid TIMESTAMP instant"))
                })
                .transpose()?;
            instants.push(instant);
        } else {
            builder.push_datetime(
                ticks.map(|ticks| seconds_since_unix_to_datenum(ticks as f64 / per_second as f64)),
            );
        }
    }
    Ok(())
}
