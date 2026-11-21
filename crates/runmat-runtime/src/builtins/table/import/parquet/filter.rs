//! Evaluate bound predicates against the original nullable Arrow arrays.
use super::super::parquet_temporal::{
    time_to_duration_days, timestamp_to_instant, MICROS_PER_DAY, MILLIS_PER_DAY, NANOS_PER_DAY,
};
use super::*;
use arrow_array::{
    Array, BooleanArray, Date32Array, Date64Array, Float32Array, Float64Array, Int16Array,
    Int32Array, Int64Array, Int8Array, LargeStringArray, RecordBatch,
    StringArray as ArrowStringArray, Time32MillisecondArray, Time64MicrosecondArray,
    Time64NanosecondArray, TimestampMicrosecondArray, TimestampMillisecondArray,
    TimestampNanosecondArray, TimestampSecondArray, UInt16Array, UInt32Array, UInt64Array,
    UInt8Array,
};
use arrow_schema::{DataType, Field, SchemaRef, TimeUnit};
use runmat_value::{RowFilterComparison, RowFilterInstruction, RowFilterScalar};

#[derive(Clone)]
pub(super) struct BoundFilter(Vec<Instruction>);

#[derive(Clone)]
enum Instruction {
    Compare {
        column: String,
        data_type: DataType,
        operator: RowFilterComparison,
        scalar: RowFilterScalar,
    },
    And,
    Or,
    Not,
}

impl BoundFilter {
    pub(super) fn bind(
        schema: &SchemaRef,
        parquet_schema: &::parquet::schema::types::SchemaDescriptor,
        predicate: &[RowFilterInstruction],
        resolve: impl Fn(&str) -> BuiltinResult<usize>,
        decode_indices: &mut Vec<usize>,
    ) -> BuiltinResult<Self> {
        let mut instructions = Vec::with_capacity(predicate.len());
        let mut depth = 0usize;
        for instruction in predicate {
            instructions.push(match instruction {
                RowFilterInstruction::Compare { column, operator, scalar } => {
                    let index = resolve(column)?;
                    let field = schema.field(index);
                    if !supports(field, parquet_schema, scalar)? {
                        return Err(invalid_argument(format!(
                            "RowFilter: cannot compare variable '{column}' of type {:?} to this scalar",
                            field.data_type()
                        )));
                    }
                    if !decode_indices.contains(&index) {
                        decode_indices.push(index);
                    }
                    depth += 1;
                    Instruction::Compare {
                        column: field.name().clone(),
                        data_type: field.data_type().clone(),
                        operator: *operator,
                        scalar: scalar.clone(),
                    }
                }
                RowFilterInstruction::And if depth >= 2 => { depth -= 1; Instruction::And }
                RowFilterInstruction::Or if depth >= 2 => { depth -= 1; Instruction::Or }
                RowFilterInstruction::Not if depth >= 1 => Instruction::Not,
                _ => return Err(invalid_argument("RowFilter: invalid predicate composition")),
            });
        }
        if depth != 1 {
            return Err(invalid_argument(
                "RowFilter: expected one complete predicate",
            ));
        }
        Ok(Self(instructions))
    }

    pub(super) async fn mask(
        &self,
        runtime: Option<&crate::context::RuntimeContext>,
        batch: &RecordBatch,
        check: &impl Fn() -> BuiltinResult<()>,
    ) -> BuiltinResult<BooleanArray> {
        // Resolve every hidden predicate input before examining any output.
        let source = batch.schema();
        let inputs = self
            .0
            .iter()
            .map(|instruction| match instruction {
                Instruction::Compare {
                    column, data_type, ..
                } => {
                    let (index, _) = source
                        .column_with_name(column)
                        .filter(|(_, field)| field.data_type() == data_type)
                        .ok_or_else(|| {
                            invalid_variable(format!(
                                "RowFilter: missing or changed input '{column}'"
                            ))
                        })?;
                    Ok(Some(batch.column(index).as_ref()))
                }
                _ => Ok(None),
            })
            .collect::<BuiltinResult<Vec<_>>>()?;
        let mut stack = Vec::with_capacity(self.0.len());
        let mut keep = arrow_array::builder::BooleanBuilder::with_capacity(batch.num_rows());
        let mut cooperation = runtime.map(|runtime| runtime.cpu_cooperation());
        for row in 0..batch.num_rows() {
            for (instruction, input) in self.0.iter().zip(&inputs) {
                check()?;
                if let Some(cooperation) = &mut cooperation {
                    cooperation
                        .checkpoint(1)
                        .await
                        .map_err(|cause| cause.into_runtime_error_in_context(runtime))?;
                    check()?;
                }
                match instruction {
                    Instruction::Compare {
                        operator, scalar, ..
                    } => {
                        let input = input.expect("bound comparison has an input");
                        stack.push(if input.is_null(row) {
                            None
                        } else {
                            Some(operator.matches(order(input, row, scalar)?))
                        });
                    }
                    Instruction::Not => {
                        let operand = stack.pop().expect("validated predicate stack");
                        stack.push(operand.map(|flag| !flag));
                    }
                    Instruction::And | Instruction::Or => {
                        let right = stack.pop().expect("validated right operand");
                        let left = stack.pop().expect("validated left operand");
                        let result = match (instruction, left, right) {
                            (Instruction::And, Some(false), _)
                            | (Instruction::And, _, Some(false)) => Some(false),
                            (Instruction::Or, Some(true), _) | (Instruction::Or, _, Some(true)) => {
                                Some(true)
                            }
                            (_, Some(left), Some(_)) => Some(left),
                            _ => None,
                        };
                        stack.push(result);
                    }
                }
            }
            keep.append_value(stack.pop() == Some(Some(true)));
        }
        check()?;
        Ok(keep.finish())
    }
}

fn supports(
    field: &Field,
    schema: &::parquet::schema::types::SchemaDescriptor,
    scalar: &RowFilterScalar,
) -> BuiltinResult<bool> {
    let data_type = field.data_type();
    let zoned = match data_type {
        DataType::Timestamp(_, zone) => timestamp_zone(
            zone.as_ref(),
            projection::timestamp_adjustment(field, schema),
        )?
        .is_some(),
        _ => false,
    };
    Ok(match scalar {
        RowFilterScalar::Real(_) => matches!(
            data_type,
            DataType::Int8
                | DataType::Int16
                | DataType::Int32
                | DataType::Int64
                | DataType::UInt8
                | DataType::UInt16
                | DataType::UInt32
                | DataType::UInt64
                | DataType::Float32
                | DataType::Float64
        ),
        RowFilterScalar::Text(_) => matches!(data_type, DataType::Utf8 | DataType::LargeUtf8),
        RowFilterScalar::Logical(_) => matches!(data_type, DataType::Boolean),
        RowFilterScalar::CivilDateTime(_) => {
            matches!(data_type, DataType::Date32 | DataType::Date64)
                || (matches!(data_type, DataType::Timestamp(..)) && !zoned)
        }
        RowFilterScalar::ZonedDateTime(_) => matches!(data_type, DataType::Timestamp(..)) && zoned,
        RowFilterScalar::DurationDays(_) => matches!(
            data_type,
            DataType::Time32(TimeUnit::Millisecond)
                | DataType::Time64(TimeUnit::Microsecond | TimeUnit::Nanosecond)
        ),
    })
}

fn order(
    input: &dyn Array,
    row: usize,
    scalar: &RowFilterScalar,
) -> BuiltinResult<Option<std::cmp::Ordering>> {
    use crate::builtins::logical::rel::integer_comparison::compare_numeric_scalars_exact;
    let invalid = || invalid_variable("RowFilter: incompatible Arrow input column");
    macro_rules! array {
        ($array:ty) => {
            input
                .as_any()
                .downcast_ref::<$array>()
                .ok_or_else(invalid)?
        };
    }
    macro_rules! numeric {
        ($array:ty, $form:ident, $right:expr) => {
            compare_numeric_scalars_exact(NumericScalar::$form(array!($array).value(row)), $right)
        };
    }
    macro_rules! duration {
        ($array:ty, $scale:expr, $right:expr) => {
            time_to_duration_days(i64::from(array!($array).value(row)), $scale)
                .ok_or_else(|| invalid_variable("RowFilter: invalid TIME value"))?
                .partial_cmp($right)
        };
    }
    Ok(match (input.data_type(), scalar) {
        (DataType::Int8, RowFilterScalar::Real(right)) => numeric!(Int8Array, I8, *right),
        (DataType::Int16, RowFilterScalar::Real(right)) => numeric!(Int16Array, I16, *right),
        (DataType::Int32, RowFilterScalar::Real(right)) => numeric!(Int32Array, I32, *right),
        (DataType::Int64, RowFilterScalar::Real(right)) => numeric!(Int64Array, I64, *right),
        (DataType::UInt8, RowFilterScalar::Real(right)) => numeric!(UInt8Array, U8, *right),
        (DataType::UInt16, RowFilterScalar::Real(right)) => numeric!(UInt16Array, U16, *right),
        (DataType::UInt32, RowFilterScalar::Real(right)) => numeric!(UInt32Array, U32, *right),
        (DataType::UInt64, RowFilterScalar::Real(right)) => numeric!(UInt64Array, U64, *right),
        (DataType::Float32, RowFilterScalar::Real(right)) => numeric!(Float32Array, F32, *right),
        (DataType::Float64, RowFilterScalar::Real(right)) => numeric!(Float64Array, F64, *right),
        (DataType::Boolean, RowFilterScalar::Logical(right)) => {
            Some(array!(BooleanArray).value(row).cmp(right))
        }
        (DataType::Date32, RowFilterScalar::CivilDateTime(right)) => {
            days_since_unix_to_datenum(f64::from(array!(Date32Array).value(row))).partial_cmp(right)
        }
        (DataType::Date64, RowFilterScalar::CivilDateTime(right)) => {
            millis_since_unix_to_datenum(array!(Date64Array).value(row) as f64).partial_cmp(right)
        }
        (DataType::Timestamp(unit, _), scalar) => {
            let (ticks, per_second) = match unit {
                TimeUnit::Second => (array!(TimestampSecondArray).value(row), 1),
                TimeUnit::Millisecond => (array!(TimestampMillisecondArray).value(row), 1_000),
                TimeUnit::Microsecond => (array!(TimestampMicrosecondArray).value(row), 1_000_000),
                TimeUnit::Nanosecond => {
                    (array!(TimestampNanosecondArray).value(row), 1_000_000_000)
                }
            };
            match scalar {
                RowFilterScalar::CivilDateTime(right) => {
                    seconds_since_unix_to_datenum(ticks as f64 / per_second as f64)
                        .partial_cmp(right)
                }
                RowFilterScalar::ZonedDateTime(right) => Some(
                    timestamp_to_instant(ticks, per_second)
                        .ok_or_else(|| invalid_variable("RowFilter: invalid TIMESTAMP value"))?
                        .cmp(right),
                ),
                _ => return Err(invalid()),
            }
        }
        (DataType::Time32(TimeUnit::Millisecond), RowFilterScalar::DurationDays(right)) => {
            duration!(Time32MillisecondArray, MILLIS_PER_DAY, right)
        }
        (DataType::Time64(TimeUnit::Microsecond), RowFilterScalar::DurationDays(right)) => {
            duration!(Time64MicrosecondArray, MICROS_PER_DAY, right)
        }
        (DataType::Time64(TimeUnit::Nanosecond), RowFilterScalar::DurationDays(right)) => {
            duration!(Time64NanosecondArray, NANOS_PER_DAY, right)
        }
        (DataType::Utf8, RowFilterScalar::Text(right)) => {
            Some(array!(ArrowStringArray).value(row).cmp(right.as_ref()))
        }
        (DataType::LargeUtf8, RowFilterScalar::Text(right)) => {
            Some(array!(LargeStringArray).value(row).cmp(right.as_ref()))
        }
        _ => return Err(invalid()),
    })
}
