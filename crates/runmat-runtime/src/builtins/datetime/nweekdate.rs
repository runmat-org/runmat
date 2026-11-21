use super::{
    allocation::numeric_view::NumericView, capabilities::DEFAULT_DATE_FORMAT,
    conversion::CalendarWork, datenum_from_naive, days_in_month, midnight,
    model::datetime_object_from_owned_parts, Datelike, NaiveDate, Tensor, Value,
};
use crate::call::{argument_text, BuiltinArguments};
use crate::context::host_allocation::{
    host_allocation_runtime_error, HostAllocationError, HostAllocationPlan, HostAllocationReceipt,
};
use crate::context::RuntimeContext;
use crate::{BuiltinResult, GpuGatherRetry, RuntimeError};
use runmat_builtins::TodayOutputType;
use runmat_value::NumericDType;

const NAME: &str = "nweekdate";
const PARAMS: [(&str, u32, u32); 5] = [
    ("n", 1, 5),
    ("weekday", 1, 7),
    ("year", 0, 9999),
    ("month", 1, 12),
    ("nextDay", 0, 7),
];

#[runmat_macros::runtime_builtin(
    name = "nweekdate",
    context = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::datetime"
)]
async fn nweekdate_builtin(
    runtime: Option<RuntimeContext>,
    args: BuiltinArguments,
) -> BuiltinResult<Value> {
    let runtime = runtime.as_ref();
    if !(4..=6).contains(&args.len()) {
        return Err(invalid(
            "expected four date arguments and optional nextDay and outputType",
        ));
    }
    if crate::output_count::current_output_count_in(runtime).is_some_and(|count| count > 1) {
        return Err(invalid("expected at most one output"));
    }
    let owner = HostAllocationReceipt::capture_owner(runtime)
        .map_err(|cause| allocation(runtime, cause))?;
    let mut work = CalendarWork::with_owner(runtime, NAME, owner)?;
    let output_type = if let Some(output) = args.get(5) {
        if !matches!(
            output,
            Value::String(_) | Value::StringArray(_) | Value::CharArray(_)
        ) {
            return Err(invalid("outputType must be 'datenum' or 'datetime'"));
        }
        let text = argument_text::convert(output, runtime)?;
        TodayOutputType::parse(text.as_str())
            .ok_or_else(|| invalid("outputType must be 'datenum' or 'datetime'"))?
    } else {
        TodayOutputType::Datenum
    };
    let missing_serial = match output_type {
        TodayOutputType::Datenum => 0.0,
        TodayOutputType::Datetime => {
            // The documented datetime sentinel is 1 BCE (ISO year zero).
            // Numeric serial zero is the previous December 31.
            let date = NaiveDate::from_ymd_opt(0, 12, 31).expect("valid ISO date");
            datenum_from_naive(midnight(date))
        }
    };
    let mut inputs = [NumericView::Scalar(0.0); 5];
    for (index, value) in args.iter().take(5).enumerate() {
        if !matches!(value, Value::Num(_) | Value::Int(_) | Value::Tensor(_)) {
            return Err(invalid(&format!(
                "{} must be a real numeric scalar or vector",
                PARAMS[index].0
            )));
        }
        inputs[index] = NumericView::borrow(value, PARAMS[index].0, false, &mut work).await?;
    }
    let (shape, len) = common_vector_shape(&inputs)?;
    if len == 0 {
        // Empty expansion still validates nonempty control arguments.
        for (axis, input) in inputs.into_iter().enumerate() {
            if input.len() == 1 {
                checked_value(input, axis, 0)?;
            }
        }
    }
    if len == 1 && output_type == TodayOutputType::Datenum {
        let value = serial_at(&inputs, 0, missing_serial)?;
        work.charge(1).await?;
        work.flush().await?;
        return Ok(Value::Num(value));
    }

    let retained = HostAllocationPlan::retained_tensor_bytes(NumericDType::F64, &shape)
        .map_err(|cause| allocation(runtime, cause))?;
    let plan = HostAllocationPlan::new(0, retained).map_err(|cause| allocation(runtime, cause))?;
    let receipt = work.admit_output(plan)?;
    let serials = if let Some(receipt) = receipt {
        let active =
            runtime.ok_or_else(|| allocation(runtime, HostAllocationError::StaleAuthority))?;
        let mut output = receipt
            .exact_output_tensor(active, NumericDType::F64, &shape)
            .map_err(|cause| allocation(runtime, cause))?;
        let slots = output
            .as_f64_slice_mut()
            .expect("nweekdate outputs double serials");
        for (index, slot) in slots.iter_mut().enumerate() {
            *slot = serial_at(&inputs, index, missing_serial)?;
            work.charge(1).await?;
        }
        work.flush().await?;
        receipt
            .checkpoint(active)
            .map_err(|cause| allocation(runtime, cause))?;
        output
            .into_tensor()
            .map_err(|cause| allocation(runtime, cause.into()))?
    } else {
        let mut serials = runmat_value::exact_capacity_vec(len)
            .map_err(|cause| allocation(runtime, cause.into()))?;
        for index in 0..len {
            serials.push(serial_at(&inputs, index, missing_serial)?);
            work.charge(1).await?;
        }
        work.flush().await?;
        Tensor::new(serials, shape.to_vec()).map_err(|cause| invalid(&cause))?
    };
    let result = match output_type {
        TodayOutputType::Datenum => Value::Tensor(serials),
        TodayOutputType::Datetime => {
            let text = argument_text::copy_str(DEFAULT_DATE_FORMAT, runtime)?;
            datetime_object_from_owned_parts(runtime, serials, Value::String(text.into()))?
        }
    };
    work.check()?;
    Ok(result)
}

fn common_vector_shape(inputs: &[NumericView<'_>; 5]) -> BuiltinResult<([usize; 2], usize)> {
    let mut common = None;
    for input in inputs {
        let shape = input.shape();
        let rows = shape.first().copied().unwrap_or(1);
        let cols = shape.get(1).copied().unwrap_or(1);
        if (rows > 1 && cols > 1) || shape.iter().skip(2).any(|&size| size != 1) {
            return Err(invalid("date arguments must be scalars or vectors"));
        }
        if input.len() != 1 {
            if let Some((_, len)) = common {
                if input.len() != len {
                    return Err(invalid(
                        "non-scalar date arguments must have the same length",
                    ));
                }
            } else {
                common = Some(([rows, cols], input.len()));
            }
        }
    }
    Ok(common.unwrap_or(([1, 1], 1)))
}

fn checked_value(input: NumericView<'_>, axis: usize, index: usize) -> BuiltinResult<u32> {
    let (name, low, high) = PARAMS[axis];
    let value = input.at(if input.len() == 1 { 0 } else { index });
    if !(f64::from(low)..=f64::from(high)).contains(&value) || value.fract() != 0.0 {
        return Err(invalid(&format!(
            "{name} must contain integers from {low} to {high}"
        )));
    }
    Ok(value as u32)
}

fn serial_at(
    inputs: &[NumericView<'_>; 5],
    index: usize,
    missing_serial: f64,
) -> BuiltinResult<f64> {
    let occurrence = checked_value(inputs[0], 0, index)?;
    let weekday = checked_value(inputs[1], 1, index)?;
    let year = checked_value(inputs[2], 2, index)? as i32;
    let month = checked_value(inputs[3], 3, index)?;
    let next_day = checked_value(inputs[4], 4, index)?;
    let first = NaiveDate::from_ymd_opt(year, month, 1)
        .ok_or_else(|| invalid("year and month are outside the supported calendar range"))?;
    let limit = days_in_month(year, month)?;
    let first_weekday = i64::from(first.weekday().number_from_sunday());
    let weekday = i64::from(weekday);
    let mut day = 1 + (weekday - first_weekday).rem_euclid(7);
    if next_day != 0 {
        // Week columns run Sunday through Saturday. Only count weeks whose
        // paired weekday also falls in this month (e.g. Monday before Friday).
        let companion_offset = i64::from(next_day) - weekday;
        if day + companion_offset < 1 {
            day += 7;
        }
        day += i64::from(occurrence - 1) * 7;
        if day + companion_offset > i64::from(limit) {
            return Ok(missing_serial);
        }
    } else {
        day += i64::from(occurrence - 1) * 7;
    }
    if day > i64::from(limit) {
        return Ok(missing_serial);
    }
    let date = first
        .with_day(day as u32)
        .ok_or_else(|| invalid("invalid result day"))?;
    Ok(datenum_from_naive(midnight(date)))
}

fn invalid(message: &str) -> RuntimeError {
    crate::build_runtime_error(format!("{NAME}: {message}"))
        .with_builtin(NAME)
        .with_identifier("RunMat:nweekdate:InvalidArgument")
        .with_gpu_gather_retry(GpuGatherRetry::Never)
        .build()
}

fn allocation(runtime: Option<&RuntimeContext>, cause: HostAllocationError) -> RuntimeError {
    let mut error = host_allocation_runtime_error(
        runtime,
        "RunMat:nweekdate:AllocationFailed",
        "nweekdate: could not allocate the date vector",
        cause,
    );
    error.gpu_gather_retry = GpuGatherRetry::Never;
    error
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builtins::common::test_support::builtin_arguments;
    use futures::executor::block_on;

    #[test]
    fn requested_occurrence_and_companion_week_match_reference_examples() {
        let run = |inputs| block_on(nweekdate_builtin(None, builtin_arguments(inputs))).unwrap();
        let options = |occurrence, companion| {
            vec![
                Value::Num(occurrence),
                Value::Num(6.0),
                Value::Num(2021.0),
                Value::Num(6.0),
                Value::Num(companion),
            ]
        };
        assert_eq!(run(options(1.0, 0.0)), Value::Num(738311.0));
        assert_eq!(run(options(1.0, 2.0)), Value::Num(738318.0));
        assert_eq!(run(options(5.0, 0.0)), Value::Num(0.0));
        assert_eq!(run(options(1.0, 0.0)[..4].to_vec()), Value::Num(738311.0));
        let mut datetime = options(1.0, 2.0);
        datetime.push(Value::from("datetime"));
        let result = run(datetime);
        let serials = super::super::serials_from_datetime_value(&result).unwrap();
        assert_eq!(serials.materialize_f64(), [738318.0]);

        let mut absent = options(5.0, 0.0);
        absent.push(Value::CharArray(runmat_value::CharArray::new_row(
            "datetime",
        )));
        let serials = super::super::serials_from_datetime_value(&run(absent)).unwrap();
        let date = super::super::naive_from_datenum(serials.materialize_f64()[0]).unwrap();
        assert_eq!((date.year(), date.month(), date.day()), (0, 12, 31));
    }

    #[test]
    fn vector_expansion_preserves_the_first_vector_orientation() {
        let years = Value::Tensor(Tensor::new(vec![2019.0, 2020.0, 2021.0], vec![3, 1]).unwrap());
        let values = vec![Value::Num(1.0), Value::Num(2.0), years, Value::Num(5.0)];
        let Value::Tensor(result) =
            block_on(nweekdate_builtin(None, builtin_arguments(values))).unwrap()
        else {
            panic!("vector output");
        };
        assert_eq!(result.shape(), &[3, 1]);
        let dates: Vec<_> = result
            .materialize_f64()
            .into_iter()
            .map(|serial| super::super::naive_from_datenum(serial).unwrap().day())
            .collect();
        assert_eq!(dates, [6, 4, 3]);
    }
}
