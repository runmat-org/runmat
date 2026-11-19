use super::*;
use crate::context::{
    host_allocation::{
        host_allocation_runtime_error, HostAllocationError, HostAllocationPlan,
        HostAllocationPolicy, HostAllocationReceipt,
    },
    RuntimeCalendarInstant, RuntimeContext,
};
use runmat_value::{
    zoned_datetime::{fixed_offset_seconds, PosixInstant, ZonedArrayAllocation, NANOS_PER_SECOND},
    NumericDType, NumericScalar,
};

fn datetime_allocation_error(
    runtime: Option<&RuntimeContext>,
    cause: HostAllocationError,
) -> RuntimeError {
    let mut error = host_allocation_runtime_error(
        runtime,
        "RunMat:datetime:AllocationFailed",
        "datetime: POSIX instant allocation failed",
        cause,
    );
    error.gpu_gather_retry = crate::GpuGatherRetry::Never;
    error
}

pub(super) async fn from_posix(
    runtime: Option<&RuntimeContext>,
    input: &Value,
    options: &DatetimeOptions,
) -> BuiltinResult<Value> {
    let zone = options.time_zone.as_deref().expect("explicit zone");
    if fixed_offset_seconds(zone).is_none() {
        return Err(datetime_argument_error(
            "datetime: POSIX conversion currently accepts UTC or a fixed ±HH:mm TimeZone",
        ));
    }
    let (shape, len) = match input {
        Value::Tensor(tensor) => (tensor.shape(), tensor.len()),
        Value::Int(_) | Value::Num(_) => (&[1, 1][..], 1),
        _ => {
            return Err(datetime_argument_error(
                "datetime: zoned POSIX conversion requires real dense host numeric input",
            ))
        }
    };
    let shape = if shape.is_empty() { &[1, 1] } else { shape };
    let retained = HostAllocationPlan::retained_tensor_bytes(NumericDType::I64, shape)
        .and_then(|bytes| {
            bytes
                .checked_add(HostAllocationPlan::retained_tensor_bytes(
                    NumericDType::U32,
                    shape,
                )?)
                .ok_or(HostAllocationError::Overflow)
        })
        .map_err(|error| datetime_allocation_error(runtime, error))?;
    let plan = HostAllocationPlan::new(0, retained)
        .map_err(|error| datetime_allocation_error(runtime, error))?;
    let receipt = HostAllocationReceipt::admit(runtime, plan)
        .map_err(|error| datetime_allocation_error(runtime, error))?;
    let checkpoint = || {
        match &receipt {
            Some(receipt) => receipt.checkpoint(runtime.expect("managed datetime runtime")),
            None => HostAllocationReceipt::policy(runtime).and_then(|policy| {
                if policy == HostAllocationPolicy::Unbounded {
                    Ok(())
                } else {
                    Err(HostAllocationError::StaleAuthority)
                }
            }),
        }
        .map_err(|error| datetime_allocation_error(runtime, error))
    };
    let mut output = match &receipt {
        Some(receipt) => {
            let runtime = runtime.expect("managed datetime runtime");
            let permit = receipt
                .output_permit(runtime)
                .map_err(|error| datetime_allocation_error(Some(runtime), error))?;
            ZonedArrayAllocation::exact(shape, &permit)
                .map_err(|error| datetime_allocation_error(Some(runtime), error.into()))?
        }
        None => ZonedArrayAllocation::new(len),
    };
    let mut budget = runtime.map(RuntimeContext::cpu_cooperation);
    for index in 0..len {
        let numeric = match input {
            Value::Num(value) => NumericScalar::F64(*value),
            Value::Int(value) => value.clone().into(),
            Value::Tensor(tensor) => tensor
                .numeric_value_at(index)
                .ok_or_else(|| datetime_error("invalid numeric POSIX input storage"))?,
            _ => unreachable!("validated POSIX input"),
        };
        output.set(index, convert(numeric)?);
        if let Some(budget) = &mut budget {
            checkpoint()?;
            budget
                .checkpoint(1)
                .await
                .map_err(|error| datetime_execution_error(runtime, error))?;
            checkpoint()?;
        }
    }
    checkpoint()?;
    let format = Value::String(
        crate::call::argument_text::copy_str(
            options.format.as_deref().unwrap_or(DEFAULT_DATETIME_FORMAT),
            runtime,
        )?
        .into(),
    );
    let zone = Value::String(crate::call::argument_text::copy_str(zone, runtime)?.into());
    let fields = output.finish(shape).map_err(datetime_error)?;
    let metadata = [
        (FORMAT_FIELD, &format),
        (runmat_types::standard::DATETIME_TIME_ZONE_PROPERTY, &zone),
    ];
    let object = crate::execution::object::construct_object_from_borrowed_fields(
        runtime,
        DATETIME_CLASS.display_name(),
        fields
            .iter()
            .map(|(key, value)| (*key, value))
            .chain(metadata),
    )?;
    checkpoint()?;
    Ok(object.into_value_and_lease().0)
}

fn convert(numeric: NumericScalar) -> BuiltinResult<Option<PosixInstant>> {
    let out_of_range =
        || datetime_argument_error("datetime: POSIX time is outside the supported calendar range");
    let (seconds, nanos) = match numeric {
        NumericScalar::F64(value) => match float_seconds(value)? {
            Some(value) => value,
            None => return Ok(None),
        },
        NumericScalar::F32(value) => match float_seconds(f64::from(value))? {
            Some(value) => value,
            None => return Ok(None),
        },
        integer => (
            integer
                .into_int_value()
                .and_then(|int| int.try_to_i64())
                .ok_or_else(out_of_range)?,
            0,
        ),
    };
    let instant =
        RuntimeCalendarInstant::from_unix_timestamp(seconds, nanos).ok_or_else(out_of_range)?;
    Ok(PosixInstant::new(
        instant.unix_seconds(),
        instant.nanosecond(),
    ))
}

fn float_seconds(value: f64) -> BuiltinResult<Option<(i64, u32)>> {
    if value.is_nan() {
        return Ok(None);
    }
    // Split at zero before rounding to avoid cancellation for tiny negative
    // fractions, then move to the floor-seconds convention of the backing.
    if !value.is_finite() || value < i64::MIN as f64 || value >= i64::MAX as f64 {
        return Err(datetime_argument_error(
            "datetime: POSIX time is outside the supported calendar range",
        ));
    }
    let scale = i64::from(NANOS_PER_SECOND);
    let signed_nanos = (value.fract() * f64::from(NANOS_PER_SECOND)).round() as i64;
    let seconds = (value.trunc() as i64)
        .checked_add(signed_nanos.div_euclid(scale))
        .ok_or_else(|| {
            datetime_argument_error("datetime: POSIX time is outside the supported calendar range")
        })?;
    Ok(Some((seconds, signed_nanos.rem_euclid(scale) as u32)))
}
