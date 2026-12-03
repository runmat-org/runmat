//! Datetime statistics reduce the linear time component with the ordinary
//! reducers and return datetimes (locations) or durations (spreads).
use super::*;
use runmat_value::zoned_datetime::{PosixInstant, ZonedArray};

/// The linear component of a datetime: civil serial days, or POSIX seconds for
/// a zoned datetime together with its zone.
enum Component {
    Civil { days: Tensor, format: String },
    Zoned { seconds: Tensor, zone: String },
}

fn object(value: &Value) -> &runmat_value::ObjectInstance {
    let Value::Object(object) = value else {
        unreachable!("datetime admission")
    };
    object
}

fn zoned(value: &Value) -> BuiltinResult<Option<ZonedArray<'_>>> {
    ZonedArray::from_object(object(value)).map_err(invalid)
}

pub(super) fn shape(value: &Value) -> BuiltinResult<Vec<usize>> {
    if let Some(zoned) = zoned(value)? {
        return Ok(zoned.shape().to_vec());
    }
    Ok(
        crate::builtins::datetime::serials_from_datetime_value(value)?
            .shape()
            .to_vec(),
    )
}

/// `TimeZone` follows `Type` in a datetime summary; civil datetimes have ''
/// (0x0, the value of the datetime TimeZone property).
pub(super) fn time_zone(
    runtime: Option<&RuntimeContext>,
    value: &Value,
) -> BuiltinResult<RootedValue> {
    let zone = zoned(value)?
        .map(|zoned| zoned.zone().to_owned())
        .unwrap_or_default();
    RootedValue::in_optional_context(Value::CharArray(CharArray::literal(&zone)), runtime)
}

fn component(value: &Value) -> BuiltinResult<Component> {
    if let Some(zoned) = zoned(value)? {
        let mut seconds = Vec::with_capacity(zoned.len());
        for index in 0..zoned.len() {
            seconds.push(match zoned.at(index).map_err(invalid)? {
                Some(instant) => {
                    let (whole, nanos) = instant.parts();
                    whole as f64 + f64::from(nanos) * 1e-9
                }
                None => f64::NAN,
            });
        }
        return Ok(Component::Zoned {
            seconds: Tensor::new(seconds, zoned.shape().to_vec()).map_err(invalid)?,
            zone: zoned.zone().to_owned(),
        });
    }
    Ok(Component::Civil {
        days: crate::builtins::datetime::serials_from_datetime_value(value)?,
        format: crate::builtins::datetime::datetime_format_from_value(value)?,
    })
}

fn tensor(value: &Value) -> BuiltinResult<Tensor> {
    match value {
        Value::Num(number) => Tensor::new(vec![*number], vec![1, 1]).map_err(invalid),
        Value::Tensor(tensor) => Ok(tensor.clone()),
        _ => Err(invalid("datetime statistic did not reduce to a real array")),
    }
}

pub(super) async fn reduction(
    runtime: Option<&RuntimeContext>,
    value: &Value,
    axis: &Value,
    statistic: Statistic,
) -> BuiltinResult<RootedValue> {
    workspace(runtime)?;
    if statistic == Statistic::Missing {
        // ismissing owns datetime identity directly.
        return reduce_component(runtime, value, axis, statistic).await;
    }
    let component = component(value)?;
    let (linear, per_day) = match &component {
        Component::Civil { days, .. } => (Value::Tensor(days.clone()), 1.0),
        Component::Zoned { seconds, .. } => (Value::Tensor(seconds.clone()), 86_400.0),
    };
    let reduced = reduce_component(runtime, &linear, axis, statistic).await?;
    if statistic == Statistic::Unique {
        // Distinct instants are distinct linear values; NaT is NaN.
        return Ok(reduced);
    }
    let reduced = tensor(reduced.value())?;
    if matches!(statistic, Statistic::Std | Statistic::Range) {
        // Spreads of points in time are elapsed times.
        let days = reduced
            .as_f64_slice()
            .map_or_else(|| reduced.materialize_f64(), |data| data.to_vec());
        let days = Tensor::new(
            days.into_iter().map(|value| value / per_day).collect(),
            reduced.shape().to_vec(),
        )
        .map_err(invalid)?;
        let duration =
            crate::builtins::duration::duration_object_from_days_tensor(runtime, days, "hh:mm:ss")?;
        return RootedValue::in_optional_context(duration, runtime);
    }
    match component {
        Component::Civil { format, .. } => RootedValue::in_optional_context(
            crate::builtins::datetime::datetime_object_from_serial_tensor(
                runtime, reduced, format,
            )?,
            runtime,
        ),
        Component::Zoned { zone, .. } => {
            let instants = reduced
                .materialize_f64()
                .into_iter()
                .map(|seconds| {
                    seconds
                        .is_finite()
                        .then(|| {
                            let whole = seconds.floor();
                            let nanos = ((seconds - whole) * 1e9).round().min(999_999_999.0);
                            PosixInstant::new(whole as i64, nanos as u32)
                        })
                        .flatten()
                })
                .collect::<Vec<_>>();
            let column = crate::builtins::datetime::datetime_object_from_zoned_instants(
                runtime, &zone, &instants,
            )
            .await?;
            let shape = Value::Tensor(
                Tensor::new(
                    reduced.shape().iter().map(|&d| d as f64).collect(),
                    vec![1, reduced.shape().len()],
                )
                .map_err(invalid)?,
            );
            call(runtime, "reshape", &[column, shape]).await
        }
    }
}
