use super::*;
use runmat_value::zoned_datetime::PosixInstant;

async fn call(name: &str, args: &[Value]) -> BuiltinResult<Value> {
    Ok(crate::call_builtin_async(name, args).await?.value().clone())
}

/// Edges `lo + k*width` for k = 0, 1, ... until an edge reaches the largest
/// grouping value. `approximate_days` sizes the first batch of edges; the
/// batch doubles until it covers the range.
pub(super) async fn project_by_arithmetic(
    runtime: Option<&RuntimeContext>,
    column: &Value,
    width: &Value,
    approximate_days: f64,
    include_right: bool,
) -> BuiltinResult<RootedValue> {
    let (lo, hi) = datetime_bounds(runtime, column).await?;
    let span = call("minus", &[hi.clone(), lo.clone()]).await?;
    let span = scalar(&call("days", &[span]).await?)?;
    let mut count = ((span / approximate_days).ceil().max(1.0) as usize).saturating_add(1);
    loop {
        if count > MAX_WIDTH_BINS {
            return Err(invalid("grouptransform: temporal bin range is too large"));
        }
        let edges = edges_up_to(&lo, width, count).await?;
        let reached = call("ge", &[edges, hi.clone()]).await?;
        if let Some(last) = first_true(&reached)? {
            // A single edge cannot form a bin; the width covers the range.
            let edges = edges_up_to(&lo, width, last.max(1)).await?;
            return explicit::project(runtime, column, &edges, include_right).await;
        }
        count = count.saturating_mul(2);
    }
}

async fn edges_up_to(lo: &Value, width: &Value, count: usize) -> BuiltinResult<Value> {
    let offsets = if class_is(width, standard::CALENDAR_DURATION) {
        // k * calmonths(m) + caldays(d), kept as calendar units so each edge
        // is computed from lo by calendar arithmetic.
        let (months, days) = calendar_duration_tensors_from_value(width)?;
        let scale = |unit: &Tensor| -> BuiltinResult<Tensor> {
            let unit = unit
                .as_f64_slice()
                .and_then(|data| data.first().copied())
                .ok_or_else(|| invalid("grouptransform: invalid calendarDuration storage"))?;
            Tensor::new(
                (0..=count).map(|step| unit * step as f64).collect(),
                vec![1, count + 1],
            )
            .map_err(invalid)
        };
        crate::builtins::datetime::calendar_duration_object_from_tensors(
            None,
            scale(&months)?,
            scale(&days)?,
        )?
    } else {
        // k * w for a scalar duration width, built as one duration array.
        let days = duration_tensor_from_duration_value(width)?
            .as_f64_slice()
            .and_then(|data| data.first().copied())
            .ok_or_else(|| invalid("grouptransform: invalid duration bin storage"))?;
        let offsets = Tensor::new(
            (0..=count).map(|step| step as f64 * days).collect(),
            vec![1, count + 1],
        )
        .map_err(invalid)?;
        duration_object_from_days_tensor(None, offsets, "hh:mm:ss")?
    };
    call("plus", &[lo.clone(), offsets]).await
}

/// The earliest and latest nonmissing grouping values as datetime scalars in
/// the column's zone (or unzoned).
async fn datetime_bounds(
    runtime: Option<&RuntimeContext>,
    column: &Value,
) -> BuiltinResult<(Value, Value)> {
    let none =
        || invalid("grouptransform: a bin width needs at least one nonmissing grouping value");
    if let Value::Object(object) = column {
        if let Some(zoned) =
            runmat_value::zoned_datetime::ZonedArray::from_object(object).map_err(invalid)?
        {
            let mut bounds: Option<(PosixInstant, PosixInstant)> = None;
            for index in 0..zoned.len() {
                if let Some(instant) = zoned.at(index).map_err(invalid)? {
                    bounds = Some(match bounds {
                        Some((lo, hi)) => (lo.min(instant), hi.max(instant)),
                        None => (instant, instant),
                    });
                }
            }
            let (lo, hi) = bounds.ok_or_else(none)?;
            let zone = zoned.time_zone().label().to_string();
            let at = |instant: PosixInstant| {
                let (seconds, nanos) = instant.parts();
                let zone = zone.clone();
                async move {
                    call(
                        "datetime",
                        &[
                            Value::Num(seconds as f64 + f64::from(nanos) / 1e9),
                            Value::from("ConvertFrom"),
                            Value::from("posixtime"),
                            Value::from("TimeZone"),
                            Value::from(zone.as_str()),
                        ],
                    )
                    .await
                }
            };
            return Ok((at(lo).await?, at(hi).await?));
        }
    }
    let serials = crate::builtins::datetime::serials_from_datetime_value(column)?;
    let serials = serials
        .as_f64_slice()
        .ok_or_else(|| invalid("grouptransform: invalid temporal grouping storage"))?;
    let (lo, hi) = serials
        .iter()
        .copied()
        .filter(|serial| !serial.is_nan())
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), serial| {
            (lo.min(serial), hi.max(serial))
        });
    if lo > hi {
        return Err(none());
    }
    let scalar_datetime = |serial: f64| -> BuiltinResult<Value> {
        crate::builtins::datetime::datetime_object_from_serial_tensor(
            runtime,
            Tensor::new(vec![serial], vec![1, 1]).map_err(invalid)?,
            "dd-MMM-uuuu HH:mm:ss",
        )
    };
    Ok((scalar_datetime(lo)?, scalar_datetime(hi)?))
}

fn scalar(value: &Value) -> BuiltinResult<f64> {
    match value {
        Value::Num(number) => Ok(*number),
        Value::Tensor(tensor) if tensor.len() == 1 => tensor
            .as_f64_slice()
            .map(|data| data[0])
            .ok_or_else(|| invalid("grouptransform: invalid temporal span")),
        _ => Err(invalid("grouptransform: invalid temporal span")),
    }
}

fn first_true(value: &Value) -> BuiltinResult<Option<usize>> {
    match value {
        Value::Bool(flag) => Ok(flag.then_some(0)),
        Value::LogicalArray(array) => Ok(array.data.iter().position(|&flag| flag != 0)),
        _ => Err(invalid("grouptransform: invalid edge comparison")),
    }
}
